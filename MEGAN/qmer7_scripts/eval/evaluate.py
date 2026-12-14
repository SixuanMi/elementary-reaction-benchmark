"""GPU evaluation wrapper; native model and beam source are never modified."""
import argparse
import collections
import gzip
import hashlib
import importlib.util
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

E=Path(__file__).resolve().parent
sys.path.insert(0,str(E/'code'))
os.environ['PROJECT_ROOT']=str(E/'code')
K_VALUES=[1,3,5,10,20,30,50]

def write(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

class FatalNativeErrors(logging.Handler):
    def emit(self,record):
        if record.levelno>=logging.WARNING and 'Exception' in record.getMessage():
            raise RuntimeError('native_beam_runtime_failure: '+record.getMessage())

class Predictor:
    def __init__(self,seed):
        import torch,gin
        from rdkit import rdBase,RDLogger
        from src.qmer.cache import QmerFeaturizer
        from src.model.megan import Megan
        from src.qmer.core import StrictCache
        assert torch.cuda.is_available(),'GPU required; do not run full inference on login node'
        assert rdBase.rdkitVersion=='2026.03.1',rdBase.rdkitVersion
        torch.set_num_threads(1)
        RDLogger.DisableLog('rdApp.*')
        spec=importlib.util.spec_from_file_location('qmer_native_train',E/'code/bin/train.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.manifest=json.loads((E/'manifest.json').read_text())
        self.sel=self.manifest['seeds'][str(seed)]
        d=Path(self.sel['model_dir'])
        assert sha(self.sel['checkpoint'])==self.sel['sha256']
        for filename,key in [('config.gin','config_sha256'),('qmer_cache_config.json','cache_config_sha256'),('qmer_release.json','release_sha256')]:
            assert sha(d/filename)==self.sel[key],('training_metadata_changed',filename)
        os.environ['QMER_CACHE_CONFIG']=str(d/'qmer_cache_config.json')
        gin.parse_config_file(str(d/'config.gin'))
        feat=QmerFeaturizer();self.cfg=feat.config
        self.vocab=feat.get_actions_vocabulary(str(d))
        release=json.loads((d/'qmer_release.json').read_text())
        for name in ['all_actions.json','prop2oh.json']:
            assert sha(Path(feat.dir(str(d)))/name)==release['hashes'][name]
        assert all(a[0] in ['change_atom','change_bond','stop'] for a in self.vocab['action_tuples'])
        self.model=Megan(n_atom_actions=self.vocab['n_atom_actions'],n_bond_actions=self.vocab['n_bond_actions'],prop2oh=self.vocab['prop2oh']).to('cuda')
        ckpt=torch.load(self.sel['checkpoint'],map_location='cpu',weights_only=False)
        self.model.load_state_dict(ckpt['model'],strict=True);del ckpt
        self.model.eval()
        assert all(torch.isfinite(p).all().item() for p in self.model.parameters())
        self.cache=StrictCache(self.vocab['props'],self.cfg['mode'])
        self.masks={}
        logging.getLogger('src.model.beam_search').addHandler(FatalNativeErrors())
        self.torch=torch

    def one(self,row):
        return self.many([row],32)[0]

    def many(self,rows,path_batch_size):
        from src.qmer.core import query,check_features
        from src.model.megan_utils import get_base_action_masks
        from src.model.beam_search import beam_search
        self.torch.cuda.synchronize();start=time.perf_counter()
        outputs=[];mols=[];supported=[]
        for row in rows:
            assert set(row)=={'query_id','R_smiles'}
            out=dict(query_id=row['query_id'],status='ok',candidates=[])
            outputs.append(out)
            try:
                mol,ph=query(row['R_smiles'],self.cfg['mode'])
                out['public_input_sha256']=ph
                out['n_atoms']=mol.GetNumAtoms()
                check_features(mol,self.vocab)
            except (ValueError,AssertionError) as exc:
                msg=str(exc)
                if msg.startswith('feature_oov:') or msg in ['unsupported_isotope_or_radical','incomplete_explicit_H_inventory']:
                    out.update(status='unsupported_input',error=msg)
                    continue
                raise
            mols.append(mol);supported.append(out)
        if mols:
            n=max(self.cfg['max_nodes'],max(m.GetNumAtoms()+1 for m in mols))
            if n not in self.masks:self.masks[n]=get_base_action_masks(n,self.vocab)
            with self.torch.no_grad():
                paths_by_query=beam_search([self.model],mols,self.masks[n],self.vocab,self.cache,
                    max_steps=24,beam_size=128,batch_size=path_batch_size,max_atoms=n-1,
                    filter_duplicates=False,filter_incorrect=False)
            assert len(paths_by_query)==len(supported)
            for out,paths in zip(supported,paths_by_query):
                assert len(paths)<=128
                previous=float('inf')
                for p in paths:
                    prob=float(p['prob'])
                    assert 0<=prob<=previous and math.isfinite(prob)
                    assert 1<=int(p['n_steps'])<=24
                    previous=prob
                    out['candidates'].append(dict(smiles=p['final_smi'],score=prob,n_steps=int(p['n_steps'])))
                if not paths:out['status']='no_completed_path'
                out['inference_max_nodes']=n
        self.torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        for out in outputs:out.update(seconds=seconds/len(rows),query_batch_size=len(rows),path_batch_size=path_batch_size)
        return outputs

def pilot(seed,predictor,d):
    execution=json.loads((E/'pilot_execution_config.json').read_text())
    qb,pb=execution['query_batch_size'],execution['path_batch_size']
    stats={}
    for name in predictor.manifest['datasets']:
        rows=[json.loads(l) for l in (E/'inputs'/name/'pilot_queries.jsonl').read_text().splitlines()]
        values=[]
        with gzip.open(d/(name+'_pilot.jsonl.gz'),'wt') as f:
            for i in range(0,len(rows),qb):
                batch=predictor.many(rows[i:i+qb],pb);values.extend(batch)
                for result in batch:f.write(json.dumps(result)+'\n')
                write(d/'progress.json',dict(phase='pilot',dataset=name,completed=len(values),total=len(rows),unix=time.time()))
        eligible=[v for v in values if v['status']!='unsupported_input']
        stats[name]=dict(queries=len(values),statuses=dict(collections.Counter(v['status'] for v in values)),
            mean_seconds=sum(v['seconds'] for v in values)/len(values),
            supported_mean_seconds=sum(v['seconds'] for v in eligible)/len(eligible) if eligible else None,
            min_seconds=min(v['seconds'] for v in values),max_seconds=max(v['seconds'] for v in values),
            max_atoms=max(v.get('n_atoms',0) for v in values),
            max_inference_nodes=max(v.get('inference_max_nodes',0) for v in values),
            completed_paths=sum(len(v['candidates']) for v in values))
        assert eligible or name=='ood_element',('unexpected_all_unsupported',name)
        if eligible:assert any(v['candidates'] for v in eligible),('no_pilot_completed_paths',name)
    stats['peak_gpu_allocated_gib']=predictor.torch.cuda.max_memory_allocated()/2**30
    write(d/'pilot_complete.json',dict(seed=seed,datasets=stats,execution=execution,unix=time.time()))

def score_dataset(d,name):
    from src.qmer.core import identity,public,inventory
    targets={}
    with gzip.open(E/'inputs'/name/'targets.jsonl.gz','rt') as f:
        for line in f:
            x=json.loads(line);targets[x['query_id']]=x
    sums={str(k):collections.Counter() for k in K_VALUES}
    statuses=collections.Counter();lengths=collections.Counter();errors=collections.Counter()
    total_raw=valid_raw=conserved_raw=0;seen_q=set()
    with gzip.open(d/(name+'_per_query.jsonl.gz'),'wt') as detail:
        for shard in sorted((d/name).glob('part_*.jsonl.gz')):
            with gzip.open(shard,'rt') as f:
                for line in f:
                    pred=json.loads(line);qid=pred['query_id']
                    assert qid not in seen_q and qid in targets
                    seen_q.add(qid);truth=targets[qid]
                    gold=collections.Counter(identity(public.parse(s)) for s in truth['targets'])
                    assert gold,('empty_targets',name,qid)
                    rinv=inventory(public.parse(truth['R_smiles']))
                    unique=[];seen=set();vr=cr=0;chemical_cache={}
                    for c in pred['candidates']:
                        if c['score'] is None or not math.isfinite(c['score']) or not c['smiles']:continue
                        try:
                            if c['smiles'] not in chemical_cache:
                                mol=public.parse(c['smiles'])
                                chemical_cache[c['smiles']]=(identity(mol),inventory(mol)==rinv) if mol.GetNumAtoms() else None
                            value=chemical_cache[c['smiles']]
                            if value is None:continue
                            key,conserved=value
                            vr+=1;cr+=conserved
                            if key not in seen:unique.append(key);seen.add(key)
                        except (ValueError,RuntimeError):
                            chemical_cache[c['smiles']]=None
                            continue
                    statuses[pred['status']]+=1
                    if pred.get('error'):errors[pred['error']]+=1
                    lengths[len(unique)]+=1
                    total_raw+=len(pred['candidates']);valid_raw+=vr;conserved_raw+=cr
                    result={}
                    for k in K_VALUES:
                        hits=set(unique[:k])&set(gold)
                        row_hits=sum(gold[x] for x in hits)
                        z=dict(hits=len(hits),labels=len(gold),row_hits=row_hits,row_labels=sum(gold.values()),
                            hit=int(bool(hits)),recall=len(hits)/len(gold),fill=min(k,len(unique))/k,
                            recall_upper=min(k,len(gold))/len(gold))
                        sums[str(k)].update(z);result[str(k)]=dict(hit=z['hit'],recall=z['recall'])
                    detail.write(json.dumps(dict(query_id=qid,status=pred['status'],n_labels=len(gold),
                        effective_candidates=len(unique),below_50=len(unique)<50,metrics=result,
                        top50_whole_system_keys=unique[:50]))+'\n')
    assert seen_q==set(targets),('missing_predictions',name,len(targets)-len(seen_q))
    n=len(targets)
    summary=dict(dataset=name,queries=n,query_status=dict(statuses),unsupported_reasons=dict(errors),
        effective_candidate_histogram=dict(lengths),below_50_queries=sum(v for k,v in lengths.items() if k<50),
        zero_candidate_queries=lengths[0],mean_effective_candidates=sum(k*v for k,v in lengths.items())/n,
        raw_candidates=total_raw,valid_raw_candidates=valid_raw,conserved_raw_candidates=conserved_raw,
        raw_valid_rate=valid_raw/total_raw if total_raw else 0,metrics={})
    for k,z in sums.items():
        summary['metrics'][k]=dict(Hit=z['hit']/n,MacroRecall=z['recall']/n,
            MicroRecall=z['hits']/z['labels'],RowRecall=z['row_hits']/z['row_labels'],
            Fill=z['fill']/n,Recall_upper=z['recall_upper']/n,Hit_upper=1.0)
    write(d/(name+'_metrics.json'),summary)
    return summary

def run(seed,mode):
    d=E/f'seed_{seed}';d.mkdir(exist_ok=True)
    predictor=Predictor(seed)
    if mode=='pilot':
        pilot(seed,predictor,d)
        return
    plan=json.loads((E/'dispatch_plan.json').read_text())
    query_batch=plan['query_batch_size'];path_batch=plan['path_batch_size']
    for name,meta in predictor.manifest['datasets'].items():
        rows=[json.loads(l) for l in (E/'inputs'/name/'queries.jsonl').read_text().splitlines()]
        assert len(rows)==meta['queries']
        assert sha(E/'inputs'/name/'queries.jsonl')==meta['input_sha256']
        assert sha(E/'inputs'/name/'targets.jsonl.gz')==meta['targets_sha256']
        out=d/name;out.mkdir(exist_ok=True)
        start=time.time();completed=0
        for offset in range(0,len(rows),256):
            block=rows[offset:offset+256];dest=out/f'part_{offset//256:05d}.jsonl.gz'
            if dest.exists():
                with gzip.open(dest,'rt') as f:old=[json.loads(l)['query_id'] for l in f]
                assert old==[q['query_id'] for q in block]
                completed+=len(block);continue
            tmp=dest.with_name(dest.name+'.partial')
            with gzip.open(tmp,'wt') as f:
                for index in range(0,len(block),query_batch):
                    values=predictor.many(block[index:index+query_batch],path_batch)
                    for value in values:f.write(json.dumps(value)+'\n')
                    completed+=len(values)
                    if completed%16==0:
                        write(d/'progress.json',dict(phase='inference',dataset=name,completed=completed,total=len(rows),
                            elapsed_seconds=time.time()-start,unix=time.time()))
            os.replace(tmp,dest)
        write(d/'progress.json',dict(phase='scoring',dataset=name,completed=completed,unix=time.time()))
        score_dataset(d,name)
        write(d/(name+'_complete.json'),dict(queries=completed,elapsed_seconds=time.time()-start,unix=time.time()))
    write(d/'completion.json',dict(success=True,seed=seed,unix=time.time(),checkpoint=predictor.sel))
    write(d/'progress.json',dict(phase='completed',unix=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--mode',choices=['pilot','full'],required=True);a=p.parse_args()
    try:run(a.seed,a.mode)
    except Exception as exc:
        write(E/f'seed_{a.seed}'/'failure.json',dict(type=type(exc).__name__,error=str(exc),unix=time.time()))
        raise
