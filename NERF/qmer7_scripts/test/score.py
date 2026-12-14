from pathlib import Path
_review_root = Path(__file__).resolve().parent
if __name__ == '__main__' and (_review_root.parent/'BEST_LAST_VAL.json').is_file() and not (_review_root/'CONFIG.json').exists():
    print('Validation comparison complete. Full test awaits checkpoint choice.', flush=True)
    raise SystemExit(0)

import os,sys,json,gzip,collections,math
from pathlib import Path
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A.parent))
from audit import write
E=Path(os.environ.get('QMER_EVAL_ROOT', str(A.parents[1]/'data/eval')))
K_VALUES=[1,3,5,10,20,30,50]
def score_dataset(d,name):
    from identity import identity,public,inventory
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
                        if not c['smiles']:continue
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
if __name__=="__main__":
 for name in ["id_test","ood_size","ood_element"]:
  result=score_dataset(A/"results",name);print(name,json.dumps(result),flush=True)
 import subprocess
 subprocess.run([sys.executable,str(A/"summarize.py")],check=True)
 write(A/"COMPLETE.json",{"success":True,"checkpoint_epoch":json.loads((A/"CONFIG.json").read_text())["checkpoint_epoch"],"datasets":["id_test","ood_size","ood_element"],"sampling_draws":128})
