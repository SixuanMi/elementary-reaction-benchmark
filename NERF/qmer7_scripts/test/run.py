from pathlib import Path
_review_root = Path(__file__).resolve().parent
if __name__ == '__main__' and (_review_root.parent/'BEST_LAST_VAL.json').is_file() and not (_review_root/'CONFIG.json').exists():
    print('Validation comparison complete. Full test awaits checkpoint choice.', flush=True)
    raise SystemExit(0)

import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,gzip,time,hashlib,collections,concurrent.futures,multiprocessing,shutil,traceback
from pathlib import Path
A=Path(__file__).resolve().parent;P=A.parents[2]
sys.path.insert(0,str(P/'audit_rdkit20260301_20261109'));sys.path.insert(0,str(P))
import numpy as np,torch
from rdkit import Chem,rdBase
from audit import common,mol,side_features,encode_status,allh_decoder,sha,write
from identity import identity
from model import MoleculeVAE
from config import parser
from dataset import TransformerDataset
C=json.loads((A/'CONFIG.json').read_text());MODEL=None

def initialize():
 global MODEL
 assert rdBase.rdkitVersion=='2026.03.1';assert torch.cuda.is_available()
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 args=parser.parse_args(['--vae','--dim','256','--depth','6']);args.local_rank='cuda:0'
 MODEL=MoleculeVAE(args,100,256,6).cuda();saved=torch.load(C['checkpoint'],map_location='cpu',weights_only=False)
 assert saved['config']['seed']==C['training_seed'] and saved['epoch_index']==C['checkpoint_epoch'] and saved['global_step']==C['checkpoint_epoch']*5486 and saved['beta']==0.1;MODEL.load_state_dict(saved['model'],strict=True);del saved;MODEL.eval()
 assert all(torch.isfinite(p).all().item() for p in MODEL.parameters())

def source(row):
 assert set(row)=={'query_id','R_smiles'}
 pub=common.build_query_input(row['R_smiles']);m=mol(pub['smiles'])
 if any(a.GetIsotope() or a.GetNumRadicalElectrons() or a.GetNumExplicitHs() or a.GetNumImplicitHs() for a in m.GetAtoms()):return None,'unsupported_isotope_radical_or_H_inventory'
 for i,a in enumerate(m.GetAtoms()):a.SetAtomMapNum(i+1)
 f=side_features(m);status=encode_status(f)
 if status!='ok':return None,'model_capacity:'+status
 item={'element':f['element'],'reactant':np.ones(len(f['element']),dtype=np.int32)}
 item.update({'src_'+k:f[k] for k in ['bond','aroma','charge','mask','segment']})
 b=TransformerDataset.collate_fn([TransformerDataset(False,[item])[0]])
 return {k:v.cuda() for k,v in b.items()},None

def seed(qid,level):return int(hashlib.sha256(f"{C['sampling_seed']}|{qid}|{level}".encode()).hexdigest()[:15],16)
def encode(b):return MODEL.M_encoder(b['element'],b['src_bond'],b['src_aroma'],b['src_charge'],b['src_mask'],b['src_segment'],b['reactant'])
def decode_batch(embedding,b,temperature):
 return MODEL.M_decoder.sample(embedding.expand(-1,32,-1).contiguous(),b['src_bond'].expand(32,-1,-1).contiguous(),b['src_mask'].expand(32,-1).contiguous(),temperature)

def generate(row):
 start=time.time();b,error=source(row)
 r={'query_id':row['query_id'],'status':'ok','candidates':[],'attempted_draws':0}
 if error:r.update(status='unsupported_input',error=error,seconds=time.time()-start);return r
 with torch.no_grad():
  emb=encode(b);element=b['element'][0].cpu();mask=b['src_mask'][0].cpu()
  for level,temp in enumerate(C['temperatures']):
   torch.manual_seed(seed(row['query_id'],level));o=decode_batch(emb,b,temp);assert all(torch.isfinite(v).all().item() for v in o.values());o={k:v.cpu() for k,v in o.items()}
   for draw in range(32):
    candidate={'temperature':temp,'draw':draw,'smiles':None}
    try:
     _,s,_=allh_decoder((element,mask,o['bond'][draw],o['aroma'][draw],o['charge'][draw],None));candidate['smiles']=s
    except (ValueError,RuntimeError) as exc:candidate['decode_error']=type(exc).__name__+':'+str(exc)[:160]
    r['candidates'].append(candidate)
 r.update(attempted_draws=128,n_atoms=int(b['element'].shape[1]),seconds=time.time()-start);assert len(r['candidates'])==128
 return r

def worker(task):
 name,part,rows=task;d=A/'results'/name;dest=d/f'part_{part:05d}.jsonl.gz'
 if dest.exists():
  with gzip.open(dest,'rt') as f:old=[json.loads(l) for l in f]
  assert [r['query_id'] for r in old]==[r['query_id'] for r in rows]
  return {'dataset':name,'part':part,'rows':len(rows),'resumed':True}
 start=time.time();tmp=Path(str(dest)+'.partial')
 with gzip.open(tmp,'wt',compresslevel=1) as f:
  for row in rows:f.write(json.dumps(generate(row),separators=(',',':'))+'\n')
 tmp.replace(dest);return {'dataset':name,'part':part,'rows':len(rows),'seconds':time.time()-start}

def score_tests():
 import score
 old=score.E;fixture=A/'score_test';inputs=fixture/'inputs'/'synthetic';inputs.mkdir(parents=True,exist_ok=True);pred=fixture/'pred';(pred/'synthetic').mkdir(parents=True,exist_ok=True)
 truth=[dict(query_id='a',R_smiles='O',targets=['O','C','O']),dict(query_id='b',R_smiles='O',targets=['O'])]
 with gzip.open(inputs/'targets.jsonl.gz','wt') as f:
  for r in truth:f.write(json.dumps(r)+'\n')
 with gzip.open(pred/'synthetic/part_00000.jsonl.gz','wt') as f:
  for r in [dict(query_id='a',status='ok',candidates=[dict(smiles=s) for s in ['O','O','C','N','invalid']]),dict(query_id='b',status='unsupported_input',candidates=[])]:f.write(json.dumps(r)+'\n')
 score.E=fixture
 try:
  out=score.score_dataset(pred,'synthetic');assert out['mean_effective_candidates']==1.5;assert out['metrics']['1']['Hit']==.5;assert out['metrics']['1']['MacroRecall']==.25;assert out['metrics']['1']['RowRecall']==.5;assert out['metrics']['3']['MacroRecall']==.5;assert out['metrics']['3']['RowRecall']==.75
 finally:score.E=old
 assert identity(mol('O'))==identity(mol('[H]O[H]'));assert identity(mol('O.O'))!=identity(mol('O'));assert identity(mol('[OH2:5]'))==identity(mol('O'))
 write(A/'SCORING_TESTS.json',{'passed':True,'duplicate_collapse':True,'fragment_multiplicity':True,'whole_system_identity':True,'unsupported_retained':True,'no_conservation_filter':True,'macro_micro_row_formulas':True})

def preflight(rows):
 global MODEL
 initialize();score_tests();checks=[]
 import importlib.util
 spec=importlib.util.spec_from_file_location('reference_run',P/'eval_ckpt035_id_ood_20261113'/'run.py')
 ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
 ref.MODEL=MODEL
 assert ref.C['temperatures']==C['temperatures'] and ref.C['sampling_seed']==C['sampling_seed']
 for name,qs in rows.items():
  # Source-only selection includes the largest R in the published input list.
  candidates=qs[:4]+[max(qs,key=lambda q:len(q['R_smiles']))];start=time.time();supported=0;details=[]
  for row in candidates:
   b,err=source(row)
   if err:details.append({'query_id':row['query_id'],'error':err});continue
   supported+=1
   with torch.no_grad():
    emb=encode(b);repeat={k:v.repeat((32,)+(1,)*(v.ndim-1)) for k,v in b.items()};s=seed(row['query_id'],0)
    torch.manual_seed(s);native=MODEL('sample',repeat,.7)
    torch.manual_seed(s);cached=decode_batch(emb,b,.7)
    changed_draws=[i for i in range(32) if any(not torch.equal(native[k][i],cached[k][i]) for k in native)]
    def decoded(out,i):
     pred=tuple(out[k][i].cpu() for k in ('bond','aroma','charge'))
     try:return allh_decoder((b['element'][0].cpu(),b['src_mask'][0].cpu(),*pred,None))[1]
     except (ValueError,RuntimeError):return None
    changed_candidates=sum(decoded(native,i)!=decoded(cached,i) for i in changed_draws)
   result=generate(row);again=generate(row);assert result['candidates']==again['candidates']==ref.generate(row)['candidates'];details.append({'query_id':row['query_id'],'n_atoms':result['n_atoms'],'seconds':result['seconds'],'draws':len(result['candidates']),'native_different_draws_at_0_7':len(changed_draws),'native_different_smiles_at_0_7':changed_candidates})
  assert supported>0,('all_pilot_inputs_unsupported',name)
  checks.append({'dataset':name,'details':details,'seconds':time.time()-start})
 write(A/'PREFLIGHT.json',{'passed':True,'matches_previous_benchmark_generator':True,'replay_identical':True,'source_only':True,'datasets':checks,'gpu':torch.cuda.get_device_name(0),'memory_GiB':torch.cuda.max_memory_allocated()/2**30,'rdkit':rdBase.rdkitVersion,'torch':torch.__version__})
 MODEL=None;torch.cuda.empty_cache()

def main():
 for path,h in C['code_hashes'].items():assert sha(path)==h,('source_changed',path)
 assert sha(C['checkpoint'])==C['checkpoint_sha256'];rows={}
 for name,m in C['datasets'].items():
  assert sha(m['queries_path'])==m['input_sha256'];assert sha(m['targets_path'])==m['targets_sha256']
  qs=[json.loads(l) for l in Path(m['queries_path']).read_text().splitlines()];assert len(qs)==m['queries'];assert len(set(q['query_id'] for q in qs))==len(qs);rows[name]=qs
 (A/'results').mkdir(exist_ok=True)
 preflight(rows);print('PREFLIGHT_PASSED',flush=True)
 tasks=[]
 for name,qs in rows.items():
  (A/'results'/name).mkdir(exist_ok=True)
  tasks.extend((name,i//64,qs[i:i+64]) for i in range(0,len(qs),64))
 done=collections.Counter();resumed=collections.Counter();start=time.time()
 execution={'workers':C['workers']}
 with concurrent.futures.ProcessPoolExecutor(max_workers=execution['workers'],mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
  pending=[pool.submit(worker,t) for t in tasks]
  with (A/'timing.jsonl').open('a',buffering=1) as log:
   for f in concurrent.futures.as_completed(pending):
    r=f.result();done[r['dataset']]+=r['rows'];resumed[r['dataset']]+=r['rows'] if r.get('resumed') else 0;log.write(json.dumps(r)+'\n');write(A/'PROGRESS.json',{'phase':'inference','completed_queries':dict(done),'resumed_queries':dict(resumed),'workers':execution['workers'],'total_queries':{k:len(v) for k,v in rows.items()},'elapsed_seconds':time.time()-start,'time':time.time()})
 print('INFERENCE_COMPLETE',flush=True);write(A/'INFERENCE_COMPLETE.json',{'success':True,'queries':dict(done),'seconds':time.time()-start})

if __name__=='__main__':
 try:main()
 except Exception as exc:
  write(A/'FAILURE.json',{'type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc(),'time':time.time()});raise
