"""Deterministic audit only. Original NERF code is imported, never patched."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import sys,csv,gzip,json,time,hashlib,argparse,multiprocessing as mp,collections,itertools,traceback,importlib.util
from pathlib import Path
import numpy as np
import torch
from rdkit import Chem,RDLogger,rdBase
ROOT=Path(__file__).resolve().parent.parent
DATA=Path(os.environ.get('QMER_DATA_DIR', str(ROOT/'data')))
ADAPTER_PATH=Path(os.environ.get('QMER_ADAPTER_PATH', str(ROOT.parent/'shared/r_only_adapter.py')))
sys.path.insert(0,str(ROOT))
import preprocess as native
from utils import result2mol
import utils,inspect
# Explicit experimental decoder-only change; original utils.py remains unchanged.
_decoder_source=inspect.getsource(result2mol).replace("def result2mol(","def result2mol_allh(").replace("a = Chem.Atom(element[i])", "a = Chem.Atom(element[i]); a.SetNoImplicit(True)")
_decoder_ns=dict(vars(utils));exec(_decoder_source,_decoder_ns);allh_decoder=_decoder_ns["result2mol_allh"]
spec=importlib.util.spec_from_file_location('frozen_r_only',ADAPTER_PATH);common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
RDLogger.DisableLog('rdApp.*');torch.set_num_threads(1)
assert rdBase.rdkitVersion=='2026.03.1',rdBase.rdkitVersion

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,x):
 tmp=Path(str(p)+'.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def mol(s):return common.parse(s)
def key(m,expand=False):
 m=Chem.Mol(m)
 if expand:m=Chem.AddHs(m)
 return common.canonical_graph(m)['smiles']
def inv(m):
 x=Chem.AddHs(m)
 return dict(elements=sorted(collections.Counter(a.GetAtomicNum() for a in x.GetAtoms()).items()),H=sum(a.GetAtomicNum()==1 for a in x.GetAtoms()),charge=sum(a.GetFormalCharge() for a in x.GetAtoms()),radicals=sum(a.GetNumRadicalElectrons() for a in x.GetAtoms()),isotopes=sorted(collections.Counter((a.GetAtomicNum(),a.GetIsotope()) for a in x.GetAtoms()).items()))
def mstate(m):return sorted((a.GetAtomMapNum(),*common.atom_features(a)) for a in m.GetAtoms())
def mapping(m):return {a.GetAtomMapNum():(a.GetAtomicNum(),a.GetIsotope()) for a in m.GetAtoms()}
def fragments(m):return sorted(key(f,True) for f in Chem.GetMolFrags(m,asMols=True))
def matrix(b):
 n=len(b);w=np.zeros((n,n),dtype=np.int64)
 for i in range(n):np.add.at(w[i],b[i],1)
 return w
def replay(b):
 w=matrix(b);v=(w+w.T)/2;out=[]
 for _ in range(6):
  ix=v.argmax(1);out.append(ix);v[np.arange(len(w)),ix]-=1
 return bool(np.array_equal(matrix(np.stack(out,axis=1)),w))
def fhash(f):return digest({k:np.asarray(f[k]).tolist() for k in ('element','src_bond','src_aroma','src_charge','src_mask','src_segment','reactant')})
def side_features(m,reindex=False):
 m=Chem.Mol(m)
 if reindex:
  for i,a in enumerate(m.GetAtoms()):a.SetAtomMapNum(i+1)
 return native.molecule(list(Chem.GetMolFrags(m,asMols=True)),m.GetNumAtoms())
def encode_status(f):
 if f is None:return 'MAX_BONDS'
 if not 0<len(f['element'])<=150:return 'length'
 if np.any(f['element']<=0) or np.any(f['element']>=100):return 'element'
 if np.max(f['segment'])>=30:return 'segments'
 if np.max(abs(f['charge']))>6:return 'charge'
 return 'ok'
def restore(f,reference,decoder=result2mol):
 out={'decode_ok':False,'full_sanitize_ok':False,'graph_equal':False}
 try:
  _,s,v=decoder(tuple(torch.as_tensor(f[k]) for k in ['element','mask','bond','aroma','charge'])+(None,))
  out.update(decode_ok=True,decoded=s,native_valid=bool(v))
  d=mol(s);out['full_sanitize_ok']=True
  ri,di=inv(reference),inv(d)
  out.update({k+'_equal':ri[k]==di[k] for k in ri})
  out['fragment_multiset_equal']=fragments(reference)==fragments(d)
  # Dataset identity is explicit-H; expansion makes representation-equivalent implicit H explicit.
  out['graph_equal']=key(reference)==key(d,True)
  try:out['strict_frozen_graph_equal']=key(reference)==key(d)
  except Exception as e:
   out['strict_frozen_graph_equal']=False;out['strict_key_error']=type(e).__name__+': '+str(e)[:180]
 except Exception as e:out['error']=type(e).__name__+': '+str(e)[:180]
 return out

def endpoint(row):
 out={k:row[k] for k in ['node_number','endpoint_id','node_role','in_fit','full_n_products','exported_n_labels']};out['input']=row['canonical_unmapped_smiles']
 try:
  r=mol(out['input']);public=common.canonical_graph(r)
  out['public_hash_match']=common.input_hash(public)==row['public_input_sha256']
  out['identity_fixedpoint']=public['smiles']==out['input'];out['reference_addHs_unchanged']=key(r)==key(r,True)
  out['reference_inventory']=inv(r);out['atoms']=r.GetNumAtoms();out['fragments']=len(Chem.GetMolFrags(r))
  out['attached_H']=sum(a.GetNumExplicitHs()+a.GetNumImplicitHs() for a in r.GetAtoms())
  for i,a in enumerate(r.GetAtoms()):a.SetAtomMapNum(i+1)
  s=Chem.MolToSmiles(r,canonical=False,isomericSmiles=True,allHsExplicit=True)
  d=Chem.MolFromSmiles(s);out['default_parser_atoms']=d.GetNumAtoms()
  out['parser_changed_nodes']=d.GetNumAtoms()!=r.GetNumAtoms();out['parser_changed_inventory']=inv(d)!=inv(r)
  maps=[a.GetAtomMapNum() for a in d.GetAtoms()];out['parser_maps_contiguous']=sorted(maps)==list(range(1,d.GetNumAtoms()+1))
  for variant,reindex in [('native_indexing',False),('parser_reindexed_diagnostic',True)]:
   v={'encode_ok':False}
   try:
    f=side_features(d,reindex);status=encode_status(f);v['status']=status
    if status=='ok':
     v['encode_ok']=True;v['oracle_slot_replay']=replay(f['bond']);v.update(restore(f,r))
     v['feature_hash']=digest({k:a.tolist() for k,a in f.items()})
   except Exception as e:v['status']=type(e).__name__;v['error']=str(e)[:180]
   out[variant]=v
  f=side_features(r,True);v={'encode_ok':False,'status':encode_status(f)}
  if v['status']=='ok':
   v['encode_ok']=True;v['oracle_slot_replay']=replay(f['bond']);v.update(restore(f,r,allh_decoder));v['feature_hash']=digest({k:a.tolist() for k,a in f.items()})
  out['allH_noImplicit_diagnostic']=v
 except Exception as e:out['fatal']=type(e).__name__+': '+str(e)[:180]
 return out

def reaction(row):
 out={k:row[k] for k in ['sample_id','record_id','split','R_endpoint_id','P_endpoint_id','R_node_number','P_node_number']}
 out['native_accept']=False
 try:
  r,p=mol(row['R_smiles']),mol(row['P_smiles']);ri,pi=mapping(r),mapping(p)
  maps=[a.GetAtomMapNum() for a in r.GetAtoms()];pmaps=[a.GetAtomMapNum() for a in p.GetAtoms()]
  out['maps_unique_positive']=min(maps+pmaps)>0 and len(maps)==len(set(maps)) and len(pmaps)==len(set(pmaps))
  out['mapped_inventory_equal']=ri==pi;out['original_maps_contiguous']=sorted(maps)==list(range(1,len(maps)+1))
  out['declared_atom_count_match']=len(maps)==len(pmaps)==int(row['n_atoms'])
  out['total_charge_conserved']=inv(r)['charge']==inv(p)['charge']
  # Raw source roles use target membership. Complete mapped inventory implies all-one.
  out['native_role_all_one']=all(any(a.GetAtomMapNum() in pi for a in frag.GetAtoms()) for frag in Chem.GetMolFrags(r,asMols=True))
  try:
   public=common.canonical_graph(r);out['r_only_canonical_match']=public['smiles']==row['R_unmapped_smiles'];out['r_only_hash']=common.input_hash(public)
  except Exception as e:out['public_input_error']=type(e).__name__+': '+str(e)
  # Preserve all original H only for physical capacity diagnostics, not as an implemented model variant.
  if out['maps_unique_positive'] and out['mapped_inventory_equal']:
   ordering={m:i+1 for i,m in enumerate(sorted(ri))}
   rr,pp=Chem.Mol(r),Chem.Mol(p)
   for m in [rr,pp]:
    for a in m.GetAtoms():a.SetAtomMapNum(ordering[a.GetAtomMapNum()])
   fr,fp=side_features(rr),side_features(pp)
   out['preserved_nodes_slot6']=fr is not None and fp is not None
   out['preserved_nodes_model_ranges']=all(encode_status(f)=='ok' for f in [fr,fp])
   if out['preserved_nodes_slot6']:
    wr,wp=matrix(fr['bond']),matrix(fp['bond']);delta=wp-wr
    out['preserved_nodes_max_c']=int(np.maximum(delta,0).sum(1).max())
    out['preserved_nodes_diff4']=out['preserved_nodes_max_c']<=4
  try:
   f=native.reaction((row['R_smiles'],row['P_smiles']))
   if f is None:out['native_reason']='returned_None'
   else:
    out['native_accept']=True;out['native_reason']='accepted';out['raw_source_hash']=fhash(f)
    out['native_role_tensor_all_one']=bool(np.all(f['reactant']==1))
    target={'element':f['element'],**{k:f['tgt_'+k] for k in ['mask','bond','aroma','charge','segment']}}
    out['native_model_ranges']=bool(encode_status(target)=='ok' and len(f['element'])<=150 and max(f['src_segment'])<30)
    out['native_oracle_slot_replay']=replay(f['tgt_bond'])
    out['native_target_roundtrip']=restore(target,p)
  except Exception as e:out['native_reason']=type(e).__name__;out['native_error']=str(e)[:180]
 except Exception as e:out['fatal']=type(e).__name__+': '+str(e)[:180]
 return out

def chunk_worker(task):
 mode,rows=task
 return [(endpoint(x) if mode=='endpoints' else reaction(x)) for x in rows]
def chunks(mode,path,limit):
 with gzip.open(path,'rt',newline='') as f:
  rows=iter(csv.DictReader(f));rows=itertools.islice(rows,limit) if limit else rows
  while True:
   batch=list(itertools.islice(rows,128))
   if not batch:break
   yield mode,batch

def aggregate(out,mode,path,workers,limit,source_seen):
 count=collections.Counter();examples={};t=time.time();hashsets={};collisions={}
 with mp.get_context('fork').Pool(workers) as pool,gzip.open(out/(mode+'.jsonl.gz'),'wt',compresslevel=1) as f:
  for records in pool.imap(chunk_worker,chunks('endpoints' if mode=='endpoints' else 'reactions',path,limit),chunksize=1):
   for x in records:
    f.write(json.dumps(x,separators=(',',':'))+'\n');count['total']+=1
    def add(prefix,obj):
     for k,v in obj.items():
      if isinstance(v,bool):count[prefix+k+':'+str(v)]+=1
      elif k in ['status','native_reason']:count[prefix+k+':'+str(v)]+=1
    add('',x)
    if mode=='endpoints':
     for v in ['native_indexing','parser_reindexed_diagnostic','allH_noImplicit_diagnostic']:
      add(v+'.',x.get(v,{}))
      h=x.get(v,{}).get('feature_hash');h=(v,h) if h else None
      if h:
       if h in hashsets and hashsets[h]!=x['endpoint_id']:
        count[v+'.feature_collision_endpoints']+=1
        pairs=collisions.setdefault(v,[])
        if len(pairs)<100:pairs.append({'first_endpoint_id':hashsets[h],'other_endpoint_id':x['endpoint_id'],'feature_hash':h[1]})
       else:hashsets[h]=x['endpoint_id']
    else:
     add('native_target_roundtrip.',x.get('native_target_roundtrip',{}))
     q=x['R_endpoint_id']
     h=x.get('r_only_hash');raw=x.get('raw_source_hash')
     if h:
      prev=source_seen.setdefault(q,[h,raw,0,False,False]);prev[2]+=1
      if h!=prev[0]:prev[3]=True
      if raw and prev[1] and raw!=prev[1]:prev[4]=True
      if raw and not prev[1]:prev[1]=raw
    reason=x.get('native_reason','endpoint')
    if len(examples.setdefault(reason,[]))<8:examples[reason].append(x)
   if count['total']%10240==0:
    write(out/(mode+'.progress.json'),{'counts':dict(count),'elapsed_s':time.time()-t})
 result={'counts':dict(count),'elapsed_s':time.time()-t,'examples':examples,'collision_examples':collisions}
 write(out/(mode+'.summary.json'),result);return result

def run():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--workers',type=int,default=1);ap.add_argument('--limit',type=int,default=0);a=ap.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);assert not (out/'COMPLETE.json').exists()
 manifest={'python':sys.version,'torch':torch.__version__,'rdkit':rdBase.rdkitVersion,'numpy':np.__version__,'dataset':str(DATA),'limit_first_rows_per_file':a.limit,'workers':a.workers,'input_hashes':{},'code_hashes':{}}
 for name in ['preprocess.py','utils.py','layer.py','model.py','main.py','dataset.py','config.py','optimization.py']:
  manifest['code_hashes'][name]=sha(ROOT/name)
  assert manifest['code_hashes'][name]==json.loads((ROOT/'audit_20261106/full/manifest.json').read_text())['code_hashes'][name], 'Upstream source changed: '+name
 expected=json.loads((DATA/'FILES_SHA256.json').read_text())['files']
 for name in ['endpoints.csv.gz','train.csv.gz','val.csv.gz','test.csv.gz','r_only_adapter.py']:
  actual=sha(DATA/name);manifest['input_hashes'][name]=actual;assert actual==expected[name]['sha256'],name
 write(out/'manifest.json',manifest)
 seen={};results={}
 for name in ['endpoints','train','val','test']:
  results[name]=aggregate(out,name,DATA/(name+'.csv.gz'),a.workers,a.limit,seen)
  print(json.dumps({'completed':name,'counts':results[name]['counts']}),flush=True)
 source={'queries_observed':len(seen),'queries_multiple_rows':sum(x[2]>1 for x in seen.values()),'r_only_hash_conflict_queries':sum(x[3] for x in seen.values()),'native_source_hash_conflict_queries':sum(x[4] for x in seen.values())}
 write(out/'source_independence.json',source)
 with gzip.open(out/'source_query_status.jsonl.gz','wt',compresslevel=1) as f:
  for q,x in seen.items():f.write(json.dumps({'query_id':q,'r_only_hash':x[0],'first_native_hash':x[1],'rows':x[2],'r_only_conflict':x[3],'native_conflict':x[4]})+'\n')
 if not a.limit:
  for k,n in {'endpoints':861888,'train':2808778,'val':351080,'test':351114}.items():assert results[k]['counts']['total']==n,(k,results[k]['counts']['total'])
 write(out/'COMPLETE.json',{'audit_execution_complete':True,'full_data':not bool(a.limit),'summary':{k:v['counts'] for k,v in results.items()},'source_independence':source,'not_model_accuracy':True})
if __name__=='__main__':run()
