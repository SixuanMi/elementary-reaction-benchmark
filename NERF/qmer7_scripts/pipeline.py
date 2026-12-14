import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,gzip,csv,hashlib,random,heapq,time,inspect,collections
from pathlib import Path
import numpy as np,torch
from rdkit import Chem,rdBase
A=Path(__file__).resolve().parent
P=A.parent
D=Path(os.environ.get('QMER_DATA_DIR', str(P/'data')))
sys.path.insert(0,str(A))
sys.path.insert(0,str(P))
from audit import common,native,side_features,mol,allh_decoder,inv,key,sha
from model import MoleculeVAE
from dataset import TransformerDataset
from config import parser
from optimization import WarmupLinearSchedule
assert rdBase.rdkitVersion=='2026.03.1'
torch.set_num_threads(4)
CONFIG={'variant':'NERF-allH','seed':2019,'training_seeds':[2019,2020],'experiments':['mixed16'],'query_counts':{'single_label':8,'multi_label_2_to_4':8},'steps':8000,'warmup_steps':5000,'eval_steps':[1000,2000,3000,4000,5000,6000,7000,8000],'batch':8,'lr':1e-4,'scheduler':'WarmupLinearSchedule warmup5000 total8000, peak1e-4 stability diagnostic','beta':'native adaptation every100 steps','dim':256,'depth':6,'temperatures':[0.7,0.91,1.183,1.5379],'draws_per_temperature':32,'B':128,'K':[1,3,5,10,20],'selection':'lowest SHA256(seed,query_id) within each degree stratum','scope':'TRAIN-only learning diagnostic, not benchmark/test result','timing':'end-to-end query feature construction, full model forward, restoration, validation, dedup; excludes ground-truth scoring and disk I/O','sampling_order':'temperature_then_draw','full_heldout_evaluation':False}
DEVICE=os.environ.get('NERF_DEVICE','cpu')
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
SOURCE=('element','src_bond','src_aroma','src_charge','src_mask','src_segment','reactant')
def write(p,x):p.write_text(json.dumps(x,indent=2))
def hashf(f):return hashlib.sha256(json.dumps({k:np.asarray(f[k]).tolist() for k in SOURCE},sort_keys=True).encode()).hexdigest()
def source_only(smiles):
 public=common.build_query_input(smiles);m=mol(public['smiles'])
 for i,a in enumerate(m.GetAtoms()):a.SetAtomMapNum(i+1)
 f=side_features(m);assert f is not None
 out={'element':f['element'],'reactant':np.ones(len(f['element']),dtype=np.int32)}
 out.update({'src_'+k:f[k] for k in ['bond','aroma','charge','mask','segment']})
 return out

def pair(row,query):
 aligned=common.align_archived_pair(row['R_smiles'],row['P_smiles'],query['R_unmapped_smiles'])
 src=source_only(query['R_unmapped_smiles']);r=side_features(mol(aligned['R_bookkeeping_smiles']));p=side_features(mol(aligned['P_aligned_smiles']))
 assert p is not None and r is not None
 for k in ['bond','aroma','charge','mask','segment']:assert np.array_equal(src['src_'+k],r[k])
 assert np.array_equal(src['element'],r['element'])
 src.update({'tgt_'+k:p[k] for k in ['bond','aroma','charge','mask','segment']})
 return src

def tensorbatch(items):
 batch=TransformerDataset.collate_fn([TransformerDataset(False,[{k:np.array(v,copy=True) for k,v in f.items()}])[0] for f in items])
 return {k:v.to(DEVICE) for k,v in batch.items()}
def restore(output,source):
 output={k:v.detach().cpu() for k,v in output.items()};source={k:v.detach().cpu() for k,v in source.items()}
 result={'accepted':False,'complete_valid':False,'conserved':False}
 try:
  _,s,_=allh_decoder((source['element'][0],source['src_mask'][0],output['bond'][0],output['aroma'][0],output['charge'][0],None))
  result['smiles']=s;m=mol(s);result['complete_valid']=True
  expanded=Chem.AddHs(m);ki=common.canonical_graph(expanded)['smiles']
  result['key']=ki;result['inventory']=inv(m)
 except Exception as e:result['failure']=type(e).__name__+': '+str(e)[:200]
 return result

def select():
 frozen=json.loads((P/'learning_diagnostic_20261109/SELECTED.json').read_text());write(A/'SELECTED.json',frozen)
 assert len(frozen['queries'])==16 and len(frozen['rows'])==28
 return frozen['queries'],frozen['rows']

def generate(model,query,runlabel):

 if DEVICE.startswith('cuda'):torch.cuda.synchronize()
 start=time.perf_counter();source=tensorbatch([source_only(query['R_unmapped_smiles'])]);inventory=inv(mol(query['R_unmapped_smiles']));raw=[];ranked=[];seen={}
 # Labels never enter this function. Seed depends only on R and the frozen draw schedule.
 for level,temp in enumerate(CONFIG['temperatures']):
  for draw in range(CONFIG['draws_per_temperature']):
   seed=int(hashlib.sha256(f"2019|{query['R_endpoint_id']}|{level}|{draw}".encode()).hexdigest()[:15],16)
   torch.manual_seed(seed)
   rec={'run_id':runlabel,'checkpoint_sha256':getattr(model,'checkpoint_sha256',None),'query_id':query['R_endpoint_id'],'level':level,'temperature':temp,'draw':draw,'seed':seed}
   try:
    with torch.no_grad():out=model('sample',source,temp)
   except Exception as e:
    rec.update(raw=None,accepted=False,complete_valid=False,conserved=False,failure='forward:'+type(e).__name__+': '+str(e)[:200]);raw.append(rec);continue
   rec['raw']={k:v[0].tolist() for k,v in out.items()}
   rec.update(restore(out,source))
   if rec.get('complete_valid') and 'inventory' in rec:
    rec['conserved']=all(rec['inventory'][k]==inventory[k] for k in ['elements','H','charge','isotopes'])
    rec['accepted']=rec['conserved']
   if rec['accepted']:
    k=rec['key']
    if k in seen:rec['duplicate_of']=seen[k]
    else:seen[k]=len(raw);ranked.append(k)
   raw.append(rec)
 assert len(raw)==128
 if DEVICE.startswith('cuda'):torch.cuda.synchronize()
 return {'query_id':query['R_endpoint_id'],'raw':raw,'ranked_unique':ranked,'seconds':time.perf_counter()-start}

def evaluate(model,queries,rows,tag):
 before=torch.get_rng_state();cuda_before=torch.cuda.get_rng_state_all() if DEVICE.startswith('cuda') else None;was=model.training;model.eval();path=A/tag;path.mkdir(exist_ok=True);summary=[]
 try:
  with gzip.open(path/'raw_predictions.jsonl.gz','wt',compresslevel=1) as f:
   for query in queries:
    # Pass only public R fields, never labels or degree.
    public={k:query[k] for k in ['R_endpoint_id','R_unmapped_smiles']}
    result=generate(model,public,tag)
    for rec in result['raw']:f.write(json.dumps(rec,separators=(',',':'))+'\n')
    raw=result.pop('raw');result['raw_count']=len(raw);result['valid_count']=sum(x['complete_valid'] for x in raw);result['accepted_count']=sum(x['accepted'] for x in raw);result['duplicate_count']=sum('duplicate_of' in x for x in raw);summary.append(result)
 finally:
  torch.set_rng_state(before);model.train(was)
  if cuda_before is not None:torch.cuda.set_rng_state_all(cuda_before)
 # Scoring is independent and happens after candidate generation.
 labels={q['R_endpoint_id']:{key(mol(r['P_smiles'])) for r in rows if r['R_endpoint_id']==q['R_endpoint_id']} for q in queries}
 metrics={}
 for k in CONFIG['K']:
  hits=[len(set(r['ranked_unique'][:k])&labels[r['query_id']]) for r in summary]
  degrees=[len(labels[r['query_id']]) for r in summary]
  metrics[str(k)]={'MacroRecall':float(np.mean([h/d for h,d in zip(hits,degrees)])),'Hit':float(np.mean([h>0 for h in hits])),'MicroRecall':sum(hits)/sum(degrees),'Fill':float(np.mean([min(len(r['ranked_unique']),k)/k for r in summary]))}
 pool=np.mean([len(set(r['ranked_unique'])&labels[r['query_id']])/len(labels[r['query_id']]) for r in summary])
 write(path/'summary.json',{'scope':CONFIG['scope'],'query_count':len(queries),'B':128,'metrics':metrics,'pool_macro_recall':float(pool),'queries':summary})
 return metrics

def matrix(t):
 n=t.shape[1];return torch.nn.functional.one_hot(t,n).sum(2)
def decode_embedding(model,embedding,batch,latent):
 d=model.M_decoder
 x=d.transformer_encoder(embedding+d.latent_head(latent).unsqueeze(0),src_key_padding_mask=batch['src_mask'])
 b,n=batch['element'].shape;y=x.permute(1,2,0)
 return {'bond':d.bond_decoder(x,batch['src_bond'],batch['src_mask']).long(),'aroma':(d.aroma_head(y)>0).view(b,n).long(),'charge':d.charge_head(y).argmax(1)-6}
def embeddings(model,b):
 s=model.M_encoder(b['element'],b['src_bond'],b['src_aroma'],b['src_charge'],b['src_mask'],b['src_segment'],b['reactant'])
 t=model.P_encoder(b['element'],b['tgt_bond'],b['tgt_aroma'],b['tgt_charge'],b['tgt_mask'],b['tgt_segment'])
 posterior,_=model.V_encoder(s,b['src_mask'],t,b['tgt_mask'])
 return s,posterior


def posterior_probe(model,features,rows,destination):
 state=torch.get_rng_state();cuda_state=torch.cuda.get_rng_state_all() if DEVICE.startswith('cuda') else None;was=model.training;model.eval()
 try:
  with gzip.open(destination,'wt') as f,torch.no_grad():
   for feature,row in zip(features,rows):
    batch=tensorbatch([feature]);embedding,post=embeddings(model,batch)
    label=key(mol(row['P_smiles']))
    for draw in range(16):
     torch.manual_seed(32000+draw)
     out=decode_embedding(model,embedding,batch,post['mu']+torch.randn_like(post['mu'])*post['logsigma'].exp())
     rec=restore(out,batch)
     rec.update(sample_id=row['sample_id'],query_id=row['R_endpoint_id'],draw=draw,mode='posterior_uses_P_NOT_prediction',exact=rec.get('key')==label,checkpoint_sha256=model.checkpoint_sha256,raw={k:v[0].tolist() for k,v in out.items()})
     f.write(json.dumps(rec)+'\n')
 finally:
  torch.set_rng_state(state);model.train(was)
  if cuda_state is not None:torch.cuda.set_rng_state_all(cuda_state)

def learn(features,queries,rows,tag):
 torch.manual_seed(CONFIG['seed']);np.random.seed(CONFIG['seed']);random.seed(CONFIG['seed'])
 args=parser.parse_args(['--vae','--dim','256','--depth','6']);args.local_rank=DEVICE
 model=MoleculeVAE(args,100,args.dim,args.depth).to(DEVICE);opt=torch.optim.Adam(model.parameters(),lr=CONFIG['lr']);rng=np.random.RandomState(CONFIG['seed'])
 scheduler=WarmupLinearSchedule(opt,warmup_steps=CONFIG['warmup_steps'],t_total=CONFIG['steps'])
 losses=[];path=A/tag;path.mkdir(exist_ok=True);first=next(model.parameters()).detach().clone()
 with (path/'training.jsonl').open('w') as f:
  for step in range(CONFIG['steps']):
   indices=rng.randint(len(features),size=CONFIG['batch']);batch=tensorbatch([features[i] for i in indices]);opt.zero_grad();out=model('train',batch);loss=out['loss'].mean();assert torch.isfinite(loss)
   loss.backward();assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
   grads={};parameter_norms={}
   if step%100==0:
    for name,param in model.named_parameters():
     if param.grad is not None:
      group=name.split('.')[0] if not name.startswith('M_decoder.') else '.'.join(name.split('.')[:2])
      grads[group]=grads.get(group,0.)+float(param.grad.detach().double().square().sum())
      parameter_norms[group]=parameter_norms.get(group,0.)+float(param.detach().double().square().sum())
    grads={k:v**0.5 for k,v in grads.items()};parameter_norms={k:v**0.5 for k,v in parameter_norms.items()}
   lr_used=opt.param_groups[0]['lr'];opt.step();scheduler.step()
   kl=out['kl'].mean().item();beta_used=args.beta
   if step%100==0:
    if kl<0.5:args.beta*=0.9
    if kl>1:args.beta*=1.1
   losses.append(loss.item());record={'step':step+1,'loss':loss.item(),'KL':kl,'beta_used':beta_used,'beta_next':args.beta,'lr':lr_used,'lr_next':opt.param_groups[0]['lr'],'samples_seen':(step+1)*8,'gradient_norms':grads,'parameter_norms':parameter_norms,'sample_indices':indices.tolist(),'bond_loss':out['bond_loss'].mean().item(),'charge_loss':out['charge_loss'].mean().item(),'aroma_loss':out['aroma_loss'].mean().item()}
   f.write(json.dumps(record)+'\n')
   if (step+1)%100==0:f.flush();print(tag,record,flush=True)
   if step+1 in CONFIG['eval_steps']:
    checkpoint=path/f'step_{step+1:05d}.pt'
    torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'step':step+1,'beta':args.beta,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if DEVICE.startswith('cuda') else None,'numpy_rng':rng.get_state(),'python_rng':random.getstate(),'config':CONFIG},checkpoint)
    model.checkpoint_sha256=sha(checkpoint)
    evaluate(model,queries,rows,tag+f'/step_{step+1:05d}_prior')
    posterior_probe(model,features,rows,path/f'step_{step+1:05d}_posterior.jsonl.gz')
    print('EVALUATION_COMPLETE',tag,step+1,flush=True)
 assert not torch.equal(first,next(model.parameters()).detach())
 ckpt=path/'final.pt';torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'step':CONFIG['steps'],'scheduler':scheduler.state_dict(),'beta':args.beta,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if DEVICE.startswith('cuda') else None,'numpy_rng':rng.get_state(),'python_rng':random.getstate(),'config':CONFIG},ckpt)
 checkpoint_hash=sha(ckpt);model.checkpoint_sha256=checkpoint_hash
 source=tensorbatch([source_only(queries[0]['R_unmapped_smiles'])]);model.eval();torch.manual_seed(997)
 with torch.no_grad():expected=model('sample',source,0.7)
 # Load only our own freshly created checkpoint, which includes numpy RNG state.
 state=torch.load(ckpt,weights_only=False);model.load_state_dict(state['model'],strict=True);torch.manual_seed(997)
 with torch.no_grad():actual=model('sample',source,0.7)
 assert all(torch.equal(expected[k],actual[k]) for k in expected)
 metrics=evaluate(model,queries,rows,tag+'/prior')
 write(path/'RESULT.json',{'steps':CONFIG['steps'],'checkpoint_sha256':checkpoint_hash,'row_count':len(features),'loss_first50_mean':float(np.mean(losses[:50])),'loss_last50_mean':float(np.mean(losses[-50:])),'reload_sampling_equal':True,'metrics':metrics,'config':CONFIG})
 return model

def main():
 assert DEVICE=='cuda:0' and torch.cuda.is_available() and torch.cuda.device_count()==1
 write(A/'GPU_ENV.json',{'device':torch.cuda.get_device_name(0),'memory_bytes':torch.cuda.get_device_properties(0).total_memory,'torch':torch.__version__,'cuda':torch.version.cuda,'rdkit':rdBase.rdkitVersion,'precision':'FP32; AMP off; TF32 off'})
 assert not (A/'COMPLETE.json').exists();write(A/'CONFIG.json',CONFIG)
 frozen=json.loads((D/'FILES_SHA256.json').read_text())['files']
 inputs={name:sha(D/name) for name in ['train.csv.gz','train_queries.jsonl.gz','r_only_adapter.py']}
 assert all(inputs[k]==frozen[k]['sha256'] for k in inputs)
 write(A/'MANIFEST.json',{'inputs':inputs,'rdkit':rdBase.rdkitVersion,'torch':torch.__version__,'numpy':np.__version__,'source_hashes':{f:sha(P/f) for f in ['model.py','layer.py','preprocess.py','utils.py']},'script':sha(Path(__file__)),'frozen_selection_sha256':sha(P/'learning_diagnostic_20261109/SELECTED.json'),'config':CONFIG})
 old=json.loads((P/'learning_diagnostic_20261109/MANIFEST.json').read_text())
 assert all(sha(P/f)==h for f,h in old['source_hashes'].items())
 queries,rows=select();lookup={q['R_endpoint_id']:q for q in queries};features=[];byq={}
 for row in rows:
  f=pair(row,lookup[row['R_endpoint_id']]);h=hashf(f);q=row['R_endpoint_id'];assert h==hashf(source_only(lookup[q]['R_unmapped_smiles']));assert byq.setdefault(q,h)==h;features.append(f)
 assert key(mol('[H]O[H].[H]O[H]'))!=key(mol('[H]O[H]'))
 first={}
 for i,r in enumerate(rows):first.setdefault(r['R_endpoint_id'],i)
 single=[features[i] for i in first.values()];single_rows=[rows[i] for i in first.values()]
 write(A/'INPUT_TESTS.json',{'source_hash_invariant':True,'all_selected_labels_loaded':True,'fragment_multiplicity_distinguished':True,'queries':len(queries),'multi_rows':len(rows),'single_rows':len(single),'test_data_used':False})
 # On-node GPU preflight: original sampler equivalence, RNG isolation and backward.
 torch.manual_seed(2019);args=parser.parse_args(['--vae','--dim','256','--depth','6']);args.local_rank=DEVICE
 check=MoleculeVAE(args,100,args.dim,args.depth).to(DEVICE);check.eval();b=tensorbatch([features[0]])
 with torch.no_grad():
  embedding,_=embeddings(check,b);torch.manual_seed(717);expected=check('sample',{k:b[k] for k in SOURCE},1.)
  torch.manual_seed(717);actual=decode_embedding(check,embedding,b,torch.randn(1,256).to(DEVICE))
  assert all(torch.equal(expected[k],actual[k]) for k in expected)
 check.checkpoint_sha256=None;cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state_all()
 posterior_probe(check,[features[0]],[rows[0]],A/'gpu_preflight_posterior.jsonl.gz')
 assert torch.equal(cpu_rng,torch.get_rng_state()) and all(torch.equal(x,y) for x,y in zip(gpu_rng,torch.cuda.get_rng_state_all()))
 check.train();loss=check('train',tensorbatch(features[:4]))['loss'].mean();assert torch.isfinite(loss);loss.backward()
 assert all(torch.isfinite(param.grad).all() for param in check.parameters() if param.grad is not None)
 write(A/'GPU_TESTS.json',{'passed':True,'manual_prior_equals_native':True,'posterior_rng_isolated':True,'backward_finite':True,'device':str(next(check.parameters()).device)})
 del check;torch.cuda.empty_cache()
 runs=[]
 for seed in [2019,2020]:
  tag=f'mixed16_seed{seed}';path=A/tag;path.mkdir(exist_ok=True);CONFIG['seed']=seed
  write(path/'RUN_INPUT.json',{'queries':queries,'rows':rows,'config':dict(CONFIG),'experiment':'mixed16','selection':'original16R all28 training labels'})
  torch.manual_seed(seed);args=parser.parse_args(['--vae','--dim','256','--depth','6']);args.local_rank=DEVICE
  initial=MoleculeVAE(args,100,args.dim,args.depth).to(DEVICE);evaluate(initial,queries,rows,tag+'/initial_prior');del initial
  torch.cuda.reset_peak_memory_stats();learn(features,queries,rows,tag)
  write(path/'GPU_MEMORY.json',{'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved()});runs.append(tag)
 write(A/'COMPLETE.json',{'execution_complete':True,'full_training':False,'heldout_test_evaluation':False,'runs':runs})
if __name__=='__main__':main()
