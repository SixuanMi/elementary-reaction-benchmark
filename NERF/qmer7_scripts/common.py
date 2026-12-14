import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,json,math,random,copy,time,threading,subprocess
from pathlib import Path
import numpy as np,torch
from torch.utils.data import Sampler,DataLoader
A = Path(__file__).resolve().parent
P_ROOT = A.parent
REFERENCE = A

sys.path.insert(0, str(A))
sys.path.insert(0, str(P_ROOT))
from cache_val import P,Cached,collate,worker_init,sha,write
from pipeline import MoleculeVAE,parser,WarmupLinearSchedule
TRAIN=Path(os.environ.get('NERF_TRAIN_CACHE', str(P/'cache_train_allh_rdkit20260301_v1')))
VAL=Path(os.environ.get('NERF_VAL_CACHE', str(P/'cache_val_allh_rdkit20260301_v1')))
NTRAIN=2808778;NVAL=351080;STEPS_EPOCH=math.ceil(NTRAIN/512)
POLICY=json.loads((REFERENCE/'POLICY.json').read_text())
SEED=int(os.environ.get('NERF_SEED','2025'))
RUN_DIR=Path(os.environ.get('NERF_RUN_DIR', str(A / f'runs/seed_{SEED}')))
RUN_DIR.mkdir(parents=True, exist_ok=True)
CONFIG={'epochs':300,'batch':512,'peak_lr':1e-4,'warmup_steps':5000,'steps_per_epoch':STEPS_EPOCH,'total_steps':300*STEPS_EPOCH,'seed':SEED,'drop_last':False,'precision':'FP32 AMP/TF32 off','dim':256,'depth':6,'dropout':0.1,'beta_initial':0.1,'beta_rule':'fixed at 0.1 throughout','epoch_shuffle':'numpy RandomState(seed+epoch_index), permutation, no replacement',**POLICY}
CONFIG['selection']='minimum mean full-validation reconstruction_loss + 0.1*KL among all 300 epoch checkpoints; tie earlier step'
def configure():
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 torch.manual_seed(CONFIG['seed']);np.random.seed(CONFIG['seed']);random.seed(CONFIG['seed'])
def model_optimizer(device='cuda:0'):
 args=parser.parse_args(['--vae','--dim','256','--depth','6','--seed',str(CONFIG['seed'])]);args.local_rank=device
 model=MoleculeVAE(args,100,256,6).to(device);opt=torch.optim.Adam(model.parameters(),lr=CONFIG['peak_lr']);sched=WarmupLinearSchedule(opt,CONFIG['warmup_steps'],CONFIG['total_steps']);return model,opt,sched,args
class Order(Sampler):
 def __init__(self,order,start=0):self.order=order;self.start=start
 def __iter__(self):return (int(x) for x in self.order[self.start:])
 def __len__(self):return len(self.order)-self.start

def train_step(model,opt,sched,args,batch,global_step):
 opt.zero_grad(set_to_none=True);out=model('train',batch);loss=out['loss'].mean();assert torch.isfinite(loss).item();loss.backward()
 if global_step%100==0:assert all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
 opt.step();sched.step();kl=float(out['kl'].mean().detach())
 assert args.beta == 0.1
 return {k:float(v.mean().detach()) for k,v in out.items()}

def state(model,opt,sched,args,epoch,position,step,loss_sum,hashes):
 return {'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'beta':args.beta,'epoch_index':epoch,'position':position,'global_step':step,'epoch_loss_sum':loss_sum,'config':CONFIG,'cache_hashes':hashes,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],'numpy_rng':np.random.get_state(),'python_rng':random.getstate()}
def save_checkpoint(path,value):
 path.parent.mkdir(exist_ok=True,parents=True);tmp=Path(str(path)+'.tmp');torch.save(value,tmp);tmp.replace(path)
 write(RUN_DIR/'LATEST.json',{'path':str(path.relative_to(RUN_DIR)),'global_step':value['global_step'],'epoch_index':value['epoch_index'],'position':value['position']})
def check_saved(value,hashes):
 assert value['cache_hashes'] == hashes and value['beta'] == 0.1
 assert value['config'] == CONFIG

def restore(value,model,opt,sched,args,hashes):
 check_saved(value,hashes)
 model.load_state_dict(value['model'],strict=True);opt.load_state_dict(copy.deepcopy(value['optimizer']));sched.load_state_dict(copy.deepcopy(value['scheduler']));args.beta=value['beta']
 torch.set_rng_state(value['torch_rng'].cpu())
 if value['cuda_rng']:torch.cuda.set_rng_state_all([x.cpu() for x in value['cuda_rng']])
 np.random.set_state(value['numpy_rng']);random.setstate(value['python_rng'])
def latest_checkpoint():
 candidates=[(int(p.stem.split('_')[1])*STEPS_EPOCH,1,p) for p in (RUN_DIR/'checkpoints').glob('epoch_*.pt')]
 candidates += [(int(p.stem.split('_')[1]),0,p) for p in (RUN_DIR/'recovery').glob('step_*.pt')]
 return max(candidates)[2] if candidates else None

def verify_cache(path,expected):
 m=json.loads((path/'MANIFEST.json').read_text());assert m['complete'] and m['rows']==expected and m['filtered_rows']==0
 for file,h in m['files_sha256'].items():assert sha(path/file)==h
 for file,h in m['provenance']['source_hashes'].items():assert sha(P/file)==h
 return sha(path/'MANIFEST.json')

def telemetry(stop):
 with (RUN_DIR/'nvidia_samples.jsonl').open('a',buffering=1) as f:
  while not stop.is_set():
   try:
    values=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],text=True,timeout=5).strip()
    f.write(json.dumps({'time':time.time(),'sample':values})+'\n')
   except Exception as e:f.write(json.dumps({'time':time.time(),'error':str(e)})+'\n')
   stop.wait(5)
