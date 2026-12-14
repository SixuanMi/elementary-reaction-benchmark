import ast,datetime,hashlib,json,os,random,sys,time,tempfile,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.distributed as dist
script_dir=Path(__file__).resolve().parent
run=Path(os.environ['FLOWER_EVAL_RUN'])
meta=json.loads((run/'PREPARATION.json').read_text());source=Path(meta['variant'])
sys.path.insert(0,str(source))
from settings import Args
from train import init_loader
from model.attn_encoder import AttnEncoderXL
from model.flow_matching import ConditionalFlowMatcher
from eval_multiGPU import get_predictions
from utils.data_utils import ReactionDataset
def atomic(path,obj):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2));t.replace(path)
def score(folder):
 env=dict(os.environ,SCORE_CHUNK=str(folder))
 with (folder/'scoring.log').open('x') as f:subprocess.run([sys.executable,str(script_dir/'score_chunk.py')],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
def main():
 assert torch.cuda.device_count()==1
 for p,h in meta['source_hashes'].items():assert hashlib.sha256((source/p).read_bytes()).hexdigest()==h,p
 ckpt=Path(meta['checkpoint']);assert hashlib.sha256(ckpt.read_bytes()).hexdigest()==meta['checkpoint_sha256']
 Args.sample_size=128;Args.test_batch_size=1024;Args.local_rank=-1;Args.device=torch.device('cuda');Args.num_workers=0;Args.quantum_enabled=False
 torch.cuda.set_device(0);dist.init_process_group('nccl',init_method='file://'+tempfile.mkdtemp()+'/rdzv',rank=0,world_size=1,timeout=datetime.timedelta(hours=2))
 torch.backends.cudnn.benchmark=False
 state=torch.load(ckpt,map_location='cpu',weights_only=False);assert state['total_step']==meta['checkpoint_step'] and not state['quantum_enabled']
 model=AttnEncoderXL(Args).to('cuda').eval();model.load_state_dict({k.removeprefix('module.'):v for k,v in state['state_dict'].items()},strict=True);del state
 flow=ConditionalFlowMatcher(Args).to('cuda')
 began=time.time();counts={s:0 for s in meta['splits']};total=sum(s['selected_unique_R'] for s in meta['splits'].values())
 atomic(script_dir/'INFERENCE_STARTED.json',dict(unix=began,gpu=torch.cuda.get_device_name(0),checkpoint=str(ckpt),samples_per_R=128,labels_read_by_generator=False))
 futures=[];pool=ThreadPoolExecutor(max_workers=1)
 try:
  # Round-robin splits. The first 16 queries of each split are retained production outputs.
  for ci in range(max(s['chunk_count'] for s in meta['splits'].values())):
   for split,sm in meta['splits'].items():
    if ci>=sm['chunk_count']:continue
    for fut in futures:
     if fut.done():fut.result()
    folder=run/split/'chunks'/f'{ci:04d}';path=folder/'reactants_only_native_interface.txt'
    fullmeta=json.loads((run/split/'PREPARATION.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==fullmeta['chunk_input_sha256'][folder.name]
    if (folder/'INFERENCE_COMPLETED.json').exists():
     done=json.loads((folder/'INFERENCE_COMPLETED.json').read_text());raw=(folder/'native_predictions.txt').read_text().splitlines()
     assert len(raw)==done['R'] and done['samples_per_R']==128
     assert all(sum(ast.literal_eval(l.split('|')[0]))==128 for l in raw)
     assert (folder/'metrics_summary.json').exists()
     counts[split]+=done['R'];print('REUSED_COMPLETED_CHUNK',split,ci,done['R'],flush=True);continue
    assert not (folder/'native_predictions.txt').exists() and not (folder/'native_predictions.partial').exists()
    lines=path.read_text().splitlines();assert all(l.split('|')[0].split('>>')[0]==l.split('|')[0].split('>>')[1] for l in lines)
    seed=2026+ci;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
    ds=ReactionDataset(Args,lines,parallel=False);assert ds.data_size==len(lines)
    loader=init_loader(Args,ds,1024,shuffle=False,use_sort=False)
    class OrderedLoader:
     def __iter__(self):
      position=0
      for b in loader:
       ids=b.src_data_indices.tolist();assert ids==list(range(position,position+len(ids)));position+=len(ids);yield b
      assert position==len(lines)
    started=time.time()
    with (folder/'native_predictions.partial').open('x') as output:
     class Writer:
      count=0
      def write(self,line):
       assert sum(ast.literal_eval(line.split('|')[0]))==128
       output.write(line);self.count+=1
       if self.count%25==0:
        atomic(run/'progress.json',dict(unix=time.time(),phase='inference',completed_by_split=counts,current_split=split,chunk=ci,current_chunk_R=self.count,total_R=total,elapsed_seconds=time.time()-began))
      def flush(self):output.flush()
     writer=Writer();get_predictions(Args,model,flow,OrderedLoader(),write_o=writer);assert writer.count==len(lines)
    (folder/'native_predictions.partial').replace(folder/'native_predictions.txt');counts[split]+=len(lines)
    atomic(folder/'INFERENCE_COMPLETED.json',dict(unix=time.time(),R=len(lines),seed=seed,samples_per_R=128,test_token_budget=1024,attempt=str(script_dir),seconds=time.time()-started))
    atomic(run/'progress.json',dict(unix=time.time(),phase='inference',completed_by_split=counts,total_R=total,elapsed_seconds=time.time()-began))
    futures.append(pool.submit(score,folder));print('CHUNK_COMPLETED',split,ci,counts,flush=True)
  for f in futures:f.result()
  for split,sm in meta['splits'].items():
   assert counts[split]==sm['selected_unique_R'];subprocess.run([sys.executable,str(script_dir/'finalize.py'),split],check=True)
  atomic(run/'EVALUATION_COMPLETED.json',dict(unix=time.time(),completed_by_split=counts,raw_samples=total*128,elapsed_seconds=time.time()-began))
 finally:pool.shutdown(wait=True);dist.destroy_process_group()
if __name__=='__main__':main()
