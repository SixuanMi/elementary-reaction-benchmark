import json,os,sys,time,traceback,math,statistics
from pathlib import Path
R=Path(sys.argv[1]);sys.path.insert(0,str(R/'repo'));os.chdir(R)
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[name]='4'
from formal_common import sha256,write_json
import numpy as np
import torch
from utils.data_utils import G2SDataset,load_vocab
from utils.train_utils import set_seed
from models.graph2seq_series_rel import Graph2SeqSeriesRel
from torch.utils.data import DataLoader,Subset
cfg=json.loads((R/'config.json').read_text());inventory=json.loads((R/'inventory.json').read_text());screen=[];records=[];started=time.time()
def score(candidate,loader,stage):
 tick=time.time();assert sha256(candidate['checkpoint'])==candidate['checkpoint_sha256']
 state=torch.load(candidate['checkpoint'],map_location='cpu');assert state['vocab_sha256']==cfg['vocab_sha256'];assert state['args'].seed==cfg['seed'] and not state['args'].load_from;assert all(torch.isfinite(v).all().item() for v in state['state_dict'].values());model.load_state_dict(state['state_dict']);model.eval()
 nll=0.;correct=0.;tokens=0;rows=0;batchmean=0.;batches=0;compute_started=time.time()
 for batch in loader:
  n=int((batch.tgt_token_ids!=vocab['_PAD']).sum());rows+=int(batch.size);batch.to('cuda');loss,acc=model(batch);v=float(loss);assert math.isfinite(v)
  nll+=v*n;correct+=float(acc)*n;tokens+=n;batchmean+=v;batches+=1
  if batches%50==0:write_json(R/'progress.json',dict(stage=stage,step=candidate['step'],batches=batches,total_batches=len(loader),rows=rows,screen_completed=len(screen),full_completed=len(records),time=time.time()))
 elapsed=time.time()-tick
 return dict(**candidate,val_loss=nll/tokens,token_accuracy=correct/tokens,rows=rows,nonpad_tokens=tokens,batches=batches,batch_mean_loss=batchmean/batches,seconds=elapsed,forward_and_collation_seconds=time.time()-compute_started,reactions_per_second=rows/elapsed)
try:
 assert torch.cuda.is_available() and len(inventory)==160 and not (R/'full_val_loss_history.json').exists()
 torch.set_num_threads(4);set_seed(42);binary=Path(cfg['binaries'])/'val/val.npz';assert sha256(binary)==cfg['val_binary_sha256'];assert sha256(cfg['vocab'])==cfg['vocab_sha256']
 state=torch.load(inventory[0]['checkpoint'],map_location='cpu');args=state['args'];vocab=load_vocab(cfg['vocab']);model=Graph2SeqSeriesRel(args,vocab).cuda();model.eval()
 dataset=G2SDataset(args,file=str(binary));dataset.sort();dataset.batch(batch_type='tokens',batch_size=16384)
 loader=DataLoader(dataset,batch_size=1,shuffle=False,collate_fn=lambda x:x[0],pin_memory=True)
 write_json(R/'device.json',dict(name=torch.cuda.get_device_name(),memory_bytes=torch.cuda.get_device_properties(0).total_memory))
 chosen=inventory
 with torch.inference_mode():
  for candidate in chosen:
   rec=score(candidate,loader,'full_validation');assert rec['rows']==351080
   if records:assert rec['nonpad_tokens']==records[0]['nonpad_tokens']
   records.append(rec);write_json(R/'full_val_loss_history.json',records);print(json.dumps(dict(stage='full_validation',**rec)),flush=True)
   speed={};speed.update(full_completed=len(records),full_median_seconds=statistics.median(x['seconds'] for x in records),estimated_full_remaining_seconds=(160-len(records))*statistics.median(x['seconds'] for x in records));write_json(R/'speed_summary.json',speed)
 ranked=sorted(records,key=lambda x:(x['val_loss'],x['step']));best=ranked[0];assert sha256(best['checkpoint'])==best['checkpoint_sha256'];write_json(R/'full_val_loss_ranked.json',ranked)
 tmp=R/'best.ckpt.tmp';tmp.symlink_to(best['checkpoint']);os.replace(tmp,R/'best.ckpt')
 write_json(R/'best.json',dict(**best,criterion='Full-validation non-PAD token-weighted cross entropy including EOS; ties prefer earlier step',scope='Best of all 160 retained checkpoints, each evaluated on full validation',best_link=str(R/'best.ckpt'),test_policy='No test data used; earlier test scores not automatically attributable to this model'))
 write_json(R/'COMPLETE.json',dict(status='PASS',screened=0,full_evaluated=len(records),best=best,elapsed_seconds=time.time()-started));(R/'exit_code').write_text('0\n');print('ALL160_FULL_VALIDATION_COMPLETE',flush=True)
except BaseException:
 write_json(R/'FAILURE.json',dict(traceback=traceback.format_exc()));(R/'exit_code').write_text('1\n');raise
