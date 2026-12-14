"""Native full-data training with atomic weight saves and full-validation decoding.
Fresh independent initialization; retain native training semantics and full-state saves.
"""
import functools,json,logging,os,re,subprocess,sys,threading,time,traceback
from pathlib import Path
R=Path(sys.argv[1]);os.chdir(R);sys.path.insert(0,str(R/'repo'))
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='4'
from formal_common import write_json,sha256
import torch,train
from models.graph2seq_series_rel import Graph2SeqSeriesRel
from utils.train_utils import set_seed,setup_logger
CFG=json.loads((R/'config.json').read_text());PY=sys.executable
args=train.get_train_parser().parse_args(CFG['train_args'])
state=dict(phase='initializing',phase_started_at=time.time(),optimizer_updates=0,native_step=0,microbatches=0,samples=0)
events=(R/'training_events.jsonl').open('w',buffering=1);model_ref=None;first_weight=None;last_saved_step=0
def phase(name):
    if state['phase']!=name:
        state.update(phase=name,phase_started_at=time.time());events.write(json.dumps(dict(time=time.time(),event='phase',**state))+'\n')
    write_json(R/'phase.json',dict(time=time.time(),**state))
def predict(checkpoint,split,out):
    binary=Path(CFG['binaries'])/(split+'_queries')
    argv=[PY,str(R/'repo/predict.py'),'--do_predict','--model','g2s_series_rel','--task','reaction_prediction','--data_name','QMER7_formal_'+split,'--load_from',str(checkpoint),'--test_bin',str(binary/'queries.npz'),'--query_manifest',str(binary/'encoded_queries.jsonl'),'--result_file',str(out),'--batch_type','tokens','--predict_batch_size','4096','--beam_size','30','--n_best','30','--predict_max_len','128','--seed','42']
    out.parent.mkdir(parents=True,exist_ok=True);torch.cuda.empty_cache()
    start=time.time()
    with Path(str(out)+'.log').open('w') as f:
        proc=subprocess.run(argv,cwd=R,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1'))
    if proc.returncode:raise RuntimeError(f'{split} prediction exited {proc.returncode}: {out}.log')
    meta=json.loads(Path(str(out)+'.meta.json').read_text())
    assert meta['rows']==CFG['query_counts'][split] and meta['checkpoint_sha256']==sha256(checkpoint)
    events.write(json.dumps(dict(event='full_prediction_complete',split=split,path=str(out),seconds=time.time()-start,checkpoint=str(checkpoint),native_step=state['native_step'],time=time.time()))+'\n')
BaseDataset=train.G2SDataset
class Dataset(BaseDataset):
    def __init__(self,args,file):
        self._role='training' if str(file)==args.train_bin else 'validation';phase(self._role+'_loading');super().__init__(args,file)
    def batch(self,*a,**kw):phase(self._role+'_batch_setup');return super().batch(*a,**kw)
BaseLoader=train.DataLoader
class RecordingSampler:
    def __init__(self,dataset):self.base=torch.utils.data.RandomSampler(dataset);self.order=[]
    def __len__(self):return len(self.base)
    def __iter__(self):self.order=list(iter(self.base));return iter(self.order)
class Loader(BaseLoader):
    def __init__(self,*a,**kw):
        if kw['dataset']._role=='training' and 'sampler' not in kw:
            kw['shuffle']=False;kw['sampler']=RecordingSampler(kw['dataset'])
        super().__init__(*a,**kw)
    def __iter__(self):phase(self.dataset._role);return super().__iter__()
train.G2SDataset=Dataset;train.DataLoader=Loader
orig_forward=Graph2SeqSeriesRel.forward
@functools.wraps(orig_forward)
def forward(self,batch,*a,**kw):
    global model_ref,first_weight
    if self.training:
        if model_ref is None:model_ref=self;first_weight=self.output_layer.weight.detach().cpu().clone()
        state['microbatches']+=1;state['samples']+=int(batch.size)
    return orig_forward(self,batch,*a,**kw)
Graph2SeqSeriesRel.forward=forward
orig_mode=Graph2SeqSeriesRel.train
@functools.wraps(orig_mode)
def mode(self,enabled=True):
    if not enabled:phase('validation')
    elif state['microbatches']:phase('training')
    return orig_mode(self,enabled)
Graph2SeqSeriesRel.train=mode
orig_step=torch.optim.AdamW.step
@functools.wraps(orig_step)
def step(self,*a,**kw):
    result=orig_step(self,*a,**kw);state['optimizer_updates']+=1
    events.write(json.dumps(dict(time=time.time(),event='optimizer_step',**state))+'\n')
    if state['optimizer_updates']%25==0:phase(state['phase'])
    return result
torch.optim.AdamW.step=step
orig_save=torch.save
@functools.wraps(orig_save)
def save(obj,path,*a,**kw):
    global last_saved_step
    old=state['phase'];phase('checkpoint_save');path=Path(path)
    if 'training_state' in obj:
        payload=dict(obj);payload['training_state']=dict(obj['training_state'])
        payload['training_state']['stage_actual_optimizer_updates']=state['optimizer_updates']
        payload['training_state']['cumulative_actual_optimizer_updates']=state['optimizer_updates']
        full=R/'training_states'/('step_%06d.pt'%payload['training_state']['global_step'])
        full_tmp=Path(str(full)+'.partial');orig_save(payload,full_tmp);os.replace(full_tmp,full)
        write_json(Path(str(full)+'.json'),dict(sha256=sha256(full),global_step=payload['training_state']['global_step'],keys=sorted(payload['training_state'])))
        obj={k:v for k,v in obj.items() if k!='training_state'}
    tmp=Path(str(path)+'.partial');result=orig_save(obj,tmp,*a,**kw);os.replace(tmp,path)
    match=re.fullmatch(r'model\.(\d+)_\d+\.pt',path.name)
    if match:
        step_number=int(match[1]);last_saved_step=step_number;state['native_step']=step_number
        write_json(Path(str(path)+'.json'),dict(native_step=step_number,actual_optimizer_updates=state['optimizer_updates'],sha256=sha256(path),checkpoint_scope='weights, args and vocab hash only; not full optimizer/RNG resume'))
        if (R/'SCORING_FAILURE.json').exists():raise RuntimeError('Official scoring worker reported a failure')
        if step_number in CFG['full_validation_steps']:
            phase('full_validation_inference');predict(path,'val',R/'validation'/f'step_{step_number:06d}'/'predictions.txt')
    phase(old);return result
torch.save=save
class LogObserver(logging.Handler):
    def emit(self,record):
        text=record.getMessage();match=re.match(r'Step (\d+), loss: ([^,]+)',text)
        if match:
            state['native_step']=int(match[1]);phase(state['phase'])
            if any(x in text.lower() for x in ['nan',' inf']):raise FloatingPointError('Nonfinite training log: '+text)
def monitor_loop():
    with (R/'gpu_samples.jsonl').open('w',buffering=1) as f:
        for line in monitor.stdout:
            try:
                v=[float(x.strip()) for x in line.split(',')];row=dict(time=time.time(),**state,gpu_util_percent=v[0],memory_used_MiB=v[1],power_W=v[2])
                if Path('/sys/fs/cgroup/memory.current').exists():row['cgroup_memory_bytes']=int(Path('/sys/fs/cgroup/memory.current').read_text())
                f.write(json.dumps(row)+'\n')
            except Exception:pass
exitcode=1;start=time.time();monitor=None;thread=None
try:
    assert torch.cuda.is_available() and not args.load_from and not args.enable_amp
    assert args.train_batch_size==16384 and args.accumulation_count==4 and args.max_steps==199999 and args.lr==2 and args.warmup_steps==2000
    phase('input_hash_verification')
    for path,h in CFG['input_hashes'].items():assert sha256(path)==h,path
    monitor=subprocess.Popen(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits','-l','1'],stdout=subprocess.PIPE,stderr=(R/'monitor_errors.log').open('w'),text=True)
    thread=threading.Thread(target=monitor_loop,daemon=True);thread.start()
    write_json(R/'device.json',dict(name=torch.cuda.get_device_name(),memory_bytes=torch.cuda.get_device_properties(0).total_memory,torch_version=torch.__version__,started=time.time()))
    torch.set_num_threads(4);set_seed(args.seed);setup_logger(args);logging.getLogger().addHandler(LogObserver());torch.cuda.reset_peak_memory_stats()
    try:train.main(args)
    except SystemExit as exc:
        if exc.code not in [None,0]:raise
    phase('training_postcheck');torch.cuda.synchronize()
    finite=all(torch.isfinite(v).all().item() for v in model_ref.parameters())
    changed=not torch.equal(first_weight,model_ref.output_layer.weight.detach().cpu())
    assert last_saved_step==200000 and state['native_step']==200000 and 200000<=state['optimizer_updates']<200300 and finite and changed
    write_json(R/'TRAINING_DONE.json',dict(status='PASS',native_updates=state['native_step'],additional_counted_updates=state['native_step'],cumulative_actual_optimizer_updates=state['optimizer_updates'],actual_optimizer_updates=state['optimizer_updates'],microbatches=state['microbatches'],samples=state['samples'],parameters_finite=finite,weights_changed=changed,last_saved_step=last_saved_step,elapsed_including_full_validation_seconds=time.time()-start,cuda_max_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_max_reserved_bytes=torch.cuda.max_memory_reserved()))
    write_json(R/'GPU_COMPLETE.json',dict(status='PASS',scope='Fresh 200000 counted steps completed; full validation selection and test deferred',elapsed_seconds=time.time()-start));phase('complete');exitcode=0
except BaseException:
    write_json(R/'GPU_FAILURE.json',dict(traceback=traceback.format_exc(),state=state));phase('failed');raise
finally:
    if monitor is not None:
        monitor.terminate()
        try:monitor.wait(timeout=10)
        except subprocess.TimeoutExpired:monitor.kill()
    if thread is not None:thread.join(timeout=10)
    events.close();(R/'exit_code').write_text(str(exitcode)+'\n')
sys.exit(exitcode)
