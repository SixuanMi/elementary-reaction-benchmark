"""Native MT training with observation and durable checkpoint retention, Python3.5."""
import hashlib,json,math,os,random,runpy,subprocess,sys,time,traceback
from pathlib import Path
from checkpoint_retention import atomic_json,retain_checkpoint
RUN=Path(sys.argv[1]);config=json.loads((RUN/'config.json').read_text());REPO=Path(config['repo']);sys.path.insert(0,str(REPO))
assert subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD']).decode().strip()==config['upstream_commit']
assert not subprocess.check_output(['git','-C',str(REPO),'status','--short']).strip()
for name,sha in config['external_code_sha256'].items():assert hashlib.sha256((RUN/'code'/name).read_bytes()).hexdigest()==sha
assert hashlib.sha256(Path(config['data_manifest_path']).read_bytes()).hexdigest()==config['data_manifest_sha256']
assert hashlib.sha256(Path(config['vocab_path']).read_bytes()).hexdigest()==config['vocab_sha256']
for split,shards in json.loads((RUN/'data_manifest.json').read_text())['shards'].items():
    for row in shards:assert (Path(config['data_manifest_path']).parent/row['file']).stat().st_size==row['bytes']
runtime=json.loads((RUN/'runtime_manifest.json').read_text())
for name,sha in runtime['runtime']['sha256'].items():assert hashlib.sha256((Path(runtime['prefix'])/'lib/cuda_compat'/name).read_bytes()).hexdigest()==sha
assert os.environ.get('CUDA_LAUNCH_BLOCKING')=='0' and os.environ.get('NVIDIA_TF32_OVERRIDE')=='0'
import numpy as np
import torch
from onmt.trainer import Trainer
from onmt.models.model_saver import ModelSaver
np.random.seed(config['seed']);torch.set_num_threads(4)
events=(RUN/'events.jsonl').open('w',buffering=1)
state={'status':'running','phase':'initializing','step':0,'target_steps':config['train_steps'],'seed':config['seed'],'rows':0,'target_tokens':0,'source_tokens':0,'loss':0.,'correct':0,'started_at':time.time(),'validation_seconds':0.,'checkpoint_seconds':0.}
history=[];last_validation=None;window=None;last_trainer=None
def emit(event,**kw):
    kw.update(event=event,timestamp=time.time());events.write(json.dumps(kw)+'\n')
def progress():
    state['updated_at']=time.time();state['equivalent_data_passes']=state['rows']/config['train_rows']
    if state.get('training_started_at') and state['step']>0:
        elapsed=time.time()-state['training_started_at'];core=max(0,elapsed-state['validation_seconds']-state['checkpoint_seconds'])
        state['measured_training_seconds_per_update']=core/state['step']
        remaining=config['train_steps']-state['step'];validations=remaining//config['valid_steps']
        state['estimated_remaining_seconds']=remaining*core/state['step']+(state['validation_seconds']+state['checkpoint_seconds'])/max(1,len(history))*validations
    atomic_json(RUN/'training_progress.json',state)
def validate_checkpoint(path,step):
    c=torch.load(str(path),map_location='cpu');opt=c['opt'];o=c['optim'];states=o.optimizer.state_dict()['state']
    assert opt.seed==config['seed'] and o._step==step and len(states)==175
    expected={'layers':4,'enc_layers':4,'dec_layers':4,'rnn_size':512,'word_vec_size':512,'heads':8,'transformer_ff':2048,'batch_size':4096,'accum_count':4,'warmup_steps':8000}
    assert all(getattr(opt,k)==v for k,v in expected.items())
    assert all(float(x['step'])==step for x in states.values())
    for sec in ['model','generator']:
        for k,v in c[sec].items():assert np.isfinite(v.numpy()).all(),k
    for x in states.values():
        for v in x.values():
            if torch.is_tensor(v):assert np.isfinite(v.numpy()).all()
    return {'step':step,'seed':opt.seed,'adam_state_groups':len(states),'all_finite':True,'native_checkpoint_format':True}
original_grad=Trainer._gradient_accumulation
def grad(self,batches,normalization,total,reported):
    global window,last_trainer
    last_trainer=self
    assert len(batches)==4
    if window is None:
        assert self.optim._step==0,'This launch must start from random initialization'
        opts=vars(self.model_saver.model_opt);assert opts['seed']==config['seed']
        atomic_json(RUN/'effective_train_options.json',opts)
        h=hashlib.sha256()
        for k,v in sorted(self.model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
        initial=h.hexdigest();assert initial!=config['seed42_initial_weights_sha256']
        atomic_json(RUN/'initialization.json',{'seed':config['seed'],'weights_sha256':initial,'different_from_seed42':True,'from_scratch':True,'parameter_count':sum(p.numel() for p in self.model.parameters()),'cudnn_enabled':torch.backends.cudnn.enabled,'cudnn_deterministic':torch.backends.cudnn.deterministic,'cuda_launch_blocking':os.environ.get('CUDA_LAUNCH_BLOCKING'),'tf32_override':os.environ.get('NVIDIA_TF32_OVERRIDE'),'optimizer_groups':[{k:v for k,v in g.items() if k!='params'} for g in self.optim.optimizer.param_groups]})
        torch.cuda.synchronize();state['training_started_at']=time.time();window=dict(state);window['time']=time.time()
    state['phase']='training'
    before=(total.loss,total.n_words,total.n_correct,reported.n_src_words,self.optim._step)
    result=original_grad(self,batches,normalization,total,reported)
    delta={'loss':total.loss-before[0],'target_tokens':total.n_words-before[1],'correct':total.n_correct-before[2],'source_tokens':reported.n_src_words-before[3],'rows':sum(b.batch_size for b in batches)}
    assert self.optim._step==before[4]+1 and delta['target_tokens']==normalization
    assert math.isfinite(delta['loss'])
    for k,v in delta.items():state[k]+=v
    state['step']=self.optim._step;state['learning_rate']=self.optim.learning_rate
    if state['step']%100==0:
        torch.cuda.synchronize();now=time.time();n=state['target_tokens']-window['target_tokens'];loss=state['loss']-window['loss']
        emit('training_window',start_time=window['time'],end_time=now,step_start=window['step'],step_end=state['step'],target_tokens=n,rows=state['rows']-window['rows'],seconds=now-window['time'],cross_entropy=loss/n,perplexity=math.exp(min(loss/n,100)),token_accuracy_percent=100*(state['correct']-window['correct'])/n,learning_rate=self.optim.learning_rate)
        window=dict(state);window['time']=now;progress()
    return result
Trainer._gradient_accumulation=grad
original_validate=Trainer.validate
def validate(self,it):
    global last_validation
    state['phase']='validation';progress();start=time.time();emit('validation_start',step=self.optim._step)
    result=original_validate(self,it);torch.cuda.synchronize()
    assert result.n_words==config['val_target_tokens'] and math.isfinite(result.xent())
    last_validation={'step':self.optim._step,'cross_entropy':result.xent(),'perplexity':result.ppl(),'token_accuracy_percent':result.accuracy(),'correct_tokens':result.n_correct,'target_tokens':result.n_words,'seconds':time.time()-start,'timestamp':time.time()}
    history.append(last_validation);atomic_json(RUN/'validation_history.json',history)
    state['validation_seconds']+=last_validation['seconds'];state['latest_validation']=last_validation;progress();emit('validation_end',**last_validation)
    return result
Trainer.validate=validate
original_save=ModelSaver._save
def save(self,step):
    global window
    assert last_validation is not None and last_validation['step']==step
    state['phase']='checkpoint';progress();start=time.time();base=self.base_path
    final=Path(base+'_step_'+str(step)+'.pt');assert not final.exists()
    self.base_path=base+'.pending'
    try:checkpoint,pending=original_save(self,step)
    finally:self.base_path=base
    record,improved=retain_checkpoint(pending,final,last_validation,config['val_target_tokens'],validate_checkpoint,RUN)
    rng={'step':step,'python':random.getstate(),'numpy':np.random.get_state(),'torch_cpu':torch.get_rng_state(),'torch_cuda':torch.cuda.get_rng_state_all(),'rows':state['rows'],'note':'Native loader cursor is not serialized; RNG snapshot alone does not imply bitwise-continuous resume.'}
    rngpath=str(final)+'.rng.pt';torch.save(rng,rngpath+'.tmp');os.replace(rngpath+'.tmp',rngpath)
    state['checkpoint_seconds']+=time.time()-start;state['latest_checkpoint']=record;state['best']=json.loads((RUN/'best.json').read_text())
    state['phase']='training';progress();emit('checkpoint_published',step=step,improved_best=improved,seconds=time.time()-start,sha256=record['sha256'])
    if window is not None:window=dict(state);window['time']=time.time()
    return checkpoint,str(final)
ModelSaver._save=save
sys.argv=[str(REPO/'train.py')]+config['train_argv']
try:
    progress();assert torch.cuda.is_available();runpy.run_path(str(REPO/'train.py'),run_name='__main__')
    assert state['step']==config['train_steps']
    assert len(history)==config['train_steps']//config['valid_steps']
    best=json.loads((RUN/'best.json').read_text());assert best['cross_entropy']==min(x['cross_entropy'] for x in history)
    state['status']='completed';state['phase']='completed';progress();emit('completed',step=state['step'])
except BaseException as e:
    state.update(status='failed',phase='failed',error=repr(e),traceback=traceback.format_exc());progress();emit('failed',error=repr(e));raise
finally:events.close()
