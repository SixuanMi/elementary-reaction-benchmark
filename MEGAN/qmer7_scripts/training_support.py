"""Checkpoint/history I/O only; no network, loss, optimizer or sampler changes."""
import hashlib
import json
import os
from pathlib import Path
import random
import time
import uuid
import numpy as np
import torch

STORE = None

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()

def atomic_json(path,value,exclusive=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    with open(tmp,'x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    if exclusive:os.link(tmp,path);tmp.unlink()
    else:os.replace(tmp,path)

def atomic_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    with open(tmp,'xb') as f:
        torch.save(value,f);f.flush();os.fsync(f.fileno())
    sha=digest(tmp)
    os.link(tmp,path)  # Fails rather than overwriting an existing archive.
    tmp.unlink()
    return sha

def alias(target,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.link')
    os.link(target,tmp);os.replace(tmp,path)

def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)

def restore_rng(value):
    if value is None:return
    random.setstate(value['python']);np.random.set_state(value['numpy']);torch.set_rng_state(value['torch'])
    if value['cuda'] is not None:torch.cuda.set_rng_state_all(value['cuda'])

class CheckpointStore:
    def __init__(self,root,seed,attempt):
        self.root=Path(root);self.seed=seed;self.attempt=attempt;self.archives={}

    def relative(self,p):return str(Path(p).relative_to(self.root))

    def save(self,filename,model,optimizer=None,**kw):
        path=Path(filename);epoch=int(kw['epoch']);number=epoch+1
        if path.name.startswith('model_') and path.name not in ['model_best.pt']:
            archive=self.archives[epoch]['path']
            if not path.exists():os.link(archive,path)
            return
        is_best=path.name=='model_best.pt'
        folder='best_history' if is_best else 'checkpoints'
        archive=self.root/folder/self.attempt/('epoch_%04d.pt'%number)
        actual_lr=optimizer.param_groups[0]['lr'] if optimizer is not None else kw.get('lr')
        payload=dict(model=model.state_dict(),optimizer=optimizer.state_dict() if optimizer else None,
                     **kw)
        payload.update(lr=actual_lr,seed=self.seed,attempt=self.attempt,
                       phase='post_validation_best' if is_best else 'post_train_pre_validation',
                       rng=rng_state(),checkpoint_schema='qmer-retained-v1')
        sha=atomic_torch(archive,payload)
        meta=dict(epoch=number,epoch_zero_based=epoch,seed=self.seed,attempt=self.attempt,
                  path=self.relative(archive),sha256=sha,created_unix=time.time(),
                  phase=payload['phase'],lr=actual_lr)
        if is_best:
            score=float(kw['valid_acc']);meta['valid_path_acc']=score
            atomic_json(archive.with_suffix('.json'),meta,exclusive=True)
            best_path=self.root/'best_checkpoint.json'
            previous=json.loads(best_path.read_text()) if best_path.exists() else None
            # Preserve the best observed checkpoint even across a replayed interrupted epoch.
            if previous is None or score>previous['valid_path_acc']:
                alias(archive,path);atomic_json(best_path,meta)
        else:
            atomic_json(archive.with_suffix('.json'),meta,exclusive=True)
            self.archives[epoch]=dict(path=archive,sha256=sha)
            alias(archive,path)

    def commit(self,model,optimizer,epoch,metrics,best_acc,no_progress,no_progress_lr,
               base_lr,warmup_epochs,should_stop):
        archive=self.archives[epoch]
        clean={k:float(v) for k,v in metrics.items()}
        state=dict(schema='qmer-epoch-state-v1',epoch=epoch,seed=self.seed,attempt=self.attempt,
                   weights_path=self.relative(archive['path']),weights_sha256=archive['sha256'],
                   lr=float(optimizer.param_groups[0]['lr']),base_lr=float(base_lr),best_acc=float(best_acc),
                   no_progress=int(no_progress),no_progress_lr=int(no_progress_lr),
                   warmup_epochs=int(warmup_epochs),should_stop=bool(should_stop),rng=rng_state(),metrics=clean)
        p=self.root/'epoch_states'/self.attempt/('epoch_%04d.pt'%(epoch+1))
        sha=atomic_torch(p,state)
        record={k:v for k,v in state.items() if k!='rng'}
        record.update(epoch=epoch+1,epoch_zero_based=epoch,state_path=self.relative(p),state_sha256=sha,
                      completed_unix=time.time())
        atomic_json(p.with_suffix('.json'),record,exclusive=True)
        alias(p,self.root/'last_epoch_state.pt')
        atomic_json(self.root/'last_committed.json',record)
        with open(self.root/'metrics.jsonl','a') as f:
            f.write(json.dumps(record,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())

    def load(self,unused_filename):
        records=[json.loads(p.read_text()) for p in (self.root/'epoch_states').glob('*/*.json')]
        if not records:raise RuntimeError('No fully committed epoch; refusing unsafe legacy resume')
        record=max(records,key=lambda x:(x['epoch'],x['completed_unix']))
        sp=self.root/record['state_path'];wp=self.root/record['weights_path']
        assert digest(sp)==record['state_sha256'] and digest(wp)==record['weights_sha256']
        state=torch.load(sp,map_location='cpu',weights_only=False)
        weights=torch.load(wp,map_location='cpu',weights_only=False)
        assert state['seed']==weights['seed']==self.seed
        if state['should_stop']:raise RuntimeError('Run already met early-stop rule; refusing automatic continuation')
        weights.update({k:state[k] for k in ['epoch','lr','base_lr','best_acc','no_progress','no_progress_lr','rng','warmup_epochs']})
        weights['resume_schema']='qmer-epoch-state-v1'
        return weights

def epoch_commit(save_path,model,optimizer,**kw):
    assert STORE is not None and Path(save_path)==STORE.root
    STORE.commit(model,optimizer,**kw)
