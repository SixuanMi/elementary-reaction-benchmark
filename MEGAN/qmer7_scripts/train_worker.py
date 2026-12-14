import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
import uuid

R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--output',required=True)
p.add_argument('--config',required=True);p.add_argument('--resume',action='store_true');p.add_argument('--cpu-test',action='store_true')
p.add_argument('--barrier',action='store_true');args=p.parse_args()
S=Path(args.output);S.mkdir(parents=True,exist_ok=True)
lock=open(S/'.worker.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if not args.resume and ((S/'model.pt').exists() or (S/'checkpoints').exists() or (S/'started.json').exists()):
    raise RuntimeError('Existing run: refusing a new initialization or checkpoint overwrite')
attempt=time.strftime('attempt_%Y%m%dT%H%M%S',time.gmtime())+'_'+uuid.uuid4().hex[:8]
os.environ['RANDOM_SEED']=str(args.seed);os.environ['LOGS_DIR']=str(S/'logs')
os.environ['QMER_RESUME']='1' if args.resume else '0'
sys.path[:0]=[str(R),str(R/'code')]
import torch
import gin
import training_support as support
from src.qmer.cache import QmerFeaturizer
from src.utils import configure_logger

def status(phase,**kw):
    support.atomic_json(S/'progress.json',dict(seed=args.seed,attempt=attempt,phase=phase,unix=time.time(),**kw))

try:
    if not args.cpu_test:
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        assert os.environ.get('QMER_PILOT')!='1'
    for name,sha in json.loads((R/'code_sha256.json').read_text()).items():
        assert hashlib.sha256((R/'code'/name).read_bytes()).hexdigest()==sha,name
    support.STORE=support.CheckpointStore(S,args.seed,attempt)
    spec=importlib.util.spec_from_file_location('formal_native_train',R/'code/bin/train.py')
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    native.save_weights=support.STORE.save;native.load_state_dict=support.STORE.load
    original_load=QmerFeaturizer.load
    def load_and_wait(self,*a,**kw):
        status('loading_full_cache')
        data=original_load(self,*a,**kw)
        support.atomic_json(S/'cache_ready.json',dict(seed=args.seed,attempt=attempt,unix=time.time(),rows=len(data['reaction_metadata'])))
        status('cache_ready')
        if args.barrier:
            deadline=time.time()+1800
            while not (R/'start_training.json').exists():
                if time.time()>deadline:raise TimeoutError('Training-start barrier')
                time.sleep(1)
        return data
    QmerFeaturizer.load=load_and_wait
    original_tqdm=native.tqdm
    def observed_tqdm(iterable,*a,**kw):
        match=re.search(r' (train|valid) epoch (\d+)$',kw.get('desc',''))
        kw.setdefault('mininterval',30)
        for i,value in enumerate(original_tqdm(iterable,*a,**kw)):
            yield value
            if match and (i==0 or (i+1)%50==0 or i+1==len(iterable)):
                status('training' if match[1]=='train' else 'validation',epoch=int(match[2]),
                       batches_completed=i+1,batches_total=len(iterable))
    native.tqdm=observed_tqdm
    gin.parse_config_file(args.config)
    configure_logger(name='',logs_dir=str(S/'logs'),reset=True)
    support.atomic_json(S/'started.json',dict(seed=args.seed,attempt=attempt,resume=args.resume,unix=time.time(),
                                            config=str(args.config),pid=os.getpid()))
    status('initializing')
    native.train_megan(save_path=str(S))
    record=json.loads((S/'last_committed.json').read_text())
    status('completed',epochs_completed=record['epoch'],early_stopped=record['should_stop'])
    support.atomic_json(S/'completed.json',dict(seed=args.seed,attempt=attempt,epochs_completed=record['epoch'],
                                              early_stopped=record['should_stop'],unix=time.time()))
except Exception:
    status('failed',traceback=traceback.format_exc())
    raise
