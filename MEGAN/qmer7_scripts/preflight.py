import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import torch

R=Path(__file__).resolve().parent
T=R/'preflight';T.mkdir(exist_ok=False)
env=os.environ.copy();env['RANDOM_SEED']='2025';env['LOGS_DIR']=str(T/'logs')
def run(name,cmd):
    with open(T/(name+'.log'),'w') as f:
        p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
    assert p.returncode==0,(name,(T/(name+'.log')).read_text()[-5000:])
py=sys.executable
run('reference',[py,str(R/'reference_train.py'),str(R/'configs/preflight_2.gin'),str(T/'reference')])
run('continuous',[py,str(R/'train_worker.py'),'--seed','2025','--output',str(T/'continuous'),
                  '--config',str(R/'configs/preflight_2.gin'),'--cpu-test'])
run('split_first',[py,str(R/'train_worker.py'),'--seed','2025','--output',str(T/'split'),
                   '--config',str(R/'configs/preflight_1.gin'),'--cpu-test'])
run('split_resume',[py,str(R/'train_worker.py'),'--seed','2025','--output',str(T/'split'),
                    '--config',str(R/'configs/preflight_2.gin'),'--cpu-test','--resume'])
def weights(root):return torch.load(root/'model.pt',map_location='cpu',weights_only=False)
reference=weights(T/'reference');continuous=weights(T/'continuous');resumed=weights(T/'split')
for key in reference['model']:
    assert torch.equal(reference['model'][key],continuous['model'][key]),('fresh parity',key)
    assert torch.equal(continuous['model'][key],resumed['model'][key]),('resume parity',key)
def committed(root):
    meta=json.loads((root/'last_committed.json').read_text())
    return torch.load(root/meta['state_path'],map_location='cpu',weights_only=False)
c=committed(T/'continuous');r=committed(T/'split')
for k in ['epoch','lr','base_lr','best_acc','no_progress','no_progress_lr','warmup_epochs','metrics']:
    assert c[k]==r[k],('state',k)
assert torch.equal(c['rng']['torch'],r['rng']['torch'])
assert (c['rng']['numpy'][1]==r['rng']['numpy'][1]).all()
assert c['rng']['python']==r['rng']['python']
def recursive_equal(x,y):
    if isinstance(x,torch.Tensor):return torch.equal(x,y)
    if isinstance(x,dict):return x.keys()==y.keys() and all(recursive_equal(x[k],y[k]) for k in x)
    if isinstance(x,(list,tuple)):return len(x)==len(y) and all(recursive_equal(a,b) for a,b in zip(x,y))
    return x==y
assert recursive_equal(continuous['optimizer'],resumed['optimizer'])
# Fresh re-launch must fail before writing any checkpoint.
before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (T/'split').rglob('*.pt')}
p=subprocess.run([py,str(R/'train_worker.py'),'--seed','2025','--output',str(T/'split'),
                  '--config',str(R/'configs/preflight_2.gin'),'--cpu-test'],capture_output=True,text=True,env=env)
assert p.returncode!=0 and 'Existing run' in p.stderr
assert before=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (T/'split').rglob('*.pt')}
# Monotonic best and immutable archives, independent of the native selection loop.
import training_support as support
store=support.CheckpointStore(T/'retention',2025,'first');model=torch.nn.Linear(2,1);opt=torch.optim.Adam(model.parameters())
store.save(T/'retention/model.pt',model,opt,epoch=0,lr=.001)
archive=store.archives[0]['path'];sha=support.digest(archive)
try:store.save(T/'retention/model.pt',model,opt,epoch=0,lr=.001)
except FileExistsError:pass
else:raise AssertionError('Immutable archive was overwritten')
assert support.digest(archive)==sha
store.save(T/'retention/model_best.pt',model,opt,epoch=0,valid_acc=.8)
best_sha=support.digest(T/'retention/model_best.pt')
store.save(T/'retention/model_best.pt',model,opt,epoch=1,valid_acc=.7)
assert support.digest(T/'retention/model_best.pt')==best_sha
store.save(T/'retention/model_best.pt',model,opt,epoch=2,valid_acc=.9)
assert len(list((T/'retention/best_history/first').glob('*.pt')))==3
assert json.loads((T/'retention/best_checkpoint.json').read_text())['valid_path_acc']==.9
fixture=T/'chart_check';fixture.mkdir();os.symlink(T/'continuous',fixture/'seed_2025')
run('chart_check',[py,str(R/'plot_progress.py'),str(fixture)])
assert (fixture/'progress_reports/latest/loss_curves.png').stat().st_size>1000
support.atomic_json(R/'preflight_acceptance.json',dict(passed=True,
    original_vs_wrapped_fresh_weights_bitwise_equal=True,continuous_vs_resumed_weights_bitwise_equal=True,
    optimizer_and_scheduler_state_equal=True,rng_state_equal=True,
    relaunch_refused_without_checkpoint_change=True,immutable_archive_duplicate_refused=True,
    best_cannot_regress=True,all_best_history_retained=True,plot_generation_passed=True,
    scope='CPU pilot cache, original network; two epochs x4 train draws'))
print('PREFLIGHT PASSED',flush=True)
