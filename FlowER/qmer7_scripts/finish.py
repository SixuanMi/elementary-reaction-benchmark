import json,sys,fcntl
from pathlib import Path
from statistics import mean,stdev
root=Path(__file__).resolve().parent
run=root/sys.argv[1]
read=lambda p:json.loads(p.read_text())
m=read(run/'resume.json')
done=read(run/'r_only/TRAINING_COMPLETED.json')
epochs=read(run/'r_only/epoch_progress.json')
assert done['completed_epochs']==len(epochs)==200 and [r['epoch'] for r in epochs]==list(range(200))
assert epochs[120]['start_step']==985320 and epochs[-1]['end_step']==done['total_step']
assert Path(done['last_checkpoint']).stat().st_size==done['checkpoint_bytes']>0
rank=[]
for val,ck in [(Path(m['previous_validation']),Path(m['previous_run'])/'checkpoints'),(run/'full_val',run/'r_only/checkpoints')]:
    for r in read(val/'full_results.json'):
        p=ck/r['checkpoint']
        assert r['rows']==351080 and p.stat().st_size>0
        rank.append(dict(step=r['step'],loss=r['full_val_loss'],path=str(p)))
assert len(rank)==len({r['step'] for r in rank})
best=min(rank,key=lambda r:r['loss'])
result=dict(seed=m['seed'],completed_epochs=200,final_step=done['total_step'],checked=len(rank),best=best,last=rank[-1])
with (root/'selection.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    (run/'SELECTION.json').write_text(json.dumps(result,indent=2))
    selected=[read(p) for p in sorted(root.glob('20*/SELECTION.json'))]
    if len(selected)==3:
        values=[x['best']['loss'] for x in selected]
        (root/'SEED_COMPARISON.json').write_text(json.dumps(dict(runs=selected,mean=mean(values),sample_sd=stdev(values)),indent=2))
