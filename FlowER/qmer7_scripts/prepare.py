import json, shutil
from pathlib import Path

root = Path(__file__).resolve().parent
runs = root.parent
base = runs / 'qmer7_quantum_ablation_dual4090_cli_fixed_20261112'
repeats = runs / 'r_only_seed_repeats_20261128'
refval = runs / 'r_only_all66_full_val_20261114'
read = lambda p: json.loads(p.read_text())

def change(text, old, new):
    assert text.count(old)==1, old
    return text.replace(old, new)

for seed in (2025, 2026, 2027):
    parent = base if seed==2026 else repeats/str(seed)
    prior = parent/'r_only'
    job = root/str(seed)
    job.mkdir()
    src = job/'source'
    shutil.copytree(parent/'source', src)
    shutil.copy(parent/'SOURCE_REVISION.txt',job)
    prevval = refval if seed==2026 else parent/'full_val'
    pv = read(prevval/'summary.json')
    done = read(prior/'TRAINING_COMPLETED.json')
    assert pv['count']==66 and done['completed_epochs']==120 and done['total_step']==985320
    ckpt = prior/'checkpoints/last.pt'
    assert Path(done['last_checkpoint'])==ckpt and ckpt.stat().st_size==done['checkpoint_bytes']
    meta = dict(seed=seed, continuation_rng_seed=seed+120*10000, checkpoint=str(ckpt), previous_run=str(prior), previous_validation=str(prevval), completed_epochs=120, start_step=985320, target_epochs=200)
    (job/'resume.json').write_text(json.dumps(meta,indent=2))
    cfgfile=src/'configs/quantum_ablation/r_only.json'
    cfg=read(cfgfile)
    assert cfg['seed']==seed and cfg['epoch']==120 and not cfg['quantum_enabled']
    cfg.update(epoch=200,epochs=200,resume=True,load_from=str(ckpt))
    cfgfile.write_text(json.dumps(cfg,indent=2))
    p=src/'benchmark/templates/full_train.py'
    t=change(p.read_text(),"args.resume=False;args.load_from=''","args.resume=True;args.load_from=plan['ablation']['load_from']")
    t=change(t,"for epoch in range(args.epoch):","for epoch in range(start_epoch, args.epoch):")
    t=change(t,"    epoch_records = []","""    start_epoch = int(state['completed_epochs'])
    assert start_epoch == 120 and total_step == 985320 and args.epoch == 200
    prior = Path(args.load_from).parents[1]
    epoch_records = json.loads((prior/'epoch_progress.json').read_text())
    assert len(epoch_records)==start_epoch and epoch_records[-1]['end_step']==total_step
    assert scheduler.last_epoch == total_step and scheduler._step_count == total_step + 1
    assert optimizer.param_groups[0]['lr'] == state['optimizer']['param_groups'][0]['lr'] == scheduler.get_last_lr()[0]
    adam = list(optimizer.state.values())
    assert adam and all(int(a['step'].item())==total_step and a['exp_avg'].shape==a['exp_avg_sq'].shape for a in adam)
    restored = dict(checkpoint=args.load_from, epochs=start_epoch, step=total_step, lr=optimizer.param_groups[0]['lr'], adam_states=len(adam), scheduler_last_epoch=scheduler.last_epoch, scheduler_step_count=scheduler._step_count, checkpoint_keys=sorted(state))
    Path(os.environ['FLOWER_RUN'],'RESTORED.json').write_text(json.dumps(restored,indent=2))""")
    t=change(t,"set_seed(plan['seed'])","set_seed(plan['seed'] + 120*10000)")
    p.write_text(t)
    compile(t,str(p),'exec')
    val=job/'full_val'; val.mkdir()
    t=(repeats/'2025/full_val/evaluate.py').read_text()
    t=change(t,"['total_step']//15000 and all", "['total_step']//15000-985320//15000 and all")
    compile(t,'evaluate.py','exec')
    (val/'evaluate.py').write_text(t)
