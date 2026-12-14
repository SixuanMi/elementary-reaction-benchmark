"""Compare the two candidate checkpoints with common prior noise on validation R."""
import gzip
import json
import math
import statistics
import sys
from pathlib import Path

def compare(train, protocol):
    project = train.parent.parent
    sys.path.insert(0, str(project/'eval_ckpt035_id_ood_20261113'))
    import run as gen
    import score
    read = lambda p: json.loads(p.read_text())
    cfg = read(train/'CONFIG.json')
    folder = train/'val_best_last'
    source = project/'ablation_20261116/INPUTS.json'
    assert gen.sha(source) == 'd328ac308534838c4421054a03add74ee261dae13671a96a069ee6c77843249d'
    panel = read(source)['val']
    queries = panel['queries']
    assert len(queries) == len({q['query_id'] for q in queries}) == 1000
    labels = folder/'inputs/val'
    labels.mkdir(parents=True, exist_ok=True)
    with gzip.open(labels/'targets.jsonl.gz','wt') as f:
        for q in queries:
            targets = panel['targets'][q['query_id']]
            assert targets
            f.write(json.dumps(dict(q, targets=targets))+'\n')
    score.E = folder
    gen.initialize()
    for k in ('sampling_seed','temperatures','draws_per_temperature','K'):
        assert gen.C[k] == protocol[k]
    ranking = read(train/'VALIDATION_RANKING.json')
    assert len(ranking)==300 and read(train/'BEST.json')['padding_width']==23
    best = ranking[0]
    last = max(ranking, key=lambda r:r['global_step'])
    assert last['global_step']==300*cfg['steps_per_epoch']
    summaries, details = {}, {}
    for r in (best,last):
        step = r['global_step']
        if step in summaries:
            continue
        path = train/r['checkpoint']
        assert gen.sha(path)==r['checkpoint_sha256']
        ck = gen.torch.load(path,map_location='cpu',weights_only=False)
        assert ck['global_step']==step and ck['config']['seed']==cfg['seed'] and ck['beta']==0.1
        gen.MODEL.load_state_dict(ck['model'],strict=True)
        del ck
        gen.MODEL.eval()
        dest=folder/path.stem
        (dest/'val').mkdir(parents=True,exist_ok=True)
        with gzip.open(dest/'val/part_00000.jsonl.gz','wt',compresslevel=1) as f:
            for q in queries:
                pred=gen.generate(q)
                assert pred['attempted_draws']==(128 if pred['status']=='ok' else 0)
                f.write(json.dumps(pred)+'\n')
        result=score.score_dataset(dest,'val')
        rec=read(train/'validation_pad23'/('checkpoints_'+path.stem+'.json'))
        assert rec['width']==23 and rec['metric']['mean']['loss']==r['val_loss']
        summaries[step]=dict(epoch=ck_epoch(step,cfg),checkpoint=r,loss_terms=rec['metric']['mean'],
                            metrics=result['metrics'],mean_candidates=result['mean_effective_candidates'],queries=result['queries'])
        with gzip.open(dest/'val_per_query.jsonl.gz','rt') as f:
            details[step]={x['query_id']:x['metrics'] for line in f for x in [json.loads(line)]}
    b,l=best['global_step'],last['global_step']
    delta={}
    for k in ('1','50'):
        for m in ('hit','recall'):
            v=[100*(details[l][q['query_id']][k][m]-details[b][q['query_id']][k][m]) for q in queries]
            avg=statistics.mean(v)
            err=1.96*statistics.stdev(v)/math.sqrt(len(v))
            delta[m+'@'+k]=dict(delta_pp=avg,approx_query_ci95_pp=[avg-err,avg+err])
    gen.write(train/'BEST_LAST_VAL.json',dict(padding_width_for_loss=23,panel_source=str(source),seed=cfg['seed'],
             sampling_seed=protocol['sampling_seed'],best=summaries[b],last=summaries[l],
             last_minus_best_val_loss=last['val_loss']-best['val_loss'],last_minus_best=delta))
def ck_epoch(step,cfg):
    return step//cfg['steps_per_epoch']
