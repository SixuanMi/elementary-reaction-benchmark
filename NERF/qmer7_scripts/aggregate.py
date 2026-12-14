import json,os,statistics
from pathlib import Path
root = Path(__file__).resolve().parent
seeds = [2025,2026,2027]
runs = [root / f'seed_{seed}' for seed in seeds]
if not all((run/'test'/'COMPLETE.json').exists() for run in runs):
    raise SystemExit(0)
read=lambda path:json.loads(path.read_text())
summaries=[read(run/'test'/'SUMMARY.json') for run in runs]
out={'training_seeds':seeds,'checkpoints':[read(run/'BEST.json')['selected'] for run in runs],'datasets':{}}
for panel in summaries[0]['datasets']:
    data=[s['datasets'][panel] for s in summaries]
    assert len({r['queries'] for r in data})==1
    metrics={}
    for k in data[0]['metrics_percent']:
        metrics[k]={}
        for m in ('Hit','MacroRecall'):
            vals=[r['metrics_percent'][k][m] for r in data]
            metrics[k][m]={'per_seed_percent':vals,'mean':statistics.mean(vals),'sample_sd':statistics.stdev(vals)}
    out['datasets'][panel]={'queries':data[0]['queries'],'metrics_percent':metrics,
                            'mean_candidates_per_seed':[r['candidate_lengths']['mean'] for r in data]}
tmp=root/f'three_seed_summary.{os.getpid()}.tmp'
tmp.write_text(json.dumps(out,indent=2))
tmp.replace(root/'THREE_SEED_SUMMARY.json')
