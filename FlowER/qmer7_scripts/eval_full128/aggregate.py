import csv, json, statistics
from pathlib import Path
root=Path(__file__).resolve().parent
ks=[1,3,5,10,20,30,50]
seeds=[2025,2026,2027]
splits=['id','ood_size','ood_element']
read=lambda p:json.loads(p.read_text())
import fcntl
lock = (root/'aggregate.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX)
if any(not (root/str(s)/'EVALUATION_COMPLETED.json').is_file() for s in seeds):
    print('Waiting for other seeds to finish.', flush=True)
    raise SystemExit(0)
if (root/'RESULTS.md').exists():
    raise SystemExit(0)
expected = {'id': (73720,351114), 'ood_size': (20000,64427), 'ood_element': (20000,62436)}
rows=[]
for seed in seeds:
    run=root/str(seed)
    assert read(run/'EVALUATION_COMPLETED.json')['raw_samples']==113720*128
    for split in splits:
        summary=read(run/split/'metrics_summary.json')
        assert (summary['unique_R'],summary['labels'])==expected[split]
        assert summary['raw_samples']==summary['unique_R']*128 and summary['verification_passed']
        assert [m['K'] for m in summary['metrics']]==ks
        for m in summary['metrics']:
            rows.append(dict(seed=seed,split=split,K=m['K'],Hit_pct=100*m['Hit'],Recall_pct=100*m['Recall'],labels=summary['labels']))
with (root/'per_seed.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
table=[]
for k in ks:
    line=[str(k)]
    for sp in splits:
        rs=[r for r in rows if r['split']==sp and r['K']==k]
        for metric in ('Hit_pct','Recall_pct'):
            vals=[r[metric] for r in rs];line.append(f'{statistics.mean(vals):.2f} ± {statistics.stdev(vals):.2f}')
    table.append('| '+' | '.join(line)+' |')
report=['# R-only 200-epoch full inference','', '73,720 ID, 20,000 OOD-size and 20,000 OOD-element queries, 128 raw samples per query per model. Percent, mean ± sample SD across three training seeds.','', '| K | ID Hit | ID Recall | OOD-size Hit | OOD-size Recall | OOD-element Hit | OOD-element Recall |','|---:|---:|---:|---:|---:|---:|---:|',*table,'','## Per-model results at K=50','','| Seed | ID Hit / Recall | OOD-size Hit / Recall | OOD-element Hit / Recall |','|---:|---:|---:|---:|']
for seed in seeds:
    row=[str(seed)]
    for s in splits:
        v=next(r for r in rows if r['seed']==seed and r['split']==s and r['K']==50)
        row.append(f"{v['Hit_pct']:.2f} / {v['Recall_pct']:.2f}")
    report.append('| '+' | '.join(row)+' |')
(root/'RESULTS.md').write_text('\n'.join(report)+'\n')
print('\n'.join(report),flush=True)
