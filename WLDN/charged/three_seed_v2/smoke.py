"""Four-device qualification using archived, real training pools in an isolated output."""
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from charged import full_rank_data as data
from charged.formal_rank_train import FormalRun, tf, step_rate

root, out = map(Path, sys.argv[1:3])
stage = sys.argv[3]
model = out/'ranker'
model.mkdir(exist_ok=True)
args = SimpleNamespace(cache=root/'runs/full-ranker-ep15-seed42-20261130-01/cache',
    out=model, seed=42, gpus=4, allow_cpu=False, epochs=3, batch=4, atom_limit=24000,
    checkpoint_updates=128, checkpoint_seconds=90, max_updates=8 if stage=='start' else 0,
    max_seconds=0 if stage=='start' else 185, wait_seconds=0, decay_steps=35000)
run=FormalRun(args,data,dict(epoch=15,step=329160))
before=run.state['updates']
if before != (0 if stage=='start' else 8):
    raise RuntimeError(f'Unexpected smoke resume step {before}')
begin=time.time()
run.train()
s=run.state
checkpoint=model/s['checkpoint']
reader=tf.train.load_checkpoint(str(checkpoint))
import numpy as np
names=reader.get_variable_to_shape_map()
assert len(names)==41 and all(np.isfinite(reader.get_tensor(k)).all() for k in names)
assert sum(np.any(reader.get_tensor(k)) for k in names if '/Adam' in k)==26
assert s['updates']>before and s['totals']['rows']==4*s['updates']
assert s['totals']['learning_rate']==step_rate(s['updates']-1)
if stage=='start':
    assert s['updates']==8
else:
    end=time.time()
    windows=defaultdict(dict)
    for line in (out/'gpu.csv').read_text().splitlines():
        stamp, card, util = [v.strip() for v in line.split(',')]
        ts=datetime.strptime(stamp,'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
        minute=int(ts//60)
        if minute*60>=begin and (minute+1)*60<=end:
            window=windows[minute].setdefault(int(card),[])
            window.append(int(util))
    peaks={m:[max(w[i]) for i in range(4)] for m,w in windows.items() if len(w)==4 and min(map(len,w.values()))>=55}
    result=dict(updates=s['updates'],resumed_from=before,rows=s['totals']['rows'],
        mean_ce=s['totals']['ce_sum']/s['totals']['rows'],seconds=end-begin,peak_percent_by_card=peaks,
        covered_minutes=len(peaks),checkpoint_arrays=len(names),adam_slots_nonzero=26)
    result['passed']=len(peaks)==int(end//60)-int(np.ceil(begin/60)) and len(peaks)>=2 and min(min(p) for p in peaks.values())>60
    (out/'result.json').write_text(json.dumps(result,indent=2))
    if not result['passed']: raise RuntimeError(result)
