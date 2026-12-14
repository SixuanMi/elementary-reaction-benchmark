import os
import gzip
import hashlib
import json
from pathlib import Path

SUITE = Path(__file__).resolve().parent.parent
SEED = int(os.environ["SYNBRIDGE_TRAIN_SEED"])
assert SEED in (2025,2026,2027)
TRAIN = SUITE / f"seed{SEED}"
RUN = TRAIN / "full_test128"
BASE = SUITE.parent
OLD = BASE / 'eval83_90_3x100_s128'
WEIGHT = TRAIN / 'best_val_loss.pt'
SPLITS = ('test','ood_size','ood_element')
KS = (1,3,5,10,20,30,50)
COUNTS = {'test':(73720,351114),'ood_size':(20000,64427),'ood_element':(20000,62436)}
CHUNK = 16

def read(path):
    return json.loads(path.read_text())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def export(split, kind):
    path = BASE/'eval_v1'/f'{split}.{kind}.jsonl.gz'
    assert digest(path) == read(BASE/'verified_data_v1.json')['eval'][split]['files'][path.name]
    with gzip.open(path,'rt') as f:
        return list(map(json.loads,f))

def inputs(split):
    rows = sorted(export(split,'inputs'),key=lambda r: hashlib.sha256(f"42/{r['R_id']}".encode()).digest())
    assert len(rows) == len({r['R_id'] for r in rows}) == COUNTS[split][0]
    assert rows[:100] == read(OLD/'inputs.json')[split]
    return rows

def file(split, start):
    return RUN/'draws'/split/f'{start:06}.json.gz'

def dump(path, values):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.partial')
    with gzip.open(tmp,'wt',compresslevel=2) as f:
        json.dump(values,f,separators=(',',':'))
    tmp.replace(path)

def load(path):
    with gzip.open(path,'rt') as f:
        return json.load(f)

def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(path)

def completion_reason(status, step):
    epoch = status["epoch"]
    assert step == epoch * 5486 and 1 <= status["best_epoch"] <= epoch <= 200
    if status["stale_epochs"] >= 10:
        return "early_stop"
    if epoch == 200:
        return "epoch_cap"
    raise ValueError(f"Training has not reached its stopping criterion at epoch {epoch}")

def checked_weight():
    import torch
    manifest = read(RUN/"selection.json")
    assert digest(WEIGHT) == manifest["sha256"]
    state = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    assert state["epoch"] == manifest["best_epoch"] and state["best_val_loss"] == manifest["best_val_loss"]
    assert state["identity"] == read(TRAIN/"resolved.json") and state["identity"]["seed"] == SEED
    assert state["identity"]["config"]["model"]["flow"]["sigma"]["max"] == 1.0
    return state
