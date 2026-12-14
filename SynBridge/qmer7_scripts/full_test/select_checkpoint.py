from protocol import RUN, TRAIN, WEIGHT, SEED, completion_reason, checked_weight, digest, read, save
import torch

status = read(TRAIN/'val_loss_status.json')
identity = read(TRAIN/'resolved.json')
last = torch.load(TRAIN/'latest.pt', weights_only=True, map_location='cpu')
assert last['identity'] == identity and identity['seed'] == SEED
assert all(status[k] == v for k,v in last['monitor'].items())
reason = completion_reason(status,last['step'])
del last
best = torch.load(WEIGHT, weights_only=True, map_location='cpu')
assert best['identity']==identity and best['epoch']==status['best_epoch']
assert best['val_loss']==best['best_val_loss']==status['best_val_loss']
manifest = dict(seed=SEED, best_epoch=best['epoch'], best_val_loss=best['val_loss'],
                final_epoch=status['epoch'], finished_by=reason, sha256=digest(WEIGHT))
del best
RUN.mkdir(exist_ok=True)
if (RUN/'selection.json').exists():
    assert read(RUN/'selection.json') == manifest
else:
    save(RUN/'selection.json',manifest)
print(manifest,flush=True)
