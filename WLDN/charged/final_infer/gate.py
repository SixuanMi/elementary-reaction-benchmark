"""Check completion and record the selected immutable Ranker checkpoint."""
import hashlib
import json
import math
import os
from pathlib import Path

FORMAL = bool(os.environ.get('WLDN_FORMAL_RUN'))
if FORMAL:
    TRAIN = Path(os.environ['WLDN_FORMAL_RUN']).resolve()
    OUT = TRAIN/'test-evaluation'
    RANK = TRAIN/'ranker'
else:
    # Only the archived December 3 bundle can implicitly address the exploratory model.
    OUT = Path(__file__).resolve().parent
    TRAIN = OUT.parent / 'full-ranker-ep15-seed42-20261130-01'
    RANK = TRAIN/'ranker-4gpu'
SIZES = {'ID': (351114, 73720), 'OOD-size': (64427, 20000), 'OOD-element': (62436, 20000)}

def read(path):
    return json.loads(path.read_text())

def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def require_frozen_selection():
    current = select()
    if current is None or not (OUT/'selection.json').is_file() or read(OUT/'selection.json') != current:
        raise ValueError('Freeze a completed, validation-selected model before opening test data.')
    return current

def select():
    if not FORMAL and OUT.name != 'full-infer-ep15-seed42-20261203':
        raise ValueError('Use charged/formal_infer.sh with an explicit validation-selected training run.')
    if not (RANK/'state.json').is_file():
        return None
    state = read(RANK/'state.json')
    if not state['complete']:
        return None
    settings = read(RANK/'settings.json')
    provenance = {}
    if FORMAL:
        from charged.formal_core import verify_selection, verify_training_cache
        seed = settings['seed']
        core = verify_selection(TRAIN/'core',seed)
        if (settings.get('protocol'), settings.get('epochs'), settings.get('effective_batch'),
                settings.get('learning_rate_decay_factor'), settings.get('learning_rate_decay_steps'),
                settings.get('core_epoch'), settings.get('core_step')) != (
                'full_validation_core_batch4_stepdecay_v2', 3, 4, .9, 35000, core['epoch'], core['step']):
            raise ValueError('Ranker training configuration differs from the formal protocol.')
        if core != verify_training_cache(TRAIN/'cache',seed):
            raise ValueError('Training cache and selected Core disagree.')
        for field, file in [('cache_manifest_sha256','manifest.json'),('search_sha256','search.json')]:
            if hashlib.sha256((TRAIN/'cache'/file).read_bytes()).hexdigest() != settings[field]:
                raise ValueError(f'Ranker training input mismatch: {file}')
        provenance = dict(seed=seed, core_epoch=core['epoch'], core_prefix=core['prefix'],
                          core_selection_sha256=hashlib.sha256((TRAIN/'core/selection.json').read_bytes()).hexdigest(),
                          ranker_rule='max_full_val_query_top1_then_min_conditional_ce_then_earliest_epoch')
    epochs = [read(RANK / 'epochs' / f'{i:02d}' / 'metrics.json') for i in range(1, settings['epochs']+1)]
    if not epochs or (FORMAL and state['history'] != epochs):
        raise ValueError('Validation reports are missing or disagree with training history.')
    for i, e in enumerate(epochs, 1):
        v = e['validation']
        if (e['epoch'] != i or e['checkpoint'] != f'epochs/{i:02d}/model'
                or (v['queries'],v['rows']) != (74041,351080)
                or not 0 < v['covered'] <= v['rows'] or not 0 <= v['conditional_ce'] < math.inf
                or not 0 <= v['query_top1'] <= v['query_covered'] <= min(v['queries'], v['covered'])
                or any(v[key] != epochs[0]['validation'][key] for key in ('covered','query_covered'))):
            raise ValueError(f'Incomplete or inconsistent validation at epoch {i}')
        if FORMAL and (e['train']['rows'], e['train']['updates'], e['updates']) != (
                2808778, 702195, 702195*i):
            raise ValueError(f'Incomplete batch-four training at epoch {i}')
    best = min(epochs,key=lambda e:(-e['validation']['query_top1'],e['validation']['conditional_ce'],e['epoch']))
    if FORMAL and (state['best'] != best or read(RANK/'best.json') != best):
        raise ValueError('Best Ranker disagrees with the full-validation selection rule.')
    prefix = RANK / best['checkpoint']
    weights = [Path(str(prefix)+s) for s in ('.index','.data-00000-of-00001')]
    return dict(**provenance, epoch=best['epoch'], checkpoint=str(prefix), updates=best['updates'],
                validation=best['validation'],sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in weights})

if __name__ == '__main__':
    record = select()
    if record is None:
        print('GATE WAIT_VALIDATION')
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / 'selection.json'
        if path.exists():
            if read(path) != record:
                raise ValueError('The saved test selection differs from the validation-selected checkpoints.')
        else:
            save(path, record)
        if FORMAL:
            def prepared(split):
                manifest = OUT/split/'manifest.json'
                if not manifest.is_file():
                    return False
                n = read(manifest)['splits']['val']['shards']
                return all((OUT/split/'val'/f'part-{i:05d}.sqlite').is_file() for i in range(n))
            ready = all(prepared(split) for split in SIZES)
        else:
            ready = all((OUT / f'prepared-{i}.json').exists() for i in range(6))
        print('GATE', 'DONE' if (OUT/'results.json').exists() else 'READY_GPU' if ready else 'READY_CPU')
