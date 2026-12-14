"""Compare representations on frozen train rows, without fitting a neural model."""
import os
import sys
import json
import gzip
import time
import collections
import multiprocessing as mp
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('PROJECT_ROOT', str(ROOT))
OUT = Path(os.environ['QMER_OUTPUT'])
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('LOGS_DIR', str(OUT / 'logs'))
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
from src.qmer.core import make_vocab, replay
from src.feat.graph_features import ATOM_PROPS, BOND_PROPS


def worker(item):
    row, mode = item
    # Diagnostic vocabulary only. Never saved as a fitted training vocabulary.
    v = make_vocab({'atom': {**ATOM_PROPS, 'formal_charge': list(range(-4, 5)),
                            'num_explicit_hs': list(range(9))}, 'bond': BOND_PROPS})
    return replay(row, mode, v, limit=128)


def main():
    start = time.time()
    sample = Path(os.environ['QMER_SAMPLE'])
    with gzip.open(sample, 'rt') as f:
        rows = [json.loads(line) for line in f]
    counts = collections.defaultdict(collections.Counter)
    failures = collections.defaultdict(list)
    tasks = ((row, mode) for row in rows for mode in ('implicit', 'explicit'))
    with mp.Pool(4) as pool, gzip.open(OUT / 'replays.jsonl.gz', 'wt') as stream:
        for i, r in enumerate(pool.imap(worker, tasks, chunksize=16), 1):
            stream.write(json.dumps(r) + '\n')
            c = counts[r['mode']]
            c['n'] += 1
            c[r['status']] += 1
            c['max_steps'] = max(c['max_steps'], r.get('steps', 0))
            c['max_nodes'] = max(c['max_nodes'], r.get('max_nodes', 0))
            for action in r['actions']:
                c['action_' + action[0]] += 1
            if not r['passed'] and len(failures[r['mode']]) < 100:
                failures[r['mode']].append(r)
            if i % 128 == 0:
                (OUT / 'progress.json').write_text(json.dumps({'done': i, 'counts': counts}))
    (OUT / 'failures.json').write_text(json.dumps(failures, indent=2))
    (OUT / 'summary.json').write_text(json.dumps({'counts': counts, 'seconds': time.time() - start,
        'source': str(sample), 'scope': '4096 fixed reservoir train rows, both representations; diagnostic vocabulary',
        'complete': True}, indent=2))
    print(json.dumps(counts))


if __name__ == '__main__':
    main()
