"""Frozen real-data pilot artifacts for native training/cache integration tests."""
import argparse
import gzip
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('PROJECT_ROOT', str(ROOT))
from qmer_prepare import write
from src.qmer.core import *


def main(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    with gzip.open(Path(args.samples) / 'train_oracle_sample.jsonl.gz', 'rt') as f:
        rows = [json.loads(next(f)) for _ in range(256)]
    props = {t: {k: set() for k in keys} for t, keys in [('atom', AK), ('bond', BK)]}
    for row in rows:
        r, p, _ = pair(row['R_smiles'], row['P_smiles'], 'explicit')
        for m in (r, p):
            for t, features in property_sets(m).items():
                for k, values in features.items():
                    props[t][k].update(values)
    v = make_vocab(props)
    actions, lengths, max_nodes = set(), [], 0
    for row in rows:
        result = replay(row, 'explicit', v, 128)
        if not result['passed']:
            raise RuntimeError(result)
        actions.update(result['actions'])
        lengths.append(result['steps'])
        max_nodes = max(max_nodes, result['max_nodes'])
    (out / 'train_audit').mkdir()
    write(out / 'properties.json', v['props'])
    write(out / 'actions.json', sorted(actions, key=repr))
    write(out / 'train_audit/summary.json', {'all_passed': True, 'full_split': False,
        'counts': {'n': len(rows), 'pass': len(rows)}})
    write(out / 'cache_config.json', {'mode': 'explicit', 'max_steps': 8 * ((max(lengths) + 7) // 8),
        'max_nodes': 8 * ((max_nodes + 7) // 8), 'schema': 'qmer7-minimal-v1'})
    print(json.dumps({'train_pilot': len(rows), 'actions': len(actions), 'max_steps': max(lengths)}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--samples', required=True)
    main(p.parse_args())
