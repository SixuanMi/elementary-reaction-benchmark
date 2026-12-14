"""CPU stages: train-only properties -> train reference audit -> frozen cache.

Stages are explicit; an audit failure never becomes silent training filtration.
"""
import argparse
import collections
import csv
import gzip
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('PROJECT_ROOT', str(ROOT))
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')
from src.datasets.qmer7 import DEFAULT_SOURCE, EXPECTED_ROWS
from src.qmer.core import (AK, BK, public, explicit_contract, make_vocab, property_sets,
                           replay, query, graph, decode, identity)
from src.feat.utils import fix_explicit_hs


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def rows(source, split):
    with gzip.open(Path(source) / (split + '.csv.gz'), 'rt') as f:
        yield from csv.DictReader(f)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def tupled(value):
    return tuple(map(tupled, value)) if isinstance(value, list) else value


def endpoint_work(item):
    row, mode = item
    m = public.parse(row['canonical_unmapped_smiles'])
    if mode == 'explicit':
        explicit_contract(m)
    else:
        m = fix_explicit_hs(m)
    return property_sets(m), m.GetNumAtoms() + 1


def fit(args):
    out = Path(args.out)
    if (out / 'properties.json').exists():
        raise FileExistsError('Properties already frozen; use a new directory')
    props = {t: {k: set() for k in ks} for t, ks in [('atom', AK), ('bond', BK)]}
    count, max_nodes = 0, 0
    work = ((r, args.mode) for r in rows(args.source, 'endpoints') if r['in_fit'] == 'True')
    with mp.Pool(args.workers) as pool:
        while True:
            block = list(itertools.islice(work, 2000))
            if not block:
                break
            for p, n in pool.imap(endpoint_work, block, chunksize=50):
                count += 1
                max_nodes = max(max_nodes, n)
                for t in props:
                    for k, values in p[t].items():
                        props[t][k].update(values)
            write(out / 'progress.json', {'stage': 'fit_train_endpoints', 'n': count})
    if count != 661386:
        raise ValueError('unexpected_fit_endpoint_count')
    write(out / 'properties.json', make_vocab(props)['props'])
    published = json.loads((Path(args.source) / 'FILES_SHA256.json').read_text())['files']
    hashes = {name: sha(Path(args.source) / name) for name in
              ('endpoints.csv.gz', 'train.csv.gz', 'val.csv.gz', 'test.csv.gz', 'r_only_adapter.py')}
    for name, digest in hashes.items():
        expected = published[name]['sha256'] if isinstance(published[name], dict) else published[name]
        if digest != expected:
            raise ValueError('source_hash_mismatch:' + name)
    write(out / 'fit.json', {'fit_endpoints': count, 'max_nodes': max_nodes, 'mode': args.mode,
                            'source': args.source, 'hashes': hashes, 'fit_split': 'train'})


V, MODE, LIMIT = None, None, None


def init_worker(v, mode, limit):
    global V, MODE, LIMIT
    V, MODE, LIMIT = v, mode, limit


def replay_worker(row):
    return replay(row, MODE, V, LIMIT)


def audit(args):
    out = Path(args.out)
    fitted = json.loads((out / 'fit.json').read_text())
    if fitted['mode'] != args.mode or fitted['source'] != args.source:
        raise ValueError('fit_config_mismatch')
    vocab = make_vocab(json.loads((out / 'properties.json').read_text()))
    frozen_limit = None
    # Validation/test can only use already frozen train actions.
    if args.split != 'train':
        frozen_limit = json.loads((out / 'cache_config.json').read_text())['max_steps']
        actions = [tupled(x) for x in json.loads((out / 'actions.json').read_text())]
        vocab = make_vocab(vocab['props'], actions)
    counts, actions, lengths = collections.Counter(), set(), collections.Counter()
    max_nodes = 0
    source = rows(args.source, args.split)
    if args.limit_rows:
        source = itertools.islice(source, args.limit_rows)
    dest = out / (args.split + '_audit')
    dest.mkdir(exist_ok=False)
    start = time.time()
    with mp.Pool(args.workers, initializer=init_worker, initargs=(vocab, args.mode, args.limit_steps)) as pool:
        part = 0
        while True:
            block = list(itertools.islice(source, 2000))
            if not block:
                break
            with gzip.open(dest / ('part_%05d.jsonl.gz' % part), 'wt') as f:
                for result in pool.imap(replay_worker, block, chunksize=20):
                    counts['n'] += 1
                    counts[result['status']] += 1
                    if frozen_limit is not None:
                        result['within_frozen_train_budget'] = result['passed'] and result.get('steps', 0) <= frozen_limit
                        counts['within_frozen_train_budget'] += result['within_frozen_train_budget']
                    max_nodes = max(max_nodes, result.get('max_nodes', 0))
                    if result['passed']:
                        lengths[result['steps']] += 1
                        actions.update(tupled(a) for a in result['actions'])
                        result = {k: v for k, v in result.items() if k not in
                                  ('actions', 'positions', 'rdkit_smiles', 'tensor_smiles')}
                    f.write(json.dumps(result) + '\n')
            part += 1
            write(out / 'progress.json', {'stage': 'audit_' + args.split, 'counts': counts,
                                          'seconds': time.time() - start})
    complete = counts['n'] == EXPECTED_ROWS[args.split] and not args.limit_rows
    summary = {'counts': counts, 'lengths': lengths, 'max_nodes': max_nodes,
               'full_split': complete, 'seconds': time.time() - start,
               'all_passed': counts['pass'] == counts['n'], 'diagnostic_limit': args.limit_steps}
    if frozen_limit is not None:
        summary['frozen_train_limit'] = frozen_limit
        summary['all_within_frozen_train_budget'] = counts['within_frozen_train_budget'] == counts['n']
    write(dest / 'summary.json', summary)
    if args.split == 'train' and summary['all_passed']:
        write(out / 'actions.json', sorted(actions, key=repr))
        length = 8 * ((max(lengths) + 7) // 8)
        capacity = 8 * ((max_nodes + 7) // 8)
        write(out / 'cache_config.json', {'mode': args.mode, 'max_steps': length,
                                         'max_nodes': capacity, 'schema': 'qmer7-minimal-v1'})
    print(json.dumps(summary))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['fit', 'audit'])
    p.add_argument('--source', default=DEFAULT_SOURCE)
    p.add_argument('--out', required=True)
    p.add_argument('--mode', choices=['implicit', 'explicit'], required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--split', choices=['train', 'val', 'test'], default='train')
    p.add_argument('--limit-steps', type=int, default=128)
    p.add_argument('--limit-rows', type=int, default=0)
    args = p.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    {'fit': fit, 'audit': audit}[args.stage](args)


if __name__ == '__main__':
    main()
