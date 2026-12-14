"""Construct native sparse matrices only from strictly validated supervision."""
import argparse
import collections
import gzip
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('PROJECT_ROOT', str(ROOT))
import pandas as pd
from scipy import sparse
from src.qmer.core import make_vocab, replay
from src.qmer.cache import samples_to_native, validate_masks
from src.feat.megan_graph import MeganTrainingSamplesFeaturizer
from src.split.basic_splits import DefaultSplit
from qmer_prepare import rows, tupled, write, sha

V, CFG, FEAT = None, None, None


def init(v, cfg):
    global V, CFG, FEAT
    V, CFG = v, cfg
    FEAT = MeganTrainingSamplesFeaturizer(DefaultSplit(), n_jobs=1, forward=True,
                                         max_n_steps=cfg['max_steps'])


def work(row):
    result, samples = replay(row, CFG['mode'], V, CFG['max_steps'], keep_samples=True)
    if result['passed']:
        try:
            mask = validate_masks(samples, V, FEAT, CFG['max_nodes'])
            result.update(mask)
            if not all(mask.values()):
                raise ValueError('gold_masked')
            return result, samples_to_native(samples, V, CFG['max_nodes'])
        except Exception as exc:
            result.update(passed=False, status='cache_or_mask_error', error=repr(exc))
    return result, None


def build(args):
    audit = Path(args.audit)
    cfg = json.loads((audit / 'cache_config.json').read_text())
    train_audit = json.loads((audit / 'train_audit/summary.json').read_text())
    if not train_audit['all_passed']:
        raise RuntimeError('train_audit_failed')
    if not train_audit['full_split'] and not args.pilot:
        raise RuntimeError('full_train_audit_required')
    if not args.pilot:
        if not args.endpoint_audit:
            raise RuntimeError('full_endpoint_audit_required')
        ep = json.loads(Path(args.endpoint_audit).read_text())
        if (not ep['complete'] or ep['counts']['passed'] != ep['counts']['n'] or
            ep['counts']['n'] != 861888 or ep['mode'] != cfg['mode'] or
            ep['properties_sha256'] != sha(audit / 'properties.json')):
            raise RuntimeError('endpoint_gate_failed')
    v = make_vocab(json.loads((audit / 'properties.json').read_text()),
                   [tupled(a) for a in json.loads((audit / 'actions.json').read_text())])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'cache_config.json', cfg)
    props = v['props']
    write(out / 'prop2oh.json', {**props, 'atom_2oh': v['prop2oh']['atom'], 'bond_2oh': v['prop2oh']['bond']})
    write(out / 'all_actions.json', v['action_tuples'])
    chunks, counters = [], collections.defaultdict(collections.Counter)
    offset, reaction_id = 0, 0
    with mp.Pool(args.workers, initializer=init, initargs=(v, cfg)) as pool, \
         open(out / 'metadata.csv', 'w') as meta_out, gzip.open(out / 'rejected.jsonl.gz', 'wt') as rejected:
        header = True
        for split in ('train', 'val'):
            if args.sample_dir:
                with gzip.open(Path(args.sample_dir) / (split + '_oracle_sample.jsonl.gz'), 'rt') as f:
                    iterator = iter([json.loads(line) for line in f])
            else:
                iterator = rows(args.source, split)
            if args.pilot:
                iterator = itertools.islice(iterator, args.pilot)
            while True:
                block = list(itertools.islice(iterator, 200))
                if not block:
                    break
                mats = {k: [] for k in ('atom', 'bond', 'sample_data')}
                metadata = []
                for result, data in pool.imap(work, block, chunksize=5):
                    c = counters[split]
                    c['rows'] += 1
                    c[result['status']] += 1
                    if not result['passed']:
                        rejected.write(json.dumps(result) + '\n')
                        if split == 'train':
                            raise RuntimeError('train_supervision_or_mask_failed:' + result['record_id'])
                        reaction_id += 1
                        continue
                    metadata.append({'reaction_ind': reaction_id, 'record_id': result['record_id'],
                        'is_train': int(split == 'train'), 'n_samples': result['steps'],
                        'start_ind': offset, 'final_smi': result['tensor_smiles']})
                    offset += result['steps']
                    reaction_id += 1
                    for name in mats:
                        mats[name].append(data[name])
                if metadata:
                    pd.DataFrame(metadata).to_csv(meta_out, header=header, index=False)
                    header = False
                    chunk = out / ('chunk_%05d' % len(chunks))
                    chunk.mkdir()
                    for name in mats:
                        sparse.save_npz(chunk / (name + '.npz'), sparse.vstack(mats[name]).tocsr())
                    chunks.append(chunk)
                write(out / 'progress.json', {'counts': counters, 'steps': offset})
    # Native matrices keep the original training loader/model path. Compact row
    # offsets remove only empty slots; per-reaction tensors and sample weights stay identical.
    for name, dest in [('atom', 'nodes'), ('bond', 'adj'), ('sample_data', 'sample_data')]:
        matrix = sparse.vstack([sparse.load_npz(ch / (name + '.npz')) for ch in chunks]).tocsr()
        sparse.save_npz(out / (dest + '.npz'), matrix)
        del matrix
    full = not args.pilot and not args.sample_dir
    if full and (counters['train']['rows'] != 2808778 or counters['val']['rows'] != 351080):
        raise ValueError('cache_source_row_count_mismatch')
    write(out / 'info.json', {'max_n_nodes': cfg['max_nodes'], 'format': 'sparse', 'features': ['atom', 'bond']})
    write(out / 'release.json', {'complete': True, 'train_all_passed': True,
        'scope': 'full' if full else 'pilot', 'train_rows': counters['train']['rows'],
        'counts': counters, 'config': cfg, 'source': args.source,
        'endpoint_audit': args.endpoint_audit,
        'audit_hashes': {name: sha(audit / name) for name in
                         ('properties.json', 'actions.json', 'train_audit/summary.json')},
        'all_cached_gold_train_and_inference_masks_checked': True,
        'hashes': {name: sha(out / name) for name in
                   ('all_actions.json', 'prop2oh.json', 'metadata.csv', 'nodes.npz', 'adj.npz', 'sample_data.npz')}})
    print(json.dumps(counters))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--audit', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--pilot', type=int, default=0)
    p.add_argument('--sample-dir')
    p.add_argument('--endpoint-audit')
    args = p.parse_args()
    if args.sample_dir and not args.pilot:
        p.error('--sample-dir requires --pilot')
    build(args)
