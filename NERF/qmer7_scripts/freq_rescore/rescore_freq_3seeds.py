"""Full 3-seed CPU rescoring of NERF-allH (epoch 300) with frequency-ranked aggregation.

Reads existing archived predictions under seed_{2025,2026,2027}/test/results/{split}/part_*.jsonl.gz
(read-only; never mutates original first-occurrence results).
For each query's 128 draws, ranks valid unique whole-system identities by:
    (-count[key], first_occurrence_index[key])
and asserts exact invariance of all candidate-length & validity statistics vs archived metrics.
"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'

import collections
import concurrent.futures
import csv
import gzip
import json
import multiprocessing
import statistics
import sys
import time
from pathlib import Path

from rdkit import RDLogger, rdBase

RDLogger.DisableLog('rdApp.*')

OUT = Path(__file__).resolve().parent
BASE = Path(os.environ.get('NERF_RUN_ROOT', str(OUT.parent)))
P = OUT.parents[1]

sys.path.insert(0, str(OUT.parent / 'test'))
sys.path.insert(0, str(OUT.parent))
sys.path.insert(0, str(P))

from identity import identity, inventory, public

SEEDS = [2025, 2026, 2027]
SPLITS = ['id_test', 'ood_size', 'ood_element']
K_VALUES = [1, 3, 5, 10, 20, 30, 50]
WORKERS = int(os.environ.get('RESCORE_WORKERS', '36'))

# Shared read-only target table per split (inherited via fork)
TARGETS = {}


def load_targets(targets_path):
    tbl = {}
    with gzip.open(targets_path, 'rt') as f:
        for line in f:
            x = json.loads(line)
            gold = collections.Counter(identity(public.parse(s)) for s in x['targets'])
            rinv = inventory(public.parse(x['R_smiles']))
            tbl[x['query_id']] = (gold, rinv)
    return tbl


def score_shard_batch(shard_paths):
    sums = {str(k): collections.Counter() for k in K_VALUES}
    lengths = collections.Counter()
    statuses = collections.Counter()
    total_raw = valid_raw = conserved_raw = 0
    q_count = 0
    chemical_cache = {}
    for shard in shard_paths:
        with gzip.open(shard, 'rt') as f:
            for line in f:
                pred = json.loads(line)
                qid = pred['query_id']
                gold, rinv = TARGETS[qid]
                counts = collections.Counter()
                order = []
                vr = cr = 0
                for c in pred['candidates']:
                    s = c.get('smiles')
                    if not s:
                        continue
                    if s not in chemical_cache:
                        try:
                            m = public.parse(s)
                            chemical_cache[s] = (identity(m), inventory(m) == rinv) if m.GetNumAtoms() else None
                        except (ValueError, RuntimeError):
                            chemical_cache[s] = None
                    val = chemical_cache[s]
                    if val is None:
                        continue
                    key, conserved = val
                    vr += 1
                    cr += int(conserved)
                    if key not in counts:
                        order.append(key)
                    counts[key] += 1
                # Frequency-descending, tie-break by first occurrence
                first_idx = {k: i for i, k in enumerate(order)}
                ranked = sorted(order, key=lambda k: (-counts[k], first_idx[k]))
                statuses[pred['status']] += 1
                lengths[len(ranked)] += 1
                total_raw += len(pred['candidates'])
                valid_raw += vr
                conserved_raw += cr
                q_count += 1
                n_gold = len(gold)
                n_row_gold = sum(gold.values())
                for k in K_VALUES:
                    hits = set(ranked[:k]) & set(gold)
                    row_hits = sum(gold[x] for x in hits)
                    sums[str(k)].update(
                        hits=len(hits),
                        labels=n_gold,
                        row_hits=row_hits,
                        row_labels=n_row_gold,
                        hit=int(bool(hits)),
                        recall=len(hits) / n_gold,
                        fill=min(k, len(ranked)) / k,
                        recall_upper=min(k, n_gold) / n_gold,
                    )
    return {
        'queries': q_count,
        'statuses': dict(statuses),
        'lengths': dict(lengths),
        'total_raw': total_raw,
        'valid_raw': valid_raw,
        'conserved_raw': conserved_raw,
        'sums': {k: dict(v) for k, v in sums.items()},
    }


def merge_and_verify(split, seed, part_results, archived_path):
    n = sum(r['queries'] for r in part_results)
    statuses = collections.Counter()
    lengths = collections.Counter()
    sums = {str(k): collections.Counter() for k in K_VALUES}
    total_raw = sum(r['total_raw'] for r in part_results)
    valid_raw = sum(r['valid_raw'] for r in part_results)
    conserved_raw = sum(r['conserved_raw'] for r in part_results)
    for r in part_results:
        statuses.update(r['statuses'])
        lengths.update(r['lengths'])
        for k in sums:
            sums[k].update(r['sums'][k])

    archived = json.loads(archived_path.read_text())
    assert n == archived['queries'], (split, seed, n, archived['queries'])
    assert total_raw == archived['raw_candidates'], (split, seed, total_raw, archived['raw_candidates'])
    assert valid_raw == archived['valid_raw_candidates'], (split, seed, valid_raw, archived['valid_raw_candidates'])
    assert conserved_raw == archived['conserved_raw_candidates'], (split, seed, conserved_raw, archived['conserved_raw_candidates'])
    hist_str = {str(k): v for k, v in lengths.items()}
    assert hist_str == archived['effective_candidate_histogram'], (split, seed, 'histogram mismatch')

    metrics = {}
    for k, z in sums.items():
        metrics[k] = {
            'Hit': z['hit'] / n,
            'MacroRecall': z['recall'] / n,
            'MicroRecall': z['hits'] / z['labels'],
            'RowRecall': z['row_hits'] / z['row_labels'],
            'Fill': z['fill'] / n,
            'Recall_upper': z['recall_upper'] / n,
            'Hit_upper': 1.0,
        }
    return {
        'dataset': split,
        'seed': seed,
        'ranking': 'frequency_desc_tie_first_occurrence',
        'queries': n,
        'query_status': dict(statuses),
        'below_50_queries': sum(v for k, v in lengths.items() if k < 50),
        'zero_candidate_queries': lengths[0],
        'mean_effective_candidates': sum(k * v for k, v in lengths.items()) / n,
        'raw_candidates': total_raw,
        'valid_raw_candidates': valid_raw,
        'conserved_raw_candidates': conserved_raw,
        'raw_valid_rate': valid_raw / total_raw if total_raw else 0.0,
        'verified_identical_pool_to_archived': True,
        'metrics': metrics,
    }


def main():
    global TARGETS
    t0 = time.time()
    assert rdBase.rdkitVersion == '2026.03.1', rdBase.rdkitVersion
    proto = json.loads((BASE / 'test_protocol.json').read_text())

    all_results = {split: {} for split in SPLITS}

    for split in SPLITS:
        ts = time.time()
        TARGETS = load_targets(proto['datasets'][split]['targets_path'])
        print(f'Loaded {split} targets ({len(TARGETS)}) in {time.time()-ts:.1f}s', flush=True)
        for seed in SEEDS:
            t1 = time.time()
            shard_dir = BASE / f'seed_{seed}' / 'test' / 'results' / split
            shards = sorted(shard_dir.glob('part_*.jsonl.gz'))
            n_batches = min(WORKERS, len(shards))
            batches = [shards[i::n_batches] for i in range(n_batches)]
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=n_batches,
                mp_context=multiprocessing.get_context('fork'),
            ) as pool:
                part_results = list(pool.map(score_shard_batch, batches))
            archived_path = BASE / f'seed_{seed}' / 'test' / 'results' / f'{split}_metrics.json'
            summary = merge_and_verify(split, seed, part_results, archived_path)
            all_results[split][str(seed)] = summary
            seed_out = OUT / f'seed_{seed}'
            seed_out.mkdir(exist_ok=True)
            (seed_out / f'{split}_metrics.json').write_text(json.dumps(summary, indent=2))
            m1 = summary['metrics']['1']
            m50 = summary['metrics']['50']
            print(
                f'DONE {split} seed={seed} ({time.time()-t1:.1f}s) '
                f'Hit@1={m1["Hit"]*100:.2f}% Rec@1={m1["MacroRecall"]*100:.2f}% '
                f'Hit@50={m50["Hit"]*100:.2f}% Rec@50={m50["MacroRecall"]*100:.2f}%',
                flush=True,
            )
        TARGETS = {}

    # Aggregate 3-seed mean +/- sample std
    agg = {}
    rows = []
    for split in SPLITS:
        agg[split] = {'queries': all_results[split]['2025']['queries'], 'metrics': {}}
        for k in map(str, K_VALUES):
            agg[split]['metrics'][k] = {}
            for m in ('Hit', 'MacroRecall', 'MicroRecall', 'RowRecall'):
                vals = [all_results[split][str(s)]['metrics'][k][m] * 100.0 for s in SEEDS]
                agg[split]['metrics'][k][m] = {
                    'mean_pct': round(statistics.mean(vals), 4),
                    'std_pct': round(statistics.stdev(vals), 4),
                    'per_seed_pct': [round(v, 4) for v in vals],
                }
        for s in SEEDS:
            for k in map(str, K_VALUES):
                mk = all_results[split][str(s)]['metrics'][k]
                rows.append({
                    'dataset': split,
                    'seed': s,
                    'K': k,
                    'Hit_pct': round(mk['Hit'] * 100.0, 4),
                    'MacroRecall_pct': round(mk['MacroRecall'] * 100.0, 4),
                    'MicroRecall_pct': round(mk['MicroRecall'] * 100.0, 4),
                    'mean_effective_candidates': round(all_results[split][str(s)]['mean_effective_candidates'], 4),
                })

    with (OUT / 'per_seed_freq.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    final_summary = {
        'ranking': 'frequency_desc_tie_first_occurrence',
        'source_predictions': 'fixedbeta01_300ep_3seeds_20261128/seed_{2025,2026,2027}/test/results',
        'seeds': SEEDS,
        'checkpoint_epoch': 300,
        'rdkit': rdBase.rdkitVersion,
        'verified_identical_candidate_pools_to_archived': True,
        'elapsed_seconds': round(time.time() - t0, 2),
        'summary': agg,
    }
    (OUT / 'LAST300_FREQ_THREE_SEED_SUMMARY.json').write_text(json.dumps(final_summary, indent=2))
    print('ALL_COMPLETE', round(time.time() - t0, 2), 'seconds', flush=True)


if __name__ == '__main__':
    main()
