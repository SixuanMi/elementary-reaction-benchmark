"""Multi-GPU (4x L40S) full inference + dual scoring (frequency-ranked & first-occurrence)
for NERF-allH (epoch 300) with single temperature T=0.7 x 128 draws.

Uses allh_decoder_explicit (SetNoImplicit(True) + MolToSmiles(mol, allHsExplicit=True)).
Saves raw shard outputs under <out>/seed_<seed>/results/<split>/part_*.jsonl.gz
and scores both frequency-ranked and first-occurrence metrics on the same node.
"""
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'

import collections
import concurrent.futures
import gzip
import hashlib
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import RDLogger, rdBase

RDLogger.DisableLog('rdApp.*')

OUT_ROOT = Path(__file__).resolve().parent
BASE = OUT_ROOT.parent
P = BASE.parent

sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / 'test'))
sys.path.insert(0, str(P))

from allh_decoder_explicit import allh_decoder_explicit
from audit import common, encode_status, mol, side_features
from config import parser
from dataset import TransformerDataset
from identity import identity, inventory, public
from model import MoleculeVAE

TEMP = 0.7
N_BLOCKS = 4
DRAWS_PER_BLOCK = 32
TOTAL_DRAWS = N_BLOCKS * DRAWS_PER_BLOCK
SAMPLING_SEED = 2019
K_VALUES = [1, 3, 5, 10, 20, 30, 50]
SPLITS = ['id_test', 'ood_size', 'ood_element']

# Worker globals for GPU inference
MODEL = None
DEVICE = None

# Worker global for CPU scoring (fork-inherited)
TARGETS = {}


def seed_for(qid, block):
    return int(hashlib.sha256(f"{SAMPLING_SEED}|{qid}|{block}".encode()).hexdigest()[:15], 16)


def init_gpu_worker(ckpt_path, n_gpus, worker_counter):
    global MODEL, DEVICE
    with worker_counter.get_lock():
        wid = worker_counter.value
        worker_counter.value += 1
    gpu_id = wid % n_gpus
    DEVICE = f'cuda:{gpu_id}'
    torch.cuda.set_device(gpu_id)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    args = parser.parse_args(['--vae', '--dim', '256', '--depth', '6'])
    args.local_rank = DEVICE
    MODEL = MoleculeVAE(args, 100, 256, 6).to(DEVICE)
    saved = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    MODEL.load_state_dict(saved['model'], strict=True)
    del saved
    MODEL.eval()


def build_source(row):
    pub = common.build_query_input(row['R_smiles'])
    m = mol(pub['smiles'])
    if any(a.GetIsotope() or a.GetNumRadicalElectrons() or a.GetNumExplicitHs() or a.GetNumImplicitHs() for a in m.GetAtoms()):
        return None, 'unsupported_isotope_radical_or_H_inventory'
    for i, a in enumerate(m.GetAtoms()):
        a.SetAtomMapNum(i + 1)
    f = side_features(m)
    status = encode_status(f)
    if status != 'ok':
        return None, 'model_capacity:' + status
    item = {'element': f['element'], 'reactant': np.ones(len(f['element']), dtype=np.int32)}
    item.update({'src_' + k: f[k] for k in ['bond', 'aroma', 'charge', 'mask', 'segment']})
    b = TransformerDataset.collate_fn([TransformerDataset(False, [item])[0]])
    return {k: v.to(DEVICE) for k, v in b.items()}, None


def generate_one(row):
    b, err = build_source(row)
    r = {'query_id': row['query_id'], 'status': 'ok', 'candidates': [], 'attempted_draws': 0}
    if err:
        r.update(status='unsupported_input', error=err)
        return r
    with torch.no_grad():
        emb = MODEL.M_encoder(
            b['element'], b['src_bond'], b['src_aroma'],
            b['src_charge'], b['src_mask'], b['src_segment'], b['reactant']
        )
        element = b['element'][0].cpu()
        mask = b['src_mask'][0].cpu()
        src_bond_exp = b['src_bond'].expand(DRAWS_PER_BLOCK, -1, -1).contiguous()
        src_mask_exp = b['src_mask'].expand(DRAWS_PER_BLOCK, -1).contiguous()
        emb_exp = emb.expand(-1, DRAWS_PER_BLOCK, -1).contiguous()
        for blk in range(N_BLOCKS):
            torch.manual_seed(seed_for(row['query_id'], blk))
            o = MODEL.M_decoder.sample(emb_exp, src_bond_exp, src_mask_exp, TEMP)
            o = {k: v.cpu() for k, v in o.items()}
            for draw in range(DRAWS_PER_BLOCK):
                cand = {'temperature': TEMP, 'block': blk, 'draw': draw, 'smiles': None}
                try:
                    _, s, _ = allh_decoder_explicit((element, mask, o['bond'][draw], o['aroma'][draw], o['charge'][draw], None))
                    cand['smiles'] = s
                except (ValueError, RuntimeError) as exc:
                    cand['decode_error'] = type(exc).__name__ + ':' + str(exc)[:120]
                r['candidates'].append(cand)
    r.update(attempted_draws=TOTAL_DRAWS, n_atoms=int(b['element'].shape[1]))
    return r


def infer_shard(task):
    split, part, rows, out_dir = task
    dest = Path(out_dir) / 'results' / split / f'part_{part:05d}.jsonl.gz'
    if dest.exists():
        with gzip.open(dest, 'rt') as f:
            old = [json.loads(l) for l in f]
        if [r['query_id'] for r in old] == [r['query_id'] for r in rows]:
            return split, len(rows), True
    tmp = Path(str(dest) + '.partial')
    with gzip.open(tmp, 'wt', compresslevel=1) as f:
        for row in rows:
            f.write(json.dumps(generate_one(row), separators=(',', ':')) + '\n')
    tmp.replace(dest)
    return split, len(rows), False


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
    sums_freq = {str(k): collections.Counter() for k in K_VALUES}
    sums_first = {str(k): collections.Counter() for k in K_VALUES}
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
                first_idx = {k: i for i, k in enumerate(order)}
                ranked_freq = sorted(order, key=lambda k: (-counts[k], first_idx[k]))
                ranked_first = order

                statuses[pred['status']] += 1
                lengths[len(order)] += 1
                total_raw += len(pred['candidates'])
                valid_raw += vr
                conserved_raw += cr
                q_count += 1
                n_gold = len(gold)
                n_row_gold = sum(gold.values())
                for k in K_VALUES:
                    for ranked, sums in ((ranked_freq, sums_freq), (ranked_first, sums_first)):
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
        'sums_freq': {k: dict(v) for k, v in sums_freq.items()},
        'sums_first': {k: dict(v) for k, v in sums_first.items()},
    }


def merge_scores(split, seed, part_results, ranking_key):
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
            sums[k].update(r[ranking_key][k])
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
        'temperature': TEMP,
        'draws': TOTAL_DRAWS,
        'decoder': 'allh_decoder_explicit',
        'ranking': 'frequency_desc_tie_first_occurrence' if ranking_key == 'sums_freq' else 'first_occurrence',
        'queries': n,
        'query_status': dict(statuses),
        'below_50_queries': sum(v for k, v in lengths.items() if k < 50),
        'zero_candidate_queries': lengths[0],
        'mean_effective_candidates': sum(k * v for k, v in lengths.items()) / n,
        'raw_candidates': total_raw,
        'valid_raw_candidates': valid_raw,
        'conserved_raw_candidates': conserved_raw,
        'raw_valid_rate': valid_raw / total_raw if total_raw else 0.0,
        'conserved_raw_rate': conserved_raw / total_raw if total_raw else 0.0,
        'metrics': metrics,
    }


def main():
    global TARGETS
    seed = int(sys.argv[1])
    assert seed in (2025, 2026, 2027)
    assert rdBase.rdkitVersion == '2026.03.1', rdBase.rdkitVersion
    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 1
    workers_per_gpu = int(os.environ.get('WORKERS_PER_GPU', '6'))
    score_workers = int(os.environ.get('SCORE_WORKERS', '48'))

    t0 = time.time()
    proto = json.loads((BASE / 'test_protocol.json').read_text())
    ckpt_path = os.environ.get('NERF_CKPT', str(P / 'checkpoints' / f'seed_{seed}' / 'epoch_300.pt'))
    out_dir = Path(os.environ.get('NERF_OUT_DIR', str(OUT_ROOT / f'seed_{seed}')))
    (out_dir / 'results').mkdir(parents=True, exist_ok=True)

    tasks = []
    expected_counts = {}
    for split in SPLITS:
        spec = proto['datasets'][split]
        qs = [json.loads(l) for l in Path(spec['queries_path']).read_text().splitlines()]
        assert len(qs) == spec['queries']
        expected_counts[split] = len(qs)
        (out_dir / 'results' / split).mkdir(exist_ok=True)
        for i in range(0, len(qs), 64):
            tasks.append((split, i // 64, qs[i:i + 64], str(out_dir)))

    n_workers = n_gpus * workers_per_gpu
    print(f'START seed={seed} n_gpus={n_gpus} workers={n_workers} tasks={len(tasks)}', flush=True)

    ctx = multiprocessing.get_context('spawn')
    counter = ctx.Value('i', 0)
    done = collections.Counter()
    t_inf = time.time()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=init_gpu_worker,
        initargs=(ckpt_path, n_gpus, counter),
    ) as pool:
        futs = [pool.submit(infer_shard, t) for t in tasks]
        for idx, f in enumerate(concurrent.futures.as_completed(futs), 1):
            split, cnt, _ = f.result()
            done[split] += cnt
            if idx % 200 == 0 or idx == len(futs):
                print(f'INFER seed={seed} {idx}/{len(futs)} ({time.time()-t_inf:.1f}s) {dict(done)}', flush=True)

    assert dict(done) == expected_counts, (done, expected_counts)
    (out_dir / 'INFERENCE_COMPLETE.json').write_text(json.dumps({
        'success': True, 'seed': seed, 'temperature': TEMP, 'draws': TOTAL_DRAWS,
        'queries': dict(done), 'inference_seconds': round(time.time() - t_inf, 2),
    }, indent=2))
    print(f'INFERENCE_DONE seed={seed} in {time.time()-t_inf:.1f}s', flush=True)

    # Dual CPU scoring on the same node (frequency-ranked & first-occurrence)
    for split in SPLITS:
        ts = time.time()
        TARGETS = load_targets(proto['datasets'][split]['targets_path'])
        shards = sorted((out_dir / 'results' / split).glob('part_*.jsonl.gz'))
        nb = min(score_workers, len(shards))
        batches = [shards[i::nb] for i in range(nb)]
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=nb,
            mp_context=multiprocessing.get_context('fork'),
        ) as pool:
            part_results = list(pool.map(score_shard_batch, batches))
        res_freq = merge_scores(split, seed, part_results, 'sums_freq')
        res_first = merge_scores(split, seed, part_results, 'sums_first')
        (out_dir / f'{split}_metrics_freq.json').write_text(json.dumps(res_freq, indent=2))
        (out_dir / f'{split}_metrics_first.json').write_text(json.dumps(res_first, indent=2))
        print(
            f'SCORED seed={seed} {split} ({time.time()-ts:.1f}s) '
            f'valid={res_freq["raw_valid_rate"]*100:.2f}% cons={res_freq["conserved_raw_rate"]*100:.2f}% '
            f'cand={res_freq["mean_effective_candidates"]:.2f} '
            f'freq Hit@1={res_freq["metrics"]["1"]["Hit"]*100:.2f}% Rec@50={res_freq["metrics"]["50"]["MacroRecall"]*100:.2f}% | '
            f'first Hit@1={res_first["metrics"]["1"]["Hit"]*100:.2f}% Rec@50={res_first["metrics"]["50"]["MacroRecall"]*100:.2f}%',
            flush=True,
        )
        TARGETS = {}

    (out_dir / 'COMPLETE.json').write_text(json.dumps({
        'success': True, 'seed': seed, 'temperature': TEMP, 'draws': TOTAL_DRAWS,
        'total_seconds': round(time.time() - t0, 2),
    }, indent=2))
    print(f'ALL_COMPLETE seed={seed} total={time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
