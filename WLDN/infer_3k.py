#!/usr/bin/env python3
"""Standalone label-isolated 3k inference script for WLDN (Coley et al. Core + Ranker).

Uses the exact production charged.core (make_graph, tf_session, packed_inputs,
predictions), wide_search_impl.ranker.CandidatePool (per_size=100, ncore=16,
budget=1500, lambda_q=1.0), charged.graph.pack_graphs, and charged.medium_rank_graph.BatchedRankDiff
interfaces, directly binding paired Stage-1 Core and Stage-2 Ranker TensorFlow
checkpoints under checkpoints/seed_<SEED>/ with ZERO dependency on training caches,
selection.json, or targets.jsonl.

Usage:
  WLDN_KEEP_H=1 python infer_3k.py --seed 2025 \
    --queries ../data/qmer7_random3k/id_test/queries.jsonl \
    --out ./outputs/id_test_seed2025.jsonl
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("WLDN_KEEP_H", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / "shared"
os.environ.setdefault("COLEY_RUNTIME", str(ROOT))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SHARED))

import numpy as np
from rdkit import Chem, RDLogger

import r_only_adapter as public
from charged import core as core_mod
from charged.edits import parse as wldn_parse
from charged.full_rank_train import TrainingGraph, feed_groups, slice_graphs
from charged.graph import pack_graphs
from charged.medium_rank_graph import BatchedRankDiff

RDLogger.DisableLog("rdApp.*")

SEED_CKPTS = {
    2025: {
        "core": ROOT / "checkpoints/seed_2025/core/model-373048",
        "ranker": ROOT / "checkpoints/seed_2025/ranker/model",
    },
    2026: {
        "core": ROOT / "checkpoints/seed_2026/core/model-438880",
        "ranker": ROOT / "checkpoints/seed_2026/ranker/model",
    },
    2027: {
        "core": ROOT / "checkpoints/seed_2027/core/model-526656",
        "ranker": ROOT / "checkpoints/seed_2027/ranker/model",
    },
}

_POOL_CLS = None


def _pool_worker_init():
    global _POOL_CLS
    os.environ["WLDN_KEEP_H"] = "1"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    RDLogger.DisableLog("rdApp.*")
    from wide_search_impl.ranker import CandidatePool
    _POOL_CLS = CandidatePool


def _pack_for_ranker(rmol, items):
    """Pack [rmol] + candidate mols into the exact 6-tuple expected by feed_groups/slice_graphs."""
    mols = [rmol] + [c.mol for c in items]
    atom, bond, atom_nb, bond_nb, degree = pack_graphs(mols)
    neighbor = atom_nb[:, :, :, 1].astype(np.int32)
    edge = bond_nb[:, :, :, 1].astype(np.int32)
    prior = np.array([c.prior for c in items], dtype=np.float32)
    assert len(prior) == len(items) == atom.shape[0] - 1
    return (atom, bond, neighbor, edge, degree, prior)


def _canonical_identity(mol):
    m = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m)
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    s = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True, allHsExplicit=True)
    m = public.parse(s)
    Chem.SanitizeMol(m)
    m = Chem.AddHs(m)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True, allHsExplicit=True)


def _build_eval_pool_task(args_tuple):
    qid, r_mapped, ids, orders, bond_logits, charge_logits, budget = args_tuple
    if _POOL_CLS is None:
        _pool_worker_init()
    rec = core_mod.Record(r_mapped, r_mapped, ids, orders, (), symmetry="canonical")
    pred = next(core_mod.predictions([rec], (bond_logits[None, ...], charge_logits[None, ...])))
    pool = _POOL_CLS(pred, budget, 1.0)
    assert (pool.native_stats["b_retained_per_size"], pool.native_stats["ncore"]) == (100, 16)
    items = list(pool.candidates)
    rmol = wldn_parse(r_mapped)
    arrays = _pack_for_ranker(rmol, items) if items else None
    products = []
    for c in items:
        try:
            products.append(_canonical_identity(c.mol))
        except Exception:
            products.append(c.product)
    return qid, products, arrays


def add_dense_maps(r_smiles: str) -> str:
    pub = public.build_query_input(r_smiles)
    m = public.parse(pub["smiles"])
    for i, a in enumerate(m.GetAtoms(), 1):
        a.SetAtomMapNum(i)
    return Chem.MolToSmiles(m, canonical=False, isomericSmiles=True, allHsExplicit=True)


def run_core_inference(tf, core_ckpt: Path, seed: int, records: list, batch_size: int = 64):
    """Run Stage-1 Core inference using exact charged.core.make_graph + packed_inputs."""
    out = []
    with tf.Graph().as_default():
        graph = core_mod.make_graph(300, 3, seed, training=False, symmetry="canonical")
        saver = tf.train.Saver()
        with core_mod.tf_session(tf) as sess:
            saver.restore(sess, str(core_ckpt))
            for i in range(0, len(records), batch_size):
                chunk = records[i : i + batch_size]
                feed = dict(zip(graph["inputs"], core_mod.packed_inputs(chunk)))
                b_logits, q_logits = sess.run(graph["logits"], feed)
                for j, rec in enumerate(chunk):
                    n = len(rec.ids)
                    out.append((b_logits[j, :n, :n].astype(np.float32), q_logits[j, :n].astype(np.float32)))
    return out


def stream_rank_and_write(
    tf,
    ranker_ckpt: Path,
    seed: int,
    tasks: list,
    out_path: Path,
    workers: int = 1,
    chunk_size: int = 32,
    atom_limit: int = 24000,
):
    """Build candidate pools, score with Stage-2 Ranker, and stream JSONL in bounded-memory chunks."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tf.Graph().as_default():
        tf.set_random_seed(seed)
        model = BatchedRankDiff(tf, 500, 3, 1e-4)
        variables = tf.trainable_variables()
        saver = tf.train.Saver(var_list={v.op.name: v for v in variables})
        with core_mod.tf_session(tf) as sess, out_path.open("w", encoding="utf-8") as fout:
            saver.restore(sess, str(ranker_ckpt))
            ex = ProcessPoolExecutor(max_workers=workers, initializer=_pool_worker_init) if workers > 1 else None
            try:
                if ex is None:
                    _pool_worker_init()
                for start_idx in range(0, len(tasks), max(1, chunk_size)):
                    chunk_tasks = tasks[start_idx : start_idx + max(1, chunk_size)]
                    if ex is None:
                        built = [_build_eval_pool_task(t) for t in chunk_tasks]
                    else:
                        built = list(ex.map(_build_eval_pool_task, chunk_tasks, chunksize=2))
                    for qid, prods, arrays in built:
                        n_cand = len(prods)
                        if arrays is None or n_cand == 0:
                            sc = np.array([], dtype=np.float32)
                        else:
                            spans = TrainingGraph.spans(arrays, atom_limit)
                            parts = []
                            for start, end in spans:
                                feed = feed_groups(model, [slice_graphs(arrays, start, end)])
                                parts.append(sess.run(model.score, feed))
                            sc = np.concatenate(parts)
                            assert len(sc) == n_cand, f"Score count mismatch for {qid}: {len(sc)} != {n_cand}"
                        order = np.argsort(-sc, kind="mergesort") if len(sc) else []
                        cands = [{"smiles": prods[i], "score": float(sc[i])} for i in order]
                        fout.write(json.dumps({"query_id": qid, "status": "ok", "candidates": cands}) + "\n")
                    fout.flush()
                    del built
            finally:
                if ex is not None:
                    ex.shutdown(wait=True)


def main():
    ap = argparse.ArgumentParser(description="Standalone R-only two-stage inference for WLDN (Coley et al.).")
    ap.add_argument("--seed", type=int, choices=[2025, 2026, 2027], default=2025)
    ap.add_argument("--core-ckpt", type=Path, default=None, help="Override Stage-1 Core TF checkpoint prefix")
    ap.add_argument("--ranker-ckpt", type=Path, default=None, help="Override Stage-2 Ranker TF checkpoint prefix")
    ap.add_argument("--queries", type=Path, required=True, help="Path to queries.jsonl (R-only)")
    ap.add_argument("--out", type=Path, required=True, help="Output predictions.jsonl")
    ap.add_argument("--budget", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=1, help="1=serial (spawn-safe); >1=multiprocessing pool")
    ap.add_argument("--rank-chunk-size", type=int, default=32, help="Queries materialized per chunk before freeing arrays")
    ap.add_argument("--atom-limit", type=int, default=24000)
    ap.add_argument("--limit", type=int, default=0, help="Optional max queries for quick smoke tests")
    args = ap.parse_args()

    core_ckpt = args.core_ckpt or SEED_CKPTS[args.seed]["core"]
    ranker_ckpt = args.ranker_ckpt or SEED_CKPTS[args.seed]["ranker"]
    if not Path(str(core_ckpt) + ".index").is_file():
        raise FileNotFoundError(f"Core checkpoint not found: {core_ckpt}.index")
    if not Path(str(ranker_ckpt) + ".index").is_file():
        raise FileNotFoundError(f"Ranker checkpoint not found: {ranker_ckpt}.index")

    import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()

    rows = [json.loads(l) for l in args.queries.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]
    for r in rows:
        if "targets" in r or "P_smiles" in r:
            raise ValueError("Refusing input containing ground-truth target fields; pass queries.jsonl only.")

    t0 = time.time()
    prepared = []
    for r in rows:
        qid = str(r["query_id"])
        rm_mapped = add_dense_maps(r["R_smiles"])
        rec = core_mod.prepare(rm_mapped, symmetry="canonical")
        prepared.append({"query_id": qid, "R_mapped": rm_mapped, "record": rec})

    logits = run_core_inference(tf, core_ckpt, args.seed, [p["record"] for p in prepared])

    tasks = [
        (p["query_id"], p["R_mapped"], p["record"].ids, p["record"].orders, b, q, args.budget)
        for p, (b, q) in zip(prepared, logits)
    ]
    del logits, prepared
    stream_rank_and_write(
        tf,
        ranker_ckpt,
        args.seed,
        tasks,
        args.out,
        workers=args.workers,
        chunk_size=args.rank_chunk_size,
        atom_limit=args.atom_limit,
    )

    print(f"[WLDN seed={args.seed}] Wrote {len(tasks)} predictions to {args.out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
