#!/usr/bin/env python3
"""Standalone label-isolated 3k inference script for Graph2SMILES (beam-128).

Matches official QMER-7 evaluation protocol:
- Always binds local checkpoints/vocab_smiles.txt (overriding any training-time
  vocab path stored inside the checkpoint) and verifies vocab_sha256.
- Strictly rejects OOV source queries (emits status="unsupported_oov_source" with
  candidates=[] so all queries stay in the full denominator, matching benchmark_binarize.py).
- Applies the exact official benchmark_score.py candidate filter:
  ended_with_eos == True, valid_token_ids == True, and finite numeric score.

Usage:
  python infer_3k.py --seed 2025 \
    --queries ../data/qmer7_random3k/id_test/queries.jsonl \
    --out ./outputs/id_test_seed2025.jsonl
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import preprocess
from benchmark_io import sha256, tokens
from utils.data_utils import load_vocab

SEED_CKPTS = {
    2025: ROOT / "checkpoints/seed_2025/model.185000_147.pt",
    2026: ROOT / "checkpoints/seed_2026/model.171250_136.pt",
    2027: ROOT / "checkpoints/seed_2027/model.182500_145.pt",
}


def main():
    ap = argparse.ArgumentParser(description="Standalone R-only beam inference for Graph2SMILES.")
    ap.add_argument("--seed", type=int, choices=[2025, 2026, 2027], default=2025)
    ap.add_argument("--checkpoint", type=Path, default=None, help="Override checkpoint path")
    ap.add_argument("--vocab-file", type=Path, default=ROOT / "checkpoints/vocab_smiles.txt")
    ap.add_argument("--queries", type=Path, required=True, help="Path to queries.jsonl (R-only)")
    ap.add_argument("--out", type=Path, required=True, help="Output predictions.jsonl")
    ap.add_argument("--beam-size", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=1, help="1=serial (spawn-safe); >1=multiprocessing pool")
    ap.add_argument("--limit", type=int, default=0, help="Optional max queries for quick smoke tests")
    args = ap.parse_args()

    ckpt_path = args.checkpoint or SEED_CKPTS[args.seed]
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not args.vocab_file.is_file():
        raise FileNotFoundError(f"Vocabulary file not found: {args.vocab_file}")

    rows = [json.loads(l) for l in args.queries.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]
    for r in rows:
        if "targets" in r or "P_smiles" in r:
            raise ValueError("Refusing input containing ground-truth target fields; pass queries.jsonl only.")

    vocab = load_vocab(str(args.vocab_file))
    t0 = time.time()

    encodable = []
    unsupported_by_qid = {}
    for r in rows:
        qid = str(r["query_id"])
        seq = tokens(r["R_smiles"])
        if any(t not in vocab for t in seq):
            unsupported_by_qid[qid] = "unsupported_oov_source"
        elif len(seq) + 1 > args.max_len:
            unsupported_by_qid[qid] = "unsupported_overlength"
        else:
            encodable.append((qid, r["R_smiles"], seq))

    preds_by_qid = {}
    if encodable:
        with tempfile.TemporaryDirectory(prefix="g2s_infer3k_") as tmpdir:
            tmp = Path(tmpdir)
            src_txt = tmp / "src.txt"
            dummy_txt = tmp / "dummy.txt"
            manifest_jsonl = tmp / "encoded_queries.jsonl"
            with src_txt.open("w") as fs, dummy_txt.open("w") as ft, manifest_jsonl.open("w") as fm:
                for qid, r_smi, seq in encodable:
                    fs.write(" ".join(seq) + "\n")
                    ft.write("\n")
                    fm.write(json.dumps({"query_id": qid, "R": r_smi}) + "\n")

            preprocess.G_vocab = vocab
            preprocess.binarize_g2s(
                str(src_txt),
                str(dummy_txt),
                "queries",
                str(tmp),
                args.max_len,
                1,
                args.workers,
                allow_dummy_target=True,
            )
            npz_path = tmp / "queries.npz"
            (tmp / "queries.npz.manifest.json").write_text(
                json.dumps(
                    {
                        "role": "R_only_queries",
                        "npz_sha256": sha256(str(npz_path)),
                        "vocab_sha256": sha256(str(args.vocab_file)),
                        "query_manifest_sha256": sha256(str(manifest_jsonl)),
                        "export_manifest_sha256": None,
                    },
                    indent=2,
                )
                + "\n"
            )

            raw_txt = tmp / "pred.txt"
            cmd = [
                sys.executable,
                str(ROOT / "predict.py"),
                "--do_predict",
                "--model", "g2s_series_rel",
                "--task", "reaction_prediction",
                "--load_from", str(ckpt_path),
                "--vocab_file", str(args.vocab_file),
                "--test_bin", str(npz_path),
                "--query_manifest", str(manifest_jsonl),
                "--result_file", str(raw_txt),
                "--batch_type", "tokens",
                "--predict_batch_size", str(args.batch_size),
                "--beam_size", str(args.beam_size),
                "--n_best", str(args.beam_size),
                "--temperature", "1",
                "--predict_max_len", str(args.max_len),
            ]
            subprocess.run(cmd, check=True, cwd=str(ROOT))

            raw_jsonl = Path(str(raw_txt) + ".jsonl")
            with raw_jsonl.open("r", encoding="utf-8") as fin:
                for line in fin:
                    rec = json.loads(line)
                    qid = str(rec["query_id"])
                    cands = []
                    for c in rec.get("candidates", []):
                        sc = c.get("score")
                        if not isinstance(sc, (int, float)) or not math.isfinite(sc):
                            continue
                        if not c.get("ended_with_eos", False):
                            continue
                        if not c.get("valid_token_ids", True):
                            continue
                        smi = c.get("raw_smiles") or c.get("tokenized_smiles", "").replace(" ", "")
                        cands.append({"smiles": smi, "score": float(sc)})
                    preds_by_qid[qid] = {
                        "query_id": qid,
                        "status": rec.get("status", "ok"),
                        "raw_budget": len(rec.get("candidates", [])),
                        "candidates": cands,
                    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fout:
        for r in rows:
            qid = str(r["query_id"])
            if qid in unsupported_by_qid:
                fout.write(json.dumps({"query_id": qid, "status": unsupported_by_qid[qid], "candidates": []}) + "\n")
            else:
                fout.write(json.dumps(preds_by_qid[qid]) + "\n")

    print(
        f"[Graph2SMILES seed={args.seed}] Wrote {len(rows)} predictions "
        f"(encodable={len(encodable)}, unsupported={len(unsupported_by_qid)}) "
        f"to {args.out} in {time.time()-t0:.1f}s"
    )


if __name__ == "__main__":
    main()
