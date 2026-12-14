#!/usr/bin/env python
"""Standalone label-isolated 3k beam-128 inference for MolecularTransformer (OpenNMT-py 0.4.1, Python 3.5 compatible).

Hooks TranslationBuilder.from_batch identically to qmer7_scripts/eval/infer.py to
record exact EOS termination (ended_with_eos) and finite score, filtering out
unfinished sequences identically to qmer7_scripts/eval/score.py.

Zero RDKit dependency in the neural environment. Score output in the RDKit 2026.03.1
chemistry environment via:
  python ../shared/evaluate_predictions.py --targets <targets.jsonl> --predictions <out.jsonl>

Usage (inside origin_mt_py35 neural environment):
  python infer_3k.py --seed 2025 \
    --queries ../data/qmer7_random3k/id_test/queries.jsonl \
    --out ./outputs/id_test_seed2025.jsonl
"""
from __future__ import print_function
import argparse
import json
import math
import os
import re
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import onmt.opts
from onmt.inputters import EOS_WORD
from onmt.translate.translation import TranslationBuilder
from onmt.translate.translator import build_translator

SMILES_PAT = re.compile(
    r'(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])'
)

SEED_CKPTS = {
    2025: os.path.join(ROOT, "checkpoints", "seed_2025", "best.pt"),
    2026: os.path.join(ROOT, "checkpoints", "seed_2026", "best.pt"),
    2027: os.path.join(ROOT, "checkpoints", "seed_2027", "best.pt"),
}


def tokenize(smi):
    toks = SMILES_PAT.findall(smi)
    if "".join(toks) != smi:
        raise ValueError("Tokenization mismatch for SMILES: %s" % smi)
    return " ".join(toks)


def main():
    ap = argparse.ArgumentParser(description="Standalone R-only beam inference for MolecularTransformer.")
    ap.add_argument("--seed", type=int, choices=[2025, 2026, 2027], default=2025)
    ap.add_argument("--checkpoint", type=str, default=None, help="Override checkpoint .pt path")
    ap.add_argument("--queries", type=str, required=True, help="Path to queries.jsonl (R-only)")
    ap.add_argument("--out", type=str, required=True, help="Output predictions.jsonl")
    ap.add_argument("--beam-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=200)
    ap.add_argument("--gpu", type=int, default=0, help="GPU index (-1 for CPU)")
    ap.add_argument("--limit", type=int, default=0, help="Optional max queries for quick smoke tests")
    args = ap.parse_args()

    ckpt_path = args.checkpoint if args.checkpoint else SEED_CKPTS[args.seed]
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError("Checkpoint not found: %s" % ckpt_path)

    rows = []
    with open(args.queries, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if args.limit > 0:
        rows = rows[: args.limit]
    for r in rows:
        if "targets" in r or "P_smiles" in r:
            raise ValueError("Refusing input containing ground-truth target fields; pass queries.jsonl only.")

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    t0 = time.time()
    tmp_dir = tempfile.mkdtemp(prefix="mt_infer3k_")
    src_path = os.path.join(tmp_dir, "src.txt")
    pred_path = os.path.join(tmp_dir, "pred.txt")

    original_from_batch = TranslationBuilder.from_batch
    captured = {}

    try:
        with open(src_path, "w") as fs:
            for r in rows:
                fs.write(tokenize(r["R_smiles"]) + "\n")

        p = argparse.ArgumentParser()
        onmt.opts.translate_opts(p)
        cli = [
            "-model", ckpt_path,
            "-src", src_path,
            "-output", pred_path,
            "-beam_size", str(args.beam_size),
            "-n_best", str(args.beam_size),
            "-batch_size", str(args.batch_size),
            "-max_length", str(args.max_length),
            "-replace_unk",
            "-fast",
        ]
        if args.gpu >= 0 and torch.cuda.is_available():
            cli.extend(["-gpu", str(args.gpu)])
        opt = p.parse_args(cli)

        translator = build_translator(opt, report_score=False)

        def observe(self, b):
            result = original_from_batch(self, b)
            positions = {int(q): i for i, q in enumerate(b["batch"].indices.tolist())}
            eos_id = self.fields["tgt"].vocab.stoi[EOS_WORD]
            for q, tr in zip(sorted(positions), result):
                pos = positions[q]
                cands = []
                for j, tokens in enumerate(tr.pred_sents):
                    ids = [int(x) for x in b["predictions"][pos][j]]
                    sc = float(b["scores"][pos][j])
                    ended = bool(ids and ids[-1] == eos_id)
                    if ended and math.isfinite(sc):
                        cands.append({"smiles": "".join(tokens), "score": sc})
                captured[q] = {"raw_budget": len(tr.pred_sents), "candidates": cands}
            return result

        TranslationBuilder.from_batch = observe
        translator.translate(
            src_path=src_path,
            tgt_path=None,
            src_dir="",
            batch_size=args.batch_size,
            attn_debug=False,
        )
        assert len(captured) == len(rows), "Prediction count mismatch"

        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir and not os.path.isdir(out_dir):
            os.makedirs(out_dir)

        with open(args.out, "w") as fout:
            for idx, r in enumerate(rows):
                item = captured[idx]
                rec = {
                    "query_id": str(r["query_id"]),
                    "status": "ok",
                    "raw_budget": item["raw_budget"],
                    "candidates": item["candidates"],
                }
                fout.write(json.dumps(rec) + "\n")
    finally:
        TranslationBuilder.from_batch = original_from_batch
        for fn in (src_path, pred_path):
            if os.path.isfile(fn):
                os.remove(fn)
        if os.path.isdir(tmp_dir):
            os.rmdir(tmp_dir)

    print("[MolecularTransformer seed=%d] Wrote %d predictions to %s in %.1fs" % (
        args.seed, len(rows), args.out, time.time() - t0
    ))


if __name__ == "__main__":
    main()
