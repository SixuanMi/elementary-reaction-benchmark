#!/usr/bin/env python3
"""Standalone label-isolated 3k inference script for FlowER (R-only, 128 draws/query).

Usage:
  python infer_3k.py --seed 2025 \
    --queries ../data/qmer7_random3k/id_test/queries.jsonl \
    --out ./outputs/id_test_seed2025.jsonl
"""
import argparse
import ast
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

os.environ.update(
    EMB_DIM="256",
    RBF_HIGH="18",
    RBF_GAP=".1",
    SIGMA=".15",
    FLOWER_QUANTUM="0",
    FLOWER_QUANTUM_CACHE="",
    SCALE="1",
    NUM_WORKERS="0",
    TEST_BATCH_SIZE="1024",
    NUM_GPUS_PER_NODE="1",
    NUM_NODES="1",
)

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / "shared"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SHARED))

import numpy as np
import rdkit
import torch
from rdkit import Chem, RDLogger

import r_only_adapter as public
from eval_multiGPU import get_predictions
from model.attn_encoder import AttnEncoderXL
from model.flow_matching import ConditionalFlowMatcher
from settings import Args
from train import init_loader
from utils.data_utils import ReactionDataset

RDLogger.DisableLog("rdApp.*")

SEED_CKPTS = {
    2025: ROOT / "checkpoints/seed_2025/model.1485000_98.pt",
    2026: ROOT / "checkpoints/seed_2026/model.1485000_98.pt",
    2027: ROOT / "checkpoints/seed_2027/model.1470000_97.pt",
}


def canonical_identity(mol):
    m = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m)
    for atom in m.GetAtoms():
        atom.SetAtomMapNum(0)
    s = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True, allHsExplicit=True)
    m = public.parse(s)
    Chem.SanitizeMol(m)
    m = Chem.AddHs(m)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True, allHsExplicit=True)


def main():
    ap = argparse.ArgumentParser(description="Standalone R-only inference for FlowER.")
    ap.add_argument("--seed", type=int, choices=[2025, 2026, 2027], default=2025)
    ap.add_argument("--checkpoint", type=Path, default=None, help="Override checkpoint path")
    ap.add_argument("--queries", type=Path, required=True, help="Path to queries.jsonl (R-only)")
    ap.add_argument("--out", type=Path, required=True, help="Output predictions.jsonl")
    ap.add_argument("--sample-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--gen-seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=0, help="Optional max queries for quick smoke tests")
    args = ap.parse_args()

    ckpt_path = args.checkpoint or SEED_CKPTS[args.seed]
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    rows = [json.loads(l) for l in args.queries.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]
    for r in rows:
        if "targets" in r or "P_smiles" in r:
            raise ValueError("Refusing input containing ground-truth target fields; pass queries.jsonl only.")

    lines, qids = [], []
    for r in rows:
        qid = str(r["query_id"])
        pub = public.build_query_input(r["R_smiles"])
        m = public.parse(pub["smiles"])
        for i, a in enumerate(m.GetAtoms(), 1):
            a.SetAtomMapNum(i)
        r_book = Chem.MolToSmiles(m, canonical=False, isomericSmiles=True, allHsExplicit=True)
        lines.append(f"{r_book}>>{r_book}|{qid}")
        qids.append(qid)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Args.device = device
    Args.local_rank = -1
    Args.sample_size = args.sample_size
    Args.test_batch_size = args.batch_size
    Args.quantum_enabled = False

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert not state.get("quantum_enabled", False), "Expected R-only checkpoint"
    model = AttnEncoderXL(Args)
    model.load_state_dict({k.replace("module.", ""): v for k, v in state["state_dict"].items()}, strict=True)
    model = model.to(device).eval()
    flow = ConditionalFlowMatcher(Args)

    torch.manual_seed(args.gen_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.gen_seed)
    np.random.seed(args.gen_seed)
    random.seed(args.gen_seed)

    ds = ReactionDataset(Args, lines, parallel=False)
    loader = init_loader(Args, ds, args.batch_size, shuffle=False, use_sort=False)

    class OrderedLoader:
        def __iter__(self):
            pos = 0
            for b in loader:
                ids = b.src_data_indices.tolist()
                assert ids == list(range(pos, pos + len(ids)))
                pos += len(ids)
                yield b
            assert pos == len(lines)

    t0 = time.time()
    raw_lines = []
    with tempfile.NamedTemporaryFile("w+", suffix=".txt", delete=True) as tmp:
        class Writer:
            count = 0
            def write(self, line):
                tmp.write(line)
                self.count += 1
            def flush(self):
                tmp.flush()
        w = Writer()
        with torch.no_grad():
            get_predictions(Args, model, flow, OrderedLoader(), write_o=w)
        assert w.count == len(lines)
        tmp.flush()
        tmp.seek(0)
        raw_lines = tmp.read().splitlines()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fout:
        for qid, line in zip(qids, raw_lines):
            vals = line.split("|")
            counts = ast.literal_eval(vals[0])
            preds = ast.literal_eval(vals[2])
            merged = {}
            for smi, cnt, conserved in preds:
                if not conserved or cnt <= 0:
                    continue
                try:
                    key = canonical_identity(public.parse(smi))
                except Exception:
                    continue
                merged[key] = merged.get(key, 0) + cnt
            ranked = sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))
            cands = [{"smiles": k, "count": c} for k, c in ranked]
            fout.write(json.dumps({
                "query_id": qid,
                "status": "ok",
                "raw_draws": int(sum(counts)),
                "valid_conserved_draws": int(counts[0] + counts[1]),
                "candidates": cands,
            }) + "\n")

    print(f"[FlowER seed={args.seed}] Wrote {len(qids)} predictions to {args.out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
