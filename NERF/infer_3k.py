#!/usr/bin/env python3
"""Standalone label-isolated 3k inference script for NERF-allH (T=0.7 x 128 draws, frequency-ranked).

Preserves the exact deterministic per-query seed schedule sha256(f"2019|{query_id}|{block}")
across 4 blocks x 32 draws = 128 draws and decodes via allh_decoder_explicit.

Usage:
  python infer_3k.py --seed 2025 \
    --queries ../data/qmer7_random3k/id_test/queries.jsonl \
    --out ./outputs/id_test_seed2025.jsonl
"""
import argparse
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parent
QMER_SCRIPTS = ROOT / "qmer7_scripts"
sys.path.insert(0, str(QMER_SCRIPTS))
sys.path.insert(0, str(QMER_SCRIPTS / "test"))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from rdkit import Chem, RDLogger

from allh_decoder_explicit import allh_decoder_explicit
from audit import common, encode_status, mol, side_features
from config import parser
from dataset import TransformerDataset
from model import MoleculeVAE

RDLogger.DisableLog("rdApp.*")

SEED_CKPTS = {
    2025: ROOT / "checkpoints/seed_2025/epoch_300.pt",
    2026: ROOT / "checkpoints/seed_2026/epoch_300.pt",
    2027: ROOT / "checkpoints/seed_2027/epoch_300.pt",
}


def canonical_identity(m):
    x = Chem.Mol(m)
    Chem.RemoveStereochemistry(x)
    for atom in x.GetAtoms():
        atom.SetAtomMapNum(0)
    s = Chem.MolToSmiles(x, canonical=True, isomericSmiles=True, allHsExplicit=True)
    x = mol(s)
    Chem.SanitizeMol(x)
    x = Chem.AddHs(x)
    return Chem.MolToSmiles(x, canonical=True, isomericSmiles=True, allHsExplicit=True)


def source_only_feature(r_smiles: str):
    pub = common.build_query_input(r_smiles)
    m = mol(pub["smiles"])
    for i, a in enumerate(m.GetAtoms(), 1):
        a.SetAtomMapNum(i)
    f = side_features(m)
    status = encode_status(f)
    if status != "ok":
        return None, status
    out = {"element": f["element"], "reactant": np.ones(len(f["element"]), dtype=np.int32)}
    out.update({"src_" + k: f[k] for k in ["bond", "aroma", "charge", "mask", "segment"]})
    return out, "ok"


def seed_for(qid: str, block: int, sampling_seed: int = 2019) -> int:
    return int(hashlib.sha256(f"{sampling_seed}|{qid}|{block}".encode()).hexdigest()[:15], 16)


def main():
    ap = argparse.ArgumentParser(description="Standalone R-only T=0.7 inference for NERF-allH.")
    ap.add_argument("--seed", type=int, choices=[2025, 2026, 2027], default=2025)
    ap.add_argument("--checkpoint", type=Path, default=None, help="Override checkpoint path")
    ap.add_argument("--queries", type=Path, required=True, help="Path to queries.jsonl (R-only)")
    ap.add_argument("--out", type=Path, required=True, help="Output predictions.jsonl")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--draws-per-block", type=int, default=32)
    ap.add_argument("--sampling-seed", type=int, default=2019)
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

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    margs = parser.parse_args(["--vae", "--dim", "256", "--depth", "6", "--seed", str(args.seed)])
    margs.local_rank = str(device)
    margs.beta = 0.1
    model = MoleculeVAE(margs, 100, 256, 6).to(device)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"], strict=True)
    del saved
    model.eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with args.out.open("w", encoding="utf-8") as fout, torch.no_grad():
        for idx, row in enumerate(rows):
            qid = str(row["query_id"])
            feat, status = source_only_feature(row["R_smiles"])
            if feat is None:
                fout.write(json.dumps({"query_id": qid, "status": f"unsupported:{status}", "candidates": []}) + "\n")
                continue

            item = TransformerDataset(False, [{k: np.array(v, copy=True) for k, v in feat.items()}])[0]
            batch_items = [item] * args.draws_per_block
            batch = {k: v.to(device) for k, v in TransformerDataset.collate_fn(batch_items).items()}

            counts = collections.Counter()
            first_seen = {}
            draw_idx = 0
            for block in range(args.blocks):
                s = seed_for(qid, block, args.sampling_seed)
                torch.manual_seed(s)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(s)
                out = model("sample", batch, args.temperature)
                elem = batch["element"].detach().cpu()
                mask = batch["src_mask"].detach().cpu()
                bond = out["bond"].detach().cpu()
                aroma = out["aroma"].detach().cpu()
                charge = out["charge"].detach().cpu()
                for j in range(args.draws_per_block):
                    try:
                        _, smi, _ = allh_decoder_explicit((elem[j], mask[j], bond[j], aroma[j], charge[j], None))
                        if smi:
                            m = mol(smi)
                            if m.GetNumAtoms() > 0:
                                key = canonical_identity(m)
                                counts[key] += 1
                                if key not in first_seen:
                                    first_seen[key] = draw_idx
                    except Exception:
                        pass
                    draw_idx += 1

            ranked = sorted(counts.keys(), key=lambda k: (-counts[k], first_seen[k]))
            cands = [{"smiles": k, "count": counts[k]} for k in ranked]
            fout.write(json.dumps({"query_id": qid, "status": "ok", "candidates": cands}) + "\n")

    print(f"[NERF seed={args.seed}] Wrote {len(rows)} predictions to {args.out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
