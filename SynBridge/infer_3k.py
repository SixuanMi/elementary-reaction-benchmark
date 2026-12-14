#!/usr/bin/env python3
"""Standalone label-isolated 3k inference script for SynBridge (forward, 128 draws x 100 steps).

Covers every query from index 0 (no historical first-100 skip) strictly from R_smiles,
decodes with explicit-H NoImplicit qmer.decode, and ranks valid unique products by
descending draw frequency.

Usage:
  python infer_3k.py --seed 2025 \
    --queries ../data/qmer7_random3k/id_test/queries.jsonl \
    --out ./outputs/id_test_seed2025.jsonl
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "qmer7_scripts/integration_v1"))
sys.path.insert(0, str(ROOT))

import torch
from omegaconf import OmegaConf
from rdkit import Chem, RDLogger

import qmer
import r_only_adapter as public
from synflow.data.collate import collate_1d_features, collate_padding_masks, collate_tokens
from synflow.models.diffusion import get_vae_diffusion

RDLogger.DisableLog("rdApp.*")

SEED_CKPTS = {
    2025: ROOT / "checkpoints/seed_2025/best_val_loss.pt",
    2026: ROOT / "checkpoints/seed_2026/best_val_loss.pt",
    2027: ROOT / "checkpoints/seed_2027/best_val_loss.pt",
}


def batch_compact(rows):
    max_n = max(len(r["elements"]) for r in rows)
    result = {}
    for k in rows[0]:
        pad = (
            collate_padding_masks
            if k.endswith("masks")
            else collate_1d_features
            if k.endswith("bonds")
            else collate_tokens
        )
        result[k] = pad([r[k] for r in rows], max_n)
    return result


def canonical_identity(m):
    x = Chem.Mol(m)
    Chem.RemoveStereochemistry(x)
    for atom in x.GetAtoms():
        atom.SetAtomMapNum(0)
    s = Chem.MolToSmiles(x, canonical=True, isomericSmiles=True, allHsExplicit=True)
    x = public.parse(s)
    Chem.SanitizeMol(x)
    x = Chem.AddHs(x)
    return Chem.MolToSmiles(x, canonical=True, isomericSmiles=True, allHsExplicit=True)


def main():
    ap = argparse.ArgumentParser(description="Standalone R-only forward inference for SynBridge.")
    ap.add_argument("--seed", type=int, choices=[2025, 2026, 2027], default=2025)
    ap.add_argument("--checkpoint", type=Path, default=None, help="Override checkpoint path")
    ap.add_argument("--queries", type=Path, required=True, help="Path to queries.jsonl (R-only)")
    ap.add_argument("--out", type=Path, required=True, help="Output predictions.jsonl")
    ap.add_argument("--draws", type=int, default=128)
    ap.add_argument("--sample-steps", type=int, default=100)
    ap.add_argument("--base-seed", type=int, default=42)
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = OmegaConf.create(state["identity"]["config"])
    model = get_vae_diffusion(cfg.model).to(device).eval()
    model.load_state_dict(state["model"], strict=True)
    del state

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with args.out.open("w", encoding="utf-8") as fout, torch.inference_mode():
        for idx, row in enumerate(rows):
            qid = str(row["query_id"])
            rec = {"query_id": qid, "status": "ok", "candidates": []}
            try:
                src_item = qmer.source(row["R_smiles"])
                data = {k: v.to(device) for k, v in batch_compact([src_item] * args.draws).items()}
                assert not any(k.startswith("product_") for k in data)
                s = args.base_seed + idx
                torch.random.default_generator.manual_seed(s)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed(s)
                pred = model.sample(data, sample_steps=args.sample_steps, mode="forward")
                fields = [pred[k].cpu() for k in ("elements", "masks", "bonds", "aromas", "charges")]
                draws = [qmer.decode(*vals) for vals in zip(*fields, strict=True)]
                counts = collections.Counter()
                for smi in draws:
                    if not smi:
                        continue
                    try:
                        m = public.parse(smi)
                        if m.GetNumAtoms() > 0:
                            counts[canonical_identity(m)] += 1
                    except Exception:
                        continue
                rec["candidates"] = [{"smiles": k, "count": c} for k, c in counts.most_common()]
            except Exception as exc:
                rec.update(status="unsupported_input", error=f"{type(exc).__name__}: {exc}")
            fout.write(json.dumps(rec) + "\n")

    print(f"[SynBridge seed={args.seed}] Wrote {len(rows)} predictions to {args.out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
