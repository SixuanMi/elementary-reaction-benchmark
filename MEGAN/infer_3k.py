#!/usr/bin/env python3
"""Standalone label-isolated 3k inference script for MEGAN (wide_elements, beam-128).

Loads the seed-specific checkpoint + frozen vocabulary under checkpoints/vocab/,
verifies vocabulary SHA-256 hashes, and runs native MEGAN beam search.

Usage:
  python infer_3k.py --seed 2025 \
    --queries ../data/qmer7_random3k/id_test/queries.jsonl \
    --out ./outputs/id_test_seed2025.jsonl
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("PROJECT_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "qmer7_scripts"))

SEED_CKPTS = {
    2025: ROOT / "checkpoints/seed_2025/epoch_0058.pt",
    2026: ROOT / "checkpoints/seed_2026/epoch_0050.pt",
    2027: ROOT / "checkpoints/seed_2027/epoch_0051.pt",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Standalone R-only beam inference for MEGAN.")
    ap.add_argument("--seed", type=int, choices=[2025, 2026, 2027], default=2025)
    ap.add_argument("--checkpoint", type=Path, default=None, help="Override checkpoint path")
    ap.add_argument("--vocab-dir", type=Path, default=ROOT / "checkpoints/vocab")
    ap.add_argument("--queries", type=Path, required=True, help="Path to queries.jsonl (R-only)")
    ap.add_argument("--out", type=Path, required=True, help="Output predictions.jsonl")
    ap.add_argument("--beam-size", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="Optional max queries for quick smoke tests")
    args = ap.parse_args()

    ckpt_path = args.checkpoint or SEED_CKPTS[args.seed]
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    vocab_dir = args.vocab_dir
    manifest = json.loads((vocab_dir / "vocab_sha256.json").read_text(encoding="utf-8"))
    for name, expected_sha in manifest["hashes"].items():
        actual_sha = sha256_file(vocab_dir / name)
        if actual_sha != expected_sha:
            raise ValueError(f"MEGAN vocab hash mismatch for {name}: {actual_sha} != {expected_sha}")

    os.environ["QMER_CACHE_CONFIG"] = str(vocab_dir / "qmer_cache_config.json")

    import gin
    import torch
    from rdkit import RDLogger
    from src.model.beam_search import beam_search
    from src.model.megan import Megan
    from src.model.megan_utils import get_base_action_masks
    from src.qmer.cache import QmerFeaturizer
    from src.qmer.core import StrictCache, check_features, query

    RDLogger.DisableLog("rdApp.*")

    spec = importlib.util.spec_from_file_location("qmer_native_train", ROOT / "bin/train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    gin.parse_config_file(str(vocab_dir / "config.gin"))

    feat = QmerFeaturizer()
    cfg = feat.config
    vocab = feat.get_actions_vocabulary(str(vocab_dir))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Megan(
        n_atom_actions=vocab["n_atom_actions"],
        n_bond_actions=vocab["n_bond_actions"],
        prop2oh=vocab["prop2oh"],
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    del ckpt
    model.eval()

    rows = [json.loads(l) for l in args.queries.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]
    for r in rows:
        if "targets" in r or "P_smiles" in r:
            raise ValueError("Refusing input containing ground-truth target fields; pass queries.jsonl only.")

    cache = StrictCache(vocab["props"], cfg["mode"])
    masks = get_base_action_masks(cfg["max_nodes"], vocab)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with args.out.open("w", encoding="utf-8") as fout, torch.no_grad():
        for idx, row in enumerate(rows):
            qid = str(row["query_id"])
            rec = {"query_id": qid, "status": "ok", "candidates": []}
            try:
                mol, _ = query(row["R_smiles"], cfg["mode"])
                check_features(mol, vocab)
                if mol.GetNumAtoms() + 1 > cfg["max_nodes"]:
                    raise ValueError("input_node_capacity")
                paths = beam_search(
                    [model], [mol], masks, vocab, cache,
                    max_steps=cfg["max_steps"], beam_size=args.beam_size,
                    max_atoms=cfg["max_nodes"] - 1,
                    filter_duplicates=False, filter_incorrect=False,
                )[0]
                rec["candidates"] = [
                    {"smiles": p["final_smi"], "score": float(p["prob"])} for p in paths
                ]
                if not paths:
                    rec["status"] = "no_completed_path"
            except Exception as exc:
                rec.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            fout.write(json.dumps(rec) + "\n")

    print(f"[MEGAN seed={args.seed}] Wrote {len(rows)} predictions to {args.out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
