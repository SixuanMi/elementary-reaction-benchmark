#!/usr/bin/env python3
"""Prepare R-only native FlowER text files (R>>P|R_endpoint_id) and PREPARATION.json from QMER-7 CSV.gz splits.

Usage:
  python scripts/prepare_r_only_text.py \
    --split-dir /path/to/qmer7_splits \
    --output /path/to/prepared_flower_text_data
"""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rdkit
from utils import r_only_adapter as adapter


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-dir", type=Path, required=True, help="Directory with train.csv.gz, val.csv.gz, test.csv.gz")
    ap.add_argument("--output", type=Path, required=True, help="New output directory for native FlowER .txt files")
    ap.add_argument("--limit", type=int, default=0, help="Optional row limit per split (marks smoke=True, ready=False)")
    args = ap.parse_args()

    if rdkit.__version__ != "2026.03.1":
        raise RuntimeError(f"RDKit 2026.03.1 required (found {rdkit.__version__})")

    args.output.mkdir(parents=True, exist_ok=False)
    counts, ids, hashes = {}, {}, {}

    for split in ("train", "val", "test"):
        src = args.split_dir / f"{split}.csv.gz"
        dst = args.output / f"{split}.txt"
        count = 0
        seen = set()
        with gzip.open(src, "rt", encoding="utf-8", newline="") as fin, dst.open("w", encoding="utf-8", newline="") as fout:
            for row in csv.DictReader(fin):
                pub = adapter.build_query_input(row["R_smiles"])
                pair = adapter.align_archived_pair(row["R_smiles"], row["P_smiles"], pub["smiles"])
                rid = str(row["R_endpoint_id"])
                seen.add(rid)
                fout.write(f"{pair['R_bookkeeping_smiles']}>>{pair['P_aligned_smiles']}|{rid}\n")
                count += 1
                if count % 50000 == 0:
                    print(f"[{split}] {count} rows", flush=True)
                if args.limit and count >= args.limit:
                    break
        counts[split] = count
        ids[split] = seen
        hashes[f"{split}.txt"] = sha256_file(dst)
        print(f"[{split}] done: {count} rows ({len(seen)} unique R)", flush=True)

    if ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"]:
        raise AssertionError("Detected overlapping R_endpoint_id across train/val/test splits")

    meta = {
        "mode": "r_only",
        "rdkit_version": rdkit.__version__,
        "smoke": bool(args.limit),
        "ready": not bool(args.limit),
        "counts": counts,
        "unique_R": {k: len(v) for k, v in ids.items()},
        "sha256": hashes,
    }
    (args.output / "PREPARATION.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output / 'PREPARATION.json'} (ready={meta['ready']})")


if __name__ == "__main__":
    main()
