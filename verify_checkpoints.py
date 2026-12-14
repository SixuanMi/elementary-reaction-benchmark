#!/usr/bin/env python3
"""Verify SHA-256 checksums of all 7 models' 3-seed checkpoints against CHECKPOINTS_SHA256.txt."""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest = ROOT / "CHECKPOINTS_SHA256.txt"
    entries = []
    for line in manifest.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        digest, rel = line.strip().split(None, 1)
        entries.append((rel, digest))

    ok = 0
    bad = 0
    for local_rel, exp in entries:
        p = ROOT / local_rel
        if not p.is_file():
            print(f"[MISSING]  {local_rel}")
            bad += 1
            continue
        got = sha256(p)
        if got == exp:
            print(f"[OK]       {local_rel} ({p.stat().st_size / (1024*1024):.1f} MB)")
            ok += 1
        else:
            print(f"[MISMATCH] {local_rel}: got {got[:12]} != exp {exp[:12]}")
            bad += 1
    print(f"\nSummary: {ok}/{len(entries)} verified, {bad} missing/mismatched")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
