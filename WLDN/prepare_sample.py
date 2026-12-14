"""Select representable Coley smoke fixtures from the existing QMER WLDN reservoir."""
import argparse
import hashlib
import json
import re
from qmer_settings import QMER_MAX_BOND_EDITS
from collections import Counter
from pathlib import Path

parser = argparse.ArgumentParser(__doc__)
parser.add_argument("reference_run", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--max-bond-edits", type=int, default=QMER_MAX_BOND_EDITS)
args = parser.parse_args()
if args.max_bond_edits < 1:
    parser.error("--max-bond-edits must be positive")
args.output.mkdir(parents=True, exist_ok=False)
manifest = {"source": str(args.reference_run.resolve()), "max_bond_edits": args.max_bond_edits, "splits": {}}
seen = set()
for split, size in (("train", 32), ("val", 8)):
    path = args.reference_run / f"{split}.proc"
    ids = json.loads(path.with_suffix(".ids.json").read_text())
    lines = path.read_text().splitlines()
    assert len(lines) == len(ids)
    selected, records = [], []
    reasons = Counter()
    for index, (line, record) in enumerate(zip(lines, ids)):
        rxn, edits = line.split()
        reactants, products = rxn.split(">>")
        bonds, attached_h, charges = edits.split("/")
        rmaps = sorted(map(int, re.findall(r":(\d+)\]", reactants)))
        pmaps = sorted(map(int, re.findall(r":(\d+)\]", products)))
        assert rmaps == pmaps == list(range(1, len(rmaps) + 1))
        if attached_h or charges:
            reasons["attached_h_or_charge_change"] += 1
        elif not bonds or len(bonds.split(";")) > args.max_bond_edits:
            reasons["outside_bond_edit_limit"] += 1
        elif not 4 <= len(rmaps) <= 100:
            reasons["atom_count"] += 1
        else:
            reasons["eligible"] += 1
            if len(selected) < size:
                selected.append(f"{rxn} {bonds}")
                records.append({"reservoir_row": index + 1, **record})
    assert len(selected) == size
    hashes = {r["input_sha256"] for r in records}
    assert not seen.intersection(hashes)
    seen.update(hashes)
    out = args.output / f"{split}.proc"
    out.write_text("\n".join(selected) + "\n")
    manifest["splits"][split] = {
        "reservoir_rows": len(lines), "buckets": reasons,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "fixture_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "selected": records,
    }
(args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print({k: v["buckets"] for k, v in manifest["splits"].items()})
