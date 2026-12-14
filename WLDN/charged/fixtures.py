"""Prepare an unfiltered sample and separate, labeled decoder controls from the frozen split."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def write_rows(directory, name, rows):
    text = "".join(row.rstrip("\n") + "\n" for row in rows)
    (directory / f"{name}.proc").write_text(text)
    (directory / f"{name}.smi").write_text("".join(row.split(">")[0] + "\n" for row in rows))
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    ref = root.parent / "WLDN/runs"
    source = ref / "newdata_batch_20261105"
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {"source": str(source.resolve()), "splits": {}}
    hashes = {}
    for split, n in (("train", 128), ("val", 32)):
        source_file = source / f"{split}.proc"
        data = source_file.read_bytes()
        rows = data.decode().splitlines()[:n]
        ids = json.loads((source / f"{split}.ids.json").read_text())[:n]
        assert len(rows) == len(ids) == n
        labels = Counter()
        charged_rows = 0
        for row in rows:
            charges = row.split()[1].split("/")[2]
            if charges:
                charged_rows += 1
                labels.update(int(float(e.split(":")[1])) for e in charges.split(";"))
        hashes[split] = {r["input_sha256"] for r in ids}
        manifest["splits"][split] = {"rows": n, "with_charge": charged_rows, "charge_counts": labels,
            "source_sha256": hashlib.sha256(data).hexdigest(), "sha256": write_rows(args.out, split, rows), "ids": ids}
    assert not hashes["train"].intersection(hashes["val"])
    # Identical R+B requires two charge assignments. Maximal-length examples were
    # previously excluded by the native connectivity, valence or candidate budget.
    pair = json.loads((root / "replay_audit/full_charge_collision.json").read_text())
    maximal = json.loads((root / "replay_audit/max_examples.json").read_text())
    controls = [f"{r['reactant']}>>{r['product']} {r['bond_edits']}//{r['charge_edits']}" for r in pair["rows"]]
    for split in ("train", "val", "test"):
        example = maximal[split]
        with (ref / "fulltrain_20261106" / f"{split}.proc").open("rb") as stream:
            for idx, line in enumerate(stream, 1):
                if idx == example["row"]:
                    assert hashlib.sha256(line).hexdigest() == example["line_sha256"]
                    controls.append(line.decode().strip())
                    break
    assert len(controls) == 5
    manifest["controls_sha256"] = write_rows(args.out, "controls", controls)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print({s: (v["rows"], v["with_charge"]) for s,v in manifest["splits"].items()})


if __name__ == "__main__":
    main()
