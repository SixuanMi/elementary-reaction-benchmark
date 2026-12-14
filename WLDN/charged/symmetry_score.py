"""Compare recorded map assignments, joint symmetry classes and complete products."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .edits import Edits
from .overfit_score import score
from .symmetry import canonical_edits, describe


def evaluate(labels, logits, predictions):
    result = score(labels, logits, predictions)
    counts = Counter()
    with logits.open() as proposals:
        for row, line in zip(result["rows"], proposals):
            reactant = json.loads(line)["reactant"]
            gold, pred = (Edits(**row[k]) for k in ("gold_edits", "selected"))
            canonical = canonical_edits(reactant, gold)
            equivalent = canonical == canonical_edits(reactant, pred)
            measurements = dict(joint_equivalent=equivalent, canonical_joint=canonical == pred,
                                symmetry_reassigned=gold != canonical,
                                equivalent_different_maps=equivalent and pred != gold,
                                has_equivalent_atoms=any(len(g) > 1 for g in describe(reactant).groups))
            if equivalent and not row["direct_product"]:
                raise ValueError(f"Equivalent edits failed product replay in row {row['row']}")
            row.update(measurements, canonical_gold=canonical.as_dict())
            counts.update(measurements)
    result["counts"].update(counts)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels", "logits", "predictions", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = evaluate(args.labels, args.logits, args.predictions)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["counts"]), flush=True)


if __name__ == "__main__":
    main()
