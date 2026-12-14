"""Replace real Core logits by perfect signs to validate its wire format and downstream path."""
import argparse
import json
from itertools import zip_longest
from pathlib import Path

from charged.edits import parse_label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("proc", "predictions", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.proc.open() as labels, args.predictions.open() as predictions, args.out.open("x") as out:
        for row, prediction in zip_longest(labels, predictions):
            if row is None or prediction is None:
                raise ValueError("Labels and model outputs have different lengths")
            rxn, label = row.split()
            data = json.loads(prediction)
            assert data["reactant"] == rxn.split(">")[0]
            edits = parse_label(label)
            for key, target in (("bonds", edits.bonds), ("charges", edits.charges)):
                positives = set(target)
                seen = set()
                for action in data[key]:
                    ident = tuple(action[:-1])
                    if ident in seen:
                        raise ValueError(f"Duplicate modeled action {ident}")
                    seen.add(ident)
                    action[-1] = 12.0 if ident in positives else -12.0
                if positives - seen:
                    raise ValueError(f"Core output space is missing a gold {key} action")
                data[key].sort(key=lambda a: (-a[-1], a[:-1]))
            out.write(json.dumps(data, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main()
