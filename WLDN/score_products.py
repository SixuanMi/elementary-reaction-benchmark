"""Score ranked Coley bond edits with the reference WLDN full-graph identity."""

import argparse
import hashlib
import importlib.util
import json
import sys
from itertools import zip_longest
from pathlib import Path

import rdkit
from qmer_settings import check_rdkit_version


def as_edits(tokens):
    edits = []
    for token in tokens:
        a, b, order = token.split("-")
        edits.append((int(a) - 1, int(b) - 1, float(order), "b"))
    return edits


def score_row(chem, row_number, gold_row, prediction):
    reaction, gold_edits = gold_row.split()
    reactants, _, product = reaction.split(">")
    rmol = chem.parse(reactants)
    gold_key = chem.identity(product)
    replay = chem.identity(chem.apply_edits(rmol, as_edits(gold_edits.split(";"))))
    candidates = prediction.strip().split("|")
    if candidates.pop() != "" or len(candidates) > 10:
        raise ValueError(f"Malformed top-10 predictions at row {row_number}")

    identities = set()
    invalid = []
    gold_rank = None
    for rank, candidate in enumerate(candidates, 1):
        try:
            key = chem.identity(chem.apply_edits(rmol, as_edits(candidate.split())))
        except (ValueError, KeyError, RuntimeError, OverflowError) as error:
            invalid.append({"rank": rank, "edits": candidate.strip(), "error": str(error)})
            continue
        identities.add(key)
        if key == gold_key and gold_rank is None:
            gold_rank = rank

    return {
        "row": row_number,
        "gold_replay_exact": replay == gold_key,
        "first_matching_raw_rank": gold_rank,
        "attempted": len(candidates),
        "invalid": invalid,
        "unique_valid_products": len(identities),
        "duplicate_valid_products": len(candidates) - len(invalid) - len(identities),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("chemistry_py", "heldout_proc", "heldout_pred", "output_json"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    check_rdkit_version()
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("reference_chemistry", args.chemistry_py)
    chemistry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chemistry)
    rows = []
    with args.heldout_proc.open() as gold_file, args.heldout_pred.open() as pred_file:
        for n, (gold, pred) in enumerate(zip_longest(gold_file, pred_file), 1):
            if gold is None or pred is None:
                raise ValueError(f"Prediction and gold row counts differ at row {n}")
            rows.append(score_row(chemistry, n, gold, pred))
    if not rows:
        raise ValueError("Empty held-out split")
    hits = {}
    for k in (1, 3, 5, 10):
        ranks = [row["first_matching_raw_rank"] for row in rows]
        hits[k] = sum(rank is not None and rank <= k for rank in ranks)
    summary = {
        "evaluation_unit": "one eligible held-out reaction and its recorded product",
        "identity": "full graph with all fragments, explicit H, isotopes and charges; atom maps and stereochemistry ignored",
        "rank_budget": "at most ten raw ranker outputs per row; invalid and duplicate candidates consume slots",
        "denominator": len(rows),
        "gold_replayed": sum(r["gold_replay_exact"] for r in rows),
        "topk_hits": hits,
        "attempted": sum(r["attempted"] for r in rows),
        "invalid": sum(len(r["invalid"]) for r in rows),
        "duplicate_valid_products": sum(r["duplicate_valid_products"] for r in rows),
        "rdkit": rdkit.__version__,
        "input_sha256": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (args.chemistry_py, args.heldout_proc, args.heldout_pred)},
        "rows": rows,
    }
    with args.output_json.open("x") as output:
        json.dump(summary, output, indent=2)
        output.write("\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    if summary["gold_replayed"] != len(rows):
        raise SystemExit("Some gold edits failed to reproduce the recorded product identity")


if __name__ == "__main__":
    main()
