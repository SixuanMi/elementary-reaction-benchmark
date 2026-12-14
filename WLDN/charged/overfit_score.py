"""Score restored production Core and Ranker predictions against frozen training rows."""
import argparse
from collections import Counter
from itertools import zip_longest
import json
import math
from pathlib import Path

from .edits import Edits, direct_edit, identity, parse, parse_label
from .evaluate import checked_product, inventory


def score(labels, logits, predictions):
    counts = Counter()
    details = []
    with labels.open() as lf, logits.open() as cf, predictions.open() as pf:
        for i, (line, core_line, ranking_line) in enumerate(zip_longest(lf, cf, pf), 1):
            if not all((line, core_line, ranking_line)):
                raise ValueError(f"Prediction length mismatch at row {i}")
            reaction, label = line.split()
            r, p = reaction.split(">>")
            core, pred = json.loads(core_line), json.loads(ranking_line)
            if r != core["reactant"] or r != pred["reactant"]:
                raise ValueError(f"Reactant mismatch at row {i}")
            mol, gold = parse(r), identity(p)
            original = inventory(mol)
            target = parse_label(label)
            selected = direct_edit(core["bonds"], core["charges"])
            direct = pred["direct"]
            assert Edits(direct["bonds"], direct["charges"]) == selected
            if direct["product"] is not None:
                checked_product(direct, mol, original, i)
            ranked = pred["candidates"]
            assert len(ranked) == pred["unique_valid"] > 0
            gold_rank = None
            for rank, c in enumerate(ranked, 1):
                assert c["rank"] == rank and c["lambda_q"] == 1 and math.isfinite(c["score"])
                if rank > 1:
                    assert c["score"] <= ranked[rank-2]["score"]
                if checked_product(c, mol, original, i) == gold:
                    assert gold_rank is None
                    gold_rank = rank
            strict = False
            prior_strict = False
            if gold_rank:
                c = ranked[gold_rank-1]
                other = [d for d in ranked if d["rank"] != gold_rank]
                strict = all(c["score"] > d["score"] for d in other)
                prior_strict = all(c["prior"] > d["prior"] for d in other)
            row = dict(row=i, bond_exact=selected.bonds == target.bonds,
                       charge_exact=selected.charges == target.charges,
                       joint_exact=selected == target, has_charge=bool(target.charges),
                       direct_valid=direct["product"] is not None, direct_product=direct["product"] == gold,
                       direct_error=direct["error"], gold_rank=gold_rank, strict_top1=strict,
                       prior_strict_top1=prior_strict, candidates=len(ranked),
                       selected=selected.as_dict(), gold_edits=target.as_dict())
            counts.update(rows=1, bond_exact=row["bond_exact"], charge_exact=row["charge_exact"],
                          joint_exact=row["joint_exact"], charged_rows=row["has_charge"],
                          charged_exact=(row["has_charge"] and row["charge_exact"]),
                          direct_valid=row["direct_valid"], direct_product=row["direct_product"],
                          reachable=gold_rank is not None, top1=gold_rank == 1, strict_top1=strict,
                          prior_strict_top1=prior_strict, top3=bool(gold_rank and gold_rank <= 3),
                          top10=bool(gold_rank and gold_rank <= 10), unique_products=len(ranked),
                          singleton=len(ranked) == 1)
            details.append(row)
    if not details:
        raise ValueError("Empty input")
    return {"counts": dict(counts), "rows": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("labels", "logits", "predictions", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    result = score(args.labels, args.logits, args.predictions)
    with args.output.open("x") as dest:
        json.dump(result, dest, indent=2)
    print(json.dumps(result["counts"]), flush=True)


if __name__ == "__main__":
    main()
