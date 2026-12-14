"""Evaluate raw ranked complete products and mapped charge changes on labeled reactions."""
import argparse
from collections import Counter
import json
import math
from itertools import zip_longest
from pathlib import Path

from rdkit import Chem
from charged.edits import Edits, decode, identity, parse, parse_label


def inventory(mol):
    return Counter((a.GetAtomicNum(), a.GetIsotope()) for a in mol.GetAtoms()), Chem.GetFormalCharge(mol)


def checked_product(item, reactant, inventory_r, row):
    product = decode(reactant, Edits(item["bonds"], item["charges"]))
    if inventory(product) != inventory_r:
        raise ValueError(f"Product violates inventory at row {row}")
    if identity(product) != item["product"]:
        raise ValueError(f"Serialized product disagrees with decoded edits at row {row}")
    # This string is already the full-graph project identity. Parsing it as a
    # fresh molecule can re-perceive an explicitly supplied aromatic assignment.
    return item["product"]


def evaluate(proc, predictions, perfect):
    stats = Counter()
    counts = []
    oracle_examples = []
    with proc.open() as labels, predictions.open() as ranked:
        for i, (gold, pred) in enumerate(zip_longest(labels, ranked), 1):
            if gold is None or pred is None:
                raise ValueError(f"Row count mismatch at {i}")
            rxn, label = gold.split()
            reactant, product = rxn.split(">>")
            row = json.loads(pred)
            if row["reactant"] != reactant:
                raise ValueError(f"Reactant mismatch at {i}")
            rmol = parse(reactant)
            r_inventory = inventory(rmol)
            key = identity(parse(product))
            expected = parse_label(label)
            candidates = row["candidates"]
            direct = row["direct"]
            direct_q = set(tuple(v) for v in direct["charges"])
            gold_q = set(expected.charges)
            stats["rows"] += 1
            stats["charged_rows"] += bool(gold_q)
            stats["true_charge_sites"] += len(gold_q)
            stats["predicted_charge_sites"] += len(direct_q)
            stats["matched_charge_sites"] += len(gold_q & direct_q)
            stats["exact_charge_sets"] += gold_q == direct_q
            stats["charged_exact_charge_sets"] += bool(gold_q) and gold_q == direct_q
            direct_key = None
            if direct.get("product") is not None:
                direct_key = checked_product(direct, rmol, r_inventory, i)
                stats["direct_valid"] += 1
            stats["direct_product_exact"] += direct_key == key
            identities = []
            for c in candidates:
                if not math.isfinite(c["score"]):
                    raise ValueError(f"Nonfinite rank score at {i}")
                identities.append(checked_product(c, rmol, r_inventory, i))
            counts.append(len(identities))
            stats["returned_products"] += len(identities)
            for k in (1, 3, 10):
                stats[f"top{k}_exact"] += key in identities[:k]
            if perfect:
                if direct_key != key or direct_q != gold_q or set(map(tuple, direct["bonds"])) != set(expected.bonds):
                    raise AssertionError(f"Perfect head outputs failed direct reconstruction at row {i}")
                if not direct.get("rank"):
                    raise AssertionError(f"Direct product missing from scored candidates at {i}")
                oracle_examples.append({"row": i, "direct_rank": direct["rank"], "top1": identities[:1]==[key]})
    if not stats["rows"]:
        raise ValueError("No reactions to score")
    return {**stats, "returned_range": [min(counts), max(counts)], "all_returned_conserved": True,
            "perfect_control_ranks": oracle_examples if perfect else []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("proc", "predictions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--perfect", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.proc, args.predictions, args.perfect)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k != "perfect_control_ranks"}))


if __name__ == "__main__":
    main()
