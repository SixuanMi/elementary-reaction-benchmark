"""Compare restored Core predictions under SMILES reordering and atom-map renaming."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random

from rdkit import Chem, rdBase

from .edits import BOND_ORDERS, CHARGE_DELTAS, Edits, decode, direct_edit, identity, parse, parse_label
from .symmetry import canonical_edits, describe


def map_edits(edits, mapping):
    return Edits(tuple((mapping[i], mapping[j], order) for i, j, order in edits.bonds),
                 tuple((mapping[i], d) for i, d in edits.charges))


def coordinates(smiles):
    return {site: i for i, site in enumerate(describe(smiles).order, 1)}


def source_reactants(data):
    source = data / "reactants.smi"
    if source.exists():
        return source.read_text().splitlines()
    # Take only the reactant field of each raw record.
    return [line.split(">", 1)[0] for line in (data / "train.proc").read_text().splitlines()]


def r_graph(mol, mapping):
    atoms = {mapping[a.GetAtomMapNum()]: (a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge(),
                                         a.GetTotalNumHs(), a.GetNumRadicalElectrons(), a.GetIsAromatic())
             for a in mol.GetAtoms()}
    bonds = {tuple(sorted((mapping[b.GetBeginAtom().GetAtomMapNum()], mapping[b.GetEndAtom().GetAtomMapNum()]))):
             (b.GetBondTypeAsDouble(), b.GetIsAromatic(), b.GetIsConjugated(), b.IsInRing()) for b in mol.GetBonds()}
    return atoms, bonds


def make_variant(smiles, seed):
    mol = parse(smiles)
    old = [a.GetAtomMapNum() for a in mol.GetAtoms()]
    if min(old) < 1 or len(set(old)) != len(old):
        raise ValueError("Expected unique positive reactant map identifiers")
    rng = random.Random(seed)
    ids = sorted(old)
    numbers = [max(old) + 7 + 3 * i for i in range(len(old))]
    rng.shuffle(numbers)
    if len(numbers) > 1 and numbers == sorted(numbers):
        numbers.reverse()
    renamed = dict(zip(ids, numbers))
    inverse = {v: k for k, v in renamed.items()}
    relabeled = Chem.Mol(mol)
    for a in relabeled.GetAtoms():
        a.SetAtomMapNum(renamed[a.GetAtomMapNum()])
    indices = list(range(len(old)))
    # Changing the root ensures the actual serialized traversal changes too.
    rng.shuffle(indices)
    if len(old) > 1 and indices[0] == 0:
        indices[0], indices[1] = indices[1], indices[0]
    reordered = Chem.RenumberAtoms(relabeled, indices)
    variant = Chem.MolToSmiles(reordered, canonical=False, isomericSmiles=True)
    replay = parse(variant)
    changed_order = [inverse[a.GetAtomMapNum()] for a in replay.GetAtoms()] != old
    if len(old) > 1 and not changed_order:
        raise ValueError("Atom traversal did not change")
    if r_graph(mol, {i: i for i in old}) != r_graph(replay, inverse) or identity(mol) != identity(replay):
        raise ValueError("Rewriting SMILES changed the reactant chemistry")
    return variant, renamed, changed_order


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args):
    reactants = source_reactants(args.data)
    if not reactants:
        raise ValueError("Empty reactant input")
    records = []
    for row, r in enumerate(reactants, 1):
        variant, rename, reordered = make_variant(r, args.seed + row)
        records.append(dict(row=row, original=r, variant=variant, rename=rename, traversal_changed=reordered))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "variants.smi"
    with path.open("x") as out:
        out.writelines(item["variant"] + "\n" for item in records)
    with (args.out / "variants.json").open("x") as out:
        json.dump(dict(seed=args.seed, rows=records, variant_sha256=file_hash(path)), out, indent=2)
    print(f"Prepared {len(records)} R-only variants in {path}", flush=True)


def coordinate_logits(pred):
    r = pred["reactant"]
    pos = coordinates(r)
    mol = parse(r)
    bonds = {tuple(sorted((pos[b.GetBeginAtom().GetAtomMapNum()], pos[b.GetEndAtom().GetAtomMapNum()]))):
             b.GetBondTypeAsDouble() for b in mol.GetBonds()}
    expected = {(x, y, t) for x, y in combinations(sorted(pos.values()), 2)
                for t in BOND_ORDERS if t != bonds.get((x, y), 0.)}
    expected_charge = {(x, d) for x in pos.values() for d in CHARGE_DELTAS}
    scores = {}
    for key, valid in (("bonds", expected), ("charges", expected_charge)):
        values = {}
        for *action, v in pred[key]:
            if key == "bonds":
                i, j, order = action
                coord = (*sorted((pos[i], pos[j])), order)
            else:
                i, d = action
                coord = (pos[i], d)
            if coord in values or not math.isfinite(v):
                raise ValueError(f"Duplicate or nonfinite {key} action")
            values[coord] = v
        if values.keys() != valid:
            raise ValueError(f"Incomplete {key} vocabulary")
        scores[key] = values
    return scores


def product(smiles, edits):
    try:
        with rdBase.BlockLogs():
            return identity(decode(smiles, edits)), None
    except (ValueError, RuntimeError, KeyError) as exc:
        return None, type(exc).__name__


def check(args):
    variant_manifest = args.out / "variants.json"
    meta = json.loads(variant_manifest.read_text())
    records = meta["rows"]
    variant_smi = args.out / "variants.smi"
    if (file_hash(variant_smi) != meta["variant_sha256"]
            or variant_smi.read_text().splitlines() != [r["variant"] for r in records]):
        raise ValueError("The inference SMILES file differs from the prepared variants")
    labels = (args.data / "train.proc").read_text().splitlines()
    original = [json.loads(line) for line in args.baseline.read_text().splitlines()]
    variants = [json.loads(line) for line in args.logits.read_text().splitlines()]
    if len({len(records), len(labels), len(original), len(variants)}) != 1 or not records:
        raise ValueError("Unequal or empty row counts")
    counts = Counter()
    worst = {"bonds": 0., "charges": 0.}
    per_row = []
    for idx, (record, label, base, other) in enumerate(zip(records, labels, original, variants), 1):
        reaction, edits_str = label.split()
        r, p = reaction.split(">>")
        s = record["variant"]
        if r != base["reactant"] or r != record["original"] or s != other["reactant"]:
            raise ValueError(f"Reactant row mismatch at {idx}")
        if any(v.get("symmetry") != "canonical" for v in (base, other)):
            raise ValueError("Expected restored canonical-symmetry Core outputs")
        rename = {int(k): v for k, v in record["rename"].items()}
        raw = parse_label(edits_str)
        canonical_1 = canonical_edits(r, raw)
        canonical_2 = canonical_edits(s, map_edits(raw, rename))
        label_ok = map_edits(canonical_1, coordinates(r)) == map_edits(canonical_2, coordinates(s))
        gold_1, _ = product(r, canonical_1)
        gold_2, _ = product(s, canonical_2)
        counts["canonical_joint_matches"] += label_ok
        counts["gold_product_preserved"] += gold_1 == gold_2 == identity(p)
        left, right = coordinate_logits(base), coordinate_logits(other)
        row = dict(row=idx, canonical_joint_matches=label_ok, gold_product_preserved=gold_1 == gold_2 == identity(p))
        for key in worst:
            if left[key].keys() != right[key].keys():
                raise ValueError(f"Coordinate {key} vocabulary differs in row {idx}")
            comparisons = [(abs(v - right[key][a]), math.isclose(v, right[key][a], abs_tol=args.atol, rel_tol=args.rtol))
                           for a, v in left[key].items()]
            max_err = max((v for v, _ in comparisons), default=0.)
            mismatches = sum(not good for _, good in comparisons)
            row[key] = dict(actions=len(comparisons), outside_tolerance=mismatches, max_abs_error=max_err)
            counts[key + "_actions"] += len(comparisons)
            counts[key + "_outside_tolerance"] += mismatches
            worst[key] = max(worst[key], max_err)
        direct1 = direct_edit(base["bonds"], base["charges"])
        direct2 = direct_edit(other["bonds"], other["charges"])
        p1, err1 = product(r, direct1)
        p2, err2 = product(s, direct2)
        row["direct_joint_same_coordinates"] = map_edits(direct1, coordinates(r)) == map_edits(direct2, coordinates(s))
        row["direct_joint_same_orbit"] = (map_edits(canonical_edits(r, direct1), coordinates(r))
                                         == map_edits(canonical_edits(s, direct2), coordinates(s)))
        row.update(direct_product_valid=(p1 is not None and p2 is not None),
                   direct_product_equal=(p1 is not None and p1 == p2), direct_errors=[err1, err2])
        counts["direct_joint_same_coordinates"] += row["direct_joint_same_coordinates"]
        counts["direct_joint_same_orbit"] += row["direct_joint_same_orbit"]
        counts["direct_products_valid"] += row["direct_product_valid"]
        counts["direct_products_equal"] += row["direct_product_equal"]
        counts["direct_both_invalid_same_error_and_orbit"] += (p1 is None and p2 is None and err1 == err2
                                                               and row["direct_joint_same_orbit"])
        counts["reordered_rows"] += record["traversal_changed"]
        per_row.append(row)
    n = len(records)
    passed = (counts["canonical_joint_matches"] == counts["gold_product_preserved"] == n
              and counts["bonds_outside_tolerance"] == counts["charges_outside_tolerance"] == 0
              and counts["direct_joint_same_orbit"] == n
              and counts["direct_products_equal"] + counts["direct_both_invalid_same_error_and_orbit"] == n)
    result = dict(passed=passed, rows=n, counts=dict(counts), max_abs_logit_errors=worst,
                  atol=args.atol, rtol=args.rtol, rdkit_version=rdBase.rdkitVersion, row_checks=per_row,
                  input_sha256={str(path): file_hash(path) for path in
                                (variant_manifest, args.out / "variants.smi", args.data / "train.proc", args.baseline, args.logits)})
    with (args.out / "check.json").open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(json.dumps({k: v for k,v in result.items() if k not in {"row_checks","input_sha256"}}), flush=True)
    if not passed:
        raise SystemExit("Prediction/label metamorphic check failed; see check.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("prepare")
    start.add_argument("--seed", type=int, default=20261127)
    compare = commands.add_parser("check")
    for arg in ("baseline", "logits"):
        compare.add_argument("--" + arg, type=Path, required=True)
    compare.add_argument("--atol", type=float, default=3e-4)
    compare.add_argument("--rtol", type=float, default=2e-5)
    for cmd in (start, compare):
        cmd.add_argument("--data", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else check)(args)


if __name__ == "__main__":
    main()
