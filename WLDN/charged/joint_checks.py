"""Verify joint search on real QMER reactions and decompose exported Rank-Diff scores."""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations, zip_longest
import json
import math
from pathlib import Path

from .edits import BOND_ORDERS, CHARGE_DELTAS, identity, parse, parse_label


def prepare_controls(train, directory):
    """Keep the first training reaction with 3 or 7 edits and corrupt a single charge logit."""
    directory.mkdir(exist_ok=False)
    chosen = {}
    with train.open() as source:
        for i, line in enumerate(source, 1):
            reaction, label = line.split()
            count = 0 if not label.split("/")[2] else label.split("/")[2].count(";") + 1
            if count not in (3, 7) or count in chosen:
                continue
            r = reaction.split(">>")[0]
            edits = parse_label(label)
            mol = parse(r)
            ids = sorted(atom.GetAtomMapNum() for atom in mol.GetAtoms())
            old = {tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()))):
                   b.GetBondTypeAsDouble() for b in mol.GetBonds()}
            b_scores = [[x, y, t, 12.0 if (x,y,t) in edits.bonds else -12.0]
                        for x,y in combinations(ids, 2) for t in BOND_ORDERS if t != old.get((x,y), 0)]
            site, delta = edits.charges[0]
            decoy = (site, -delta)
            q_scores = [[x, d, 13.0 if (x,d) == decoy else 12.0 if (x,d) in edits.charges else -12.0]
                        for x in ids for d in CHARGE_DELTAS]
            chosen[count] = (line, dict(reactant=r, bonds=b_scores, charges=q_scores),
                             dict(train_row=i, true_charges=edits.charges, false_high_logit=decoy,
                                  sha256=hashlib.sha256(line.encode()).hexdigest()))
            if len(chosen) == 2:
                break
    if set(chosen) != {3, 7}:
        raise ValueError("Expected real training examples with 3 and 7 charge sites")
    rows = [chosen[k] for k in (3,7)]
    (directory/"stress.proc").write_text("".join(r[0] for r in rows))
    (directory/"stress.jsonl").write_text("".join(json.dumps(r[1])+"\n" for r in rows))
    (directory/"stress.ids.json").write_text(json.dumps([r[2] for r in rows], indent=2)+"\n")


def check_predictions(labels, predicted, perfect=False, stress=False):
    stats = Counter()
    charge_sizes = Counter()
    largest_error = 0.
    correct_ranks = []
    with labels.open() as lf, predicted.open() as pf:
        for label, line in zip_longest(lf, pf):
            if not label or not line:
                raise ValueError("Prediction/label row count mismatch")
            rxn, _ = label.split()
            r, target = rxn.split(">>")
            row = json.loads(line)
            assert row["reactant"] == r
            gold = identity(target)
            stats["rows"] += 1
            scores = row["candidates"]
            assert len(scores) == row["unique_valid"]
            by_b = defaultdict(set)
            for k, c in enumerate(scores, 1):
                assert c["rank"] == k and c["lambda_q"] == 1.
                formula = c["graph_score"] + c["bond_logit_sum"] + c["lambda_q"]*c["charge_logit_sum"]
                err = abs(c["score"]-formula)
                assert math.isclose(c["score"], formula, rel_tol=2e-6, abs_tol=2e-5)
                largest_error = max(largest_error, err)
                b = tuple(map(tuple, c["bonds"]))
                q = tuple(map(tuple, c["charges"]))
                assert len(b) <= 15 and len(q) <= 7 and sum(d for _, d in q) == 0
                by_b[b].add(q)
                charge_sizes[len(q)] += 1
                stats["scored_products"] += 1
            stats["rows_with_multiple_Q_for_same_B"] += any(len(options) > 1 for options in by_b.values())
            matches = [c for c in scores if c["product"] == gold]
            stats["candidate_pool_hits"] += bool(matches)
            stats["top1_hits"] += bool(matches and matches[0]["rank"] == 1)
            stats["top10_hits"] += bool(matches and matches[0]["rank"] <= 10)
            if perfect:
                assert row["direct"]["product"] == gold and matches
            if stress:
                assert row["direct"]["product"] is None and matches
                exact = parse_label(label.split()[1])
                assert tuple(map(tuple,matches[0]["charges"])) == exact.charges
                assert tuple(map(tuple,matches[0]["bonds"])) == exact.bonds
            if perfect or stress:
                correct_ranks.append(matches[0]["rank"])
    return dict(stats, charge_site_histogram=charge_sizes, max_absolute_score_error=largest_error,
                correct_ranks=correct_ranks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    create = sub.add_parser("prepare")
    create.add_argument("train", type=Path)
    create.add_argument("out", type=Path)
    check = sub.add_parser("check")
    for name in ("labels","predictions","out"):
        check.add_argument(name, type=Path)
    check.add_argument("--perfect", action="store_true")
    check.add_argument("--stress", action="store_true")
    args = p.parse_args()
    if args.action == "prepare":
        prepare_controls(args.train, args.out)
    else:
        result = check_predictions(args.labels, args.predictions, args.perfect, args.stress)
        args.out.write_text(json.dumps(result, indent=2)+"\n")
        print(result)


if __name__ == "__main__":
    main()
