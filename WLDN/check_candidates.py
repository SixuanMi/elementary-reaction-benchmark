"""Inspect the ranking supervision produced by Coley's training graph builder."""
import argparse
from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path
import random
import sys

parser = argparse.ArgumentParser(description=__doc__)
for name in ("runtime", "train", "scores", "output"):
    parser.add_argument(name, type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.runtime.resolve()))
from rexgen_direct.rank_diff_wln.mol_graph_direct_useScores import smiles2graph
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.warning")
random.seed(2026)
def bond(text):
    a, b, order = text.split("-")
    return (int(a) - 1, int(b) - 1, float(order))

counts = []
with args.train.open() as data, args.scores.open() as proposals:
    for row, scores in zip_longest(data, proposals):
        reaction, label = row.split()
        reactant, _, product = reaction.split(">")
        columns = scores.split()
        assert columns[0] == reactant
        ranked = [(*bond(key), float(score)) for key, score in zip(columns[1::2], columns[2::2])]
        _, configs = smiles2graph(reactant, product, ranked, set(map(bond, label.split(";"))), cutoff=150, core_size=16)
        counts.append(len(configs))
summary = {"rows": len(counts), "one_candidate": counts.count(1),
           "two_or_more": sum(x >= 2 for x in counts), "histogram": dict(Counter(counts))}
args.output.write_text(json.dumps(summary, indent=2) + "\n")
print(summary)
