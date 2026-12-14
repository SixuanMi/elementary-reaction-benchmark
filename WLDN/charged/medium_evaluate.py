"""Evaluate frozen ranked products using one label and all known validation labels per query."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
import json
import math
from pathlib import Path

from rdkit import rdBase

from .edits import Edits, decode, direct_edit, identity, parse_label
from .symmetry import canonical_edits
from .symmetry_score import evaluate


def wilson(hits, rows):
    if not rows:
        return None
    z = 1.959963984540054
    p = hits / rows
    denom = 1 + z*z/rows
    mid = (p+z*z/(2*rows))/denom
    half = z*math.sqrt(p*(1-p)/rows+z*z/(4*rows*rows))/denom
    return [max(0., mid-half), min(1., mid+half)]


def first_rank(candidates, golds):
    return next((i for i,c in enumerate(candidates, 1) if c["product"] in golds), None)


def core_stats(labels, proposals):
    counts = Counter()
    with labels.open() as lf:
        for label, pred in zip_longest(lf, proposals):
            if label is None or pred is None:
                raise ValueError("Core prediction count mismatch")
            reaction, target = label.split()
            reactant, product = reaction.split(">>")
            if pred["reactant"] != reactant:
                raise ValueError("Mismatched Core input")
            truth = canonical_edits(reactant, parse_label(target))
            chosen = direct_edit(pred["bonds"], pred["charges"])
            normalized = canonical_edits(reactant, chosen)
            predicted_product = None
            with rdBase.BlockLogs():
                try:
                    predicted_product = identity(decode(reactant, chosen))
                except (ValueError, RuntimeError, KeyError):
                    pass
            counts.update(rows=1, joint_equivalent=normalized==truth,
                          direct_product=predicted_product==identity(product), direct_valid=predicted_product is not None)
            # Coverage of the particular canonical target that supervised the bond head.
            if truth.bonds:
                counts["bond_edited_rows"] += 1
                ranked = sorted(pred["bonds"], key=lambda a: -a[-1])
                for k in (16,100):
                    top = {tuple(a[:-1]) for a in ranked[:k]}
                    counts[f"all_canonical_bonds_in_top{k}"] += set(truth.bonds) <= top
    return dict(counts)


def exported_rows(path):
    with path.open() as source:
        yield from map(json.loads,source)


def pilot_rows(cache, model_dir):
    from . import core
    from .medium_core import check_cache, load_arrays, sha256
    manifest = check_cache(cache)
    if json.loads((model_dir/"training.json").read_text())["cache_sha256"] != sha256(cache/"manifest.json"):
        raise ValueError("Pilot and evaluation cache differ")
    with (cache/"val.smi").open() as source:
        for batch in manifest["splits"]["val"]:
            records = [core.prepare(next(source).strip(),"canonical") for _ in range(batch["rows"])]
            yield from core.predictions(records, load_arrays(model_dir/"logits"/batch["file"]))
        if next(source,None) is not None:
            raise ValueError("Pilot is missing evaluation rows")


def pilot_candidates(prediction):
    from .ranker import CandidatePool
    pool=CandidatePool(prediction,150)
    return (prediction["reactant"],pool.direct_key,
            [c.product for c in sorted(pool.candidates,key=lambda x:(-x.prior,x.product))])


def pilot_search(refs_path, labels, predictions, workers):
    counts=Counter()
    with ProcessPoolExecutor(workers) as pool, refs_path.open() as refs, labels.open() as targets:
        for record,target_line,entry in zip_longest(refs,targets,pool.map(pilot_candidates,predictions,chunksize=4)):
            if entry is None or record is None or target_line is None:
                raise ValueError("Pilot and reference query counts differ")
            r,direct,products=entry
            reference=json.loads(record)
            left,right=target_line.split()[0].split(">>")
            if r!=reference["reactant"] or r!=left:
                raise ValueError("Pilot candidate reactant mismatch")
            for category,golds in (("single",{identity(right)}),("multi",set(reference["products"]))):
                correct=next((i for i,v in enumerate(products,1) if v in golds),None)
                counts[category+"_direct"] += direct in golds
                counts[category+"_reachable"] += correct is not None
                for k in (1,3,10):
                    counts[f"{category}_prior_top{k}"] += correct is not None and correct<=k
            counts.update(rows=1, unique_products=len(products))
    if not counts["rows"]:
        raise ValueError("Empty pilot evaluation")
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "logits", "ranked", "train-logits", "core-cache", "pilot", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    labels = args.data/"val.proc"
    result = evaluate(labels, args.logits, args.ranked)
    counts, paired, heads = Counter(), Counter(), Counter()
    with (args.data/"val.references.jsonl").open() as rf, labels.open() as lf, args.ranked.open() as pf:
        for rline, lline, pline, row in zip_longest(rf, lf, pf, result["rows"]):
            if None in (rline,lline,pline,row):
                raise ValueError("Query count mismatch")
            refs, pred = json.loads(rline), json.loads(pline)
            reactant, product = lline.split()[0].split(">>")
            if refs["reactant"] != reactant or pred["reactant"] != reactant:
                raise ValueError(f"Query mismatch at row {row['row']}")
            golds = set(refs["products"])
            true = identity(product)
            if true not in golds:
                raise ValueError("Selected row target missing from references")
            candidates = pred["candidates"]
            # Resolve tied priors without looking at the Ranker's ordering.
            prior = sorted(candidates, key=lambda c: (-c["prior"], c["product"]))
            main_rank = first_rank(candidates, golds)
            prior_rank = first_rank(prior, golds)
            assert (prior_rank is None) == (main_rank is None)
            raw_edits, chosen = (Edits(**row[k]) for k in ("gold_edits","selected"))
            eq_q = canonical_edits(reactant, Edits(charges=raw_edits.charges)) == canonical_edits(reactant, Edits(charges=chosen.charges))
            eq_b = canonical_edits(reactant, Edits(bonds=raw_edits.bonds)) == canonical_edits(reactant, Edits(bonds=chosen.bonds))
            heads.update(bond_equivalent=eq_b, charge_equivalent=eq_q,
                         charged_equivalent=bool(raw_edits.charges) and eq_q)
            counts.update(rows=1, total_references=len(golds), queries_with_multiple_references=len(golds)>1,
                          direct=pred["direct"]["product"] in golds, reachable=main_rank is not None,
                          ranker_top1=main_rank==1, prior_top1=prior_rank==1)
            for k in (3,10):
                counts[f"ranker_top{k}"] += main_rank is not None and main_rank <= k
                counts[f"prior_top{k}"] += prior_rank is not None and prior_rank <= k
            paired.update(ranker_only=(main_rank==1 and prior_rank!=1), prior_only=(prior_rank==1 and main_rank!=1))
            row.update(reference_count=len(golds), multiple_reference_rank=main_rank, multiple_reference_prior_rank=prior_rank,
                       single_reference_prior_rank=first_rank(prior, {true}), bond_equivalent=eq_b, charge_equivalent=eq_q)
    result["counts"].update(heads)
    result.update(pilot_search=pilot_search(args.data/"val.references.jsonl", labels,
                                           pilot_rows(args.core_cache,args.pilot),args.workers),
                  core_single_reference={"rank_train":core_stats(args.data/"rank_train.proc",exported_rows(args.train_logits)),
                                        "val":core_stats(labels,exported_rows(args.logits)),
                                        "pilot_val":core_stats(labels,pilot_rows(args.core_cache,args.pilot))},
                  all_known_validation_targets=dict(counts), paired_top1=dict(paired),
                  prior_tie_rule="Descending prior then lexical complete product identity",
                  query_level_top1_wilson95=wilson(counts["ranker_top1"], counts["rows"]))
    with args.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"}))


if __name__ == "__main__":
    main()
