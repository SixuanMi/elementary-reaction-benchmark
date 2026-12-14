#!/usr/bin/env python3
"""Unified, label-isolated multi-label evaluator for QMER-7 2D-to-2D benchmark predictions.

Strictly pinned to RDKit 2026.03.1 and shared/r_only_adapter.py.
Scores any model's predictions.jsonl against a targets.jsonl file without ever
exposing targets to the inference process.

Input predictions.jsonl format (one JSON object per query):
  {"query_id": "...", "status": "ok", "candidates": [{"smiles": "..."}, ...]}
  (Also accepts "candidates": ["SMILES1", ...] as plain strings.)

Metrics computed over the FULL query denominator:
  - In default strict mode, every query_id in targets.jsonl MUST be present in
    predictions.jsonl (missing rows raise ValueError).
  - Explicit failed/OOV/unsupported rows (status != "ok") MUST have empty
    candidates (candidates == []); they remain in the full denominator as 0 hits.
  - Hit@K, MacroRecall@K, MicroRecall@K, Fill@K for K in [1, 3, 5, 10, 20, 30, 50].
  - Output-candidate validity and atom+charge conservation rates (computed over
    the candidate list emitted by the model, which may already be deduplicated
    or filtered by the model's inference script; when rows also report raw
    sampling counts `raw_draws` / `valid_conserved_draws`, those are aggregated
    separately).
"""
import argparse
import collections
import json
import sys
from pathlib import Path

from rdkit import Chem, RDLogger, rdBase

RDLogger.DisableLog("rdApp.*")

SHARED_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SHARED_DIR))
import r_only_adapter as public

K_VALUES = [1, 3, 5, 10, 20, 30, 50]


def canonical_identity(mol: Chem.Mol) -> str:
    m = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m)
    for atom in m.GetAtoms():
        atom.SetAtomMapNum(0)
    s = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True, allHsExplicit=True)
    m = public.parse(s)
    Chem.SanitizeMol(m)
    m = Chem.AddHs(m)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True, allHsExplicit=True)


def atom_inventory(mol: Chem.Mol):
    m = Chem.AddHs(Chem.Mol(mol))
    elems = collections.Counter((a.GetAtomicNum(), a.GetIsotope()) for a in m.GetAtoms())
    charge = sum(a.GetFormalCharge() for a in m.GetAtoms())
    return (tuple(sorted(elems.items())), charge)


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_smiles(item):
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return item.get("smiles", "")
    return ""


def evaluate(targets_path: Path, preds_path: Path, allow_rdkit_mismatch: bool = False, strict_complete: bool = True):
    if not allow_rdkit_mismatch and rdBase.rdkitVersion != "2026.03.1":
        raise RuntimeError(
            f"RDKit 2026.03.1 required for official benchmark scoring (found {rdBase.rdkitVersion}). "
            "Pass --allow-rdkit-mismatch to override for diagnostic runs."
        )

    target_rows = load_jsonl(targets_path)
    pred_rows = load_jsonl(preds_path)

    targets_by_id = {}
    for row in target_rows:
        qid = str(row["query_id"])
        if qid in targets_by_id:
            raise ValueError(f"Duplicate query_id in targets: {qid}")
        golds = {canonical_identity(public.parse(s)) for s in row["targets"]}
        if not golds:
            raise ValueError(f"Empty target set for query_id={qid}")
        rinv = atom_inventory(public.parse(row["R_smiles"]))
        targets_by_id[qid] = (golds, rinv)

    preds_by_id = {}
    for row in pred_rows:
        qid = str(row["query_id"])
        if qid in preds_by_id:
            raise ValueError(f"Duplicate query_id in predictions: {qid}")
        if qid not in targets_by_id:
            raise ValueError(f"Prediction query_id not present in targets (possible split mismatch): {qid}")
        preds_by_id[qid] = row

    missing_ids = sorted(set(targets_by_id) - set(preds_by_id))
    if strict_complete and missing_ids:
        raise ValueError(
            f"Missing predictions for {len(missing_ids)}/{len(targets_by_id)} queries "
            f"(first 5: {missing_ids[:5]}). Pass --allow-partial for subset smoke tests."
        )

    eval_ids = sorted(targets_by_id) if strict_complete else sorted(preds_by_id)
    if not eval_ids:
        raise ValueError("No prediction rows found to evaluate (empty predictions file).")

    sums = {str(k): collections.Counter() for k in K_VALUES}
    status_counts = collections.Counter()
    total_output_cands = valid_output_cands = conserved_output_cands = 0
    raw_draws_queries = 0
    raw_draws_total = 0
    valid_conserved_draws_total = 0
    unique_counts = []
    parse_cache = {}

    for qid in eval_ids:
        golds, rinv = targets_by_id[qid]
        pred = preds_by_id[qid]
        status = str(pred.get("status", "ok"))
        status_counts[status] += 1
        cands = pred.get("candidates", [])
        if not isinstance(cands, list):
            raise ValueError(f"candidates must be a list for query_id={qid}")
        if status != "ok" and len(cands) > 0:
            raise ValueError(
                f"Non-ok prediction row has non-empty candidates (query_id={qid}, status={status!r}, "
                f"n_candidates={len(cands)}). Failed/OOV/unsupported rows must emit candidates=[]."
            )
        if "raw_draws" in pred and pred["raw_draws"] is not None:
            raw_draws_queries += 1
            raw_draws_total += int(pred["raw_draws"])
            if "valid_conserved_draws" in pred and pred["valid_conserved_draws"] is not None:
                valid_conserved_draws_total += int(pred["valid_conserved_draws"])

        unique = []
        seen = set()
        for item in cands:
            smi = extract_smiles(item)
            total_output_cands += 1
            if not smi:
                continue
            if smi not in parse_cache:
                try:
                    m = public.parse(smi)
                    if m.GetNumAtoms() == 0:
                        parse_cache[smi] = None
                    else:
                        parse_cache[smi] = (canonical_identity(m), atom_inventory(m))
                except Exception:
                    parse_cache[smi] = None
            parsed = parse_cache[smi]
            if parsed is None:
                continue
            key, pinv = parsed
            valid_output_cands += 1
            if pinv == rinv:
                conserved_output_cands += 1
            if key not in seen:
                seen.add(key)
                unique.append(key)

        unique_counts.append(len(unique))
        for k in K_VALUES:
            hits = set(unique[:k]) & golds
            sums[str(k)].update(
                hit=int(bool(hits)),
                recall=len(hits) / len(golds),
                hits=len(hits),
                labels=len(golds),
                fill=min(k, len(unique)) / k,
            )

    n = len(eval_ids)
    metrics = {}
    for k in K_VALUES:
        z = sums[str(k)]
        metrics[str(k)] = {
            "Hit": round(100.0 * z["hit"] / n, 4),
            "MacroRecall": round(100.0 * z["recall"] / n, 4),
            "MicroRecall": round(100.0 * z["hits"] / z["labels"], 4) if z["labels"] else 0.0,
            "Fill": round(100.0 * z["fill"] / n, 4),
        }

    result = {
        "rdkit_version": rdBase.rdkitVersion,
        "targets_file": str(targets_path),
        "predictions_file": str(preds_path),
        "queries_evaluated": n,
        "total_target_queries": len(targets_by_id),
        "status_counts": dict(status_counts),
        "output_candidates_total": total_output_cands,
        "output_candidates_valid": valid_output_cands,
        "output_candidates_conserved": conserved_output_cands,
        "output_candidate_valid_rate_pct": round(100.0 * valid_output_cands / total_output_cands, 4) if total_output_cands else 0.0,
        "output_candidate_conserved_rate_pct": round(100.0 * conserved_output_cands / total_output_cands, 4) if total_output_cands else 0.0,
        "mean_unique_valid_candidates": round(sum(unique_counts) / n, 2) if n else 0.0,
        "metrics_pct": metrics,
    }
    if raw_draws_queries > 0:
        result["raw_draws_reported_queries"] = raw_draws_queries
        result["raw_draws_total"] = raw_draws_total
        result["valid_conserved_draws_total"] = valid_conserved_draws_total
        result["raw_draw_valid_conserved_rate_pct"] = (
            round(100.0 * valid_conserved_draws_total / raw_draws_total, 4) if raw_draws_total else 0.0
        )
    return result


def main():
    ap = argparse.ArgumentParser(description="Unified QMER-7 multi-label prediction evaluator.")
    ap.add_argument("--targets", type=Path, required=True, help="Path to split targets.jsonl")
    ap.add_argument("--predictions", type=Path, required=True, help="Path to model predictions.jsonl")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    ap.add_argument("--allow-partial", action="store_true", help="Score only the subset of query_ids present in predictions (for 10-query smoke tests)")
    ap.add_argument("--allow-rdkit-mismatch", action="store_true", help="Allow non-2026.03.1 RDKit for diagnostic runs")
    args = ap.parse_args()

    res = evaluate(
        args.targets,
        args.predictions,
        allow_rdkit_mismatch=args.allow_rdkit_mismatch,
        strict_complete=not args.allow_partial,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    m = res["metrics_pct"]
    print(
        f"Evaluated {res['queries_evaluated']}/{res['total_target_queries']} queries "
        f"(status={res['status_counts']}, "
        f"OutCandValid={res['output_candidate_valid_rate_pct']:.2f}%, "
        f"OutCandConserved={res['output_candidate_conserved_rate_pct']:.2f}%)"
    )
    if "raw_draw_valid_conserved_rate_pct" in res:
        print(
            f"  Raw draws ({res['raw_draws_reported_queries']} queries): "
            f"{res['valid_conserved_draws_total']}/{res['raw_draws_total']} "
            f"({res['raw_draw_valid_conserved_rate_pct']:.2f}% valid+conserved)"
        )
    for k in ["1", "3", "5", "10", "50"]:
        print(f"  K={int(k):2d}: Hit={m[k]['Hit']:6.2f}%  MacroRecall={m[k]['MacroRecall']:6.2f}%")


if __name__ == "__main__":
    main()
