"""Whole-system identity and ordered unique candidates; no longest-fragment filter."""
from collections import Counter
from src.qmer.core import identity, inventory, public


def endpoint_key(smiles):
    return identity(public.parse(smiles))


def score_query(R_smiles, targets, candidates, k):
    """Candidates are already ranked by native path probability.

    Invalid raw paths remain in diagnostic counts; ordered valid unique endpoints
    are the evaluation candidates. Never replenish the beam or sum path scores.
    """
    target_keys = Counter(endpoint_key(s) for s in targets)
    predicted, seen = [], set()
    valid, conserved = 0, 0
    rinv = inventory(public.parse(R_smiles))
    for c in candidates:
        try:
            m = public.parse(c['smiles'])
            key = identity(m)
            valid += 1
            conserved += inventory(m) == rinv
            if key not in seen:
                seen.add(key)
                predicted.append(key)
        except Exception:
            continue
    chosen = set(predicted[:k])
    hits = len(chosen & set(target_keys))
    return {'n_labels': len(target_keys), 'hits': hits,
            'row_labels': sum(target_keys.values()),
            'row_hits': sum(n for key, n in target_keys.items() if key in chosen),
            'recall': hits / len(target_keys) if target_keys else 0.0,
            'hit': int(hits > 0), 'fill': min(k, len(predicted)) / k,
            'raw_candidates': len(candidates), 'valid_candidates': valid,
            'conserved_candidates': conserved, 'ordered_unique_keys': predicted}
