"""R-only search over connected bond subsets and conserved atom-charge assignments."""

from collections import Counter, defaultdict
from heapq import heappush, heapreplace, nlargest
import math

from .edits import CHARGE_DELTAS, MAX_BONDS, MAX_CHARGES, Edits


def round_robin(families):
    active = [iter(f) for f in families]
    while active:
        remaining = []
        for family in active:
            item = next(family, None)
            if item is not None:
                yield item
                remaining.append(family)
        active = remaining


def balanced_charge_hypotheses(qscores, top_k=8):
    """Empty, global top K nonempty balanced sets, then the best of each missing size.

    A DP state is (number edited, signed sum). A new atom can be skipped or
    assigned exactly one of its six deltas. Retaining K paths per state suffices
    for the global top K under additive logits, including unequal magnitudes.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive")
    by_delta = defaultdict(list)
    for (site, delta), score in qscores.items():
        if site <= 0 or delta not in CHARGE_DELTAS or not math.isfinite(score):
            raise ValueError("Invalid charge action or logit")
        by_delta[delta].append((score, site))
    by_site = defaultdict(list)
    for delta, rows in by_delta.items():
        # At most six better sites can already be occupied by a seven-edit
        # solution. Beyond this prefix, K distinct substitutions dominate it.
        for score, site in sorted(rows, key=lambda v: (-v[0], v[1]))[:top_k + MAX_CHARGES - 1]:
            by_site[site].append((delta, score))

    indexed = [None]
    radix = 1 + sum(map(len, by_site.values()))
    states = {(0, 0): [(0., 0)]}
    for site in sorted(by_site):
        choices = []
        for delta, score in sorted(by_site[site]):
            choices.append((delta, score, len(indexed)))
            indexed.append((site, delta))
        pending = {key: paths.copy() for key, paths in states.items()}
        for (count, net), paths in states.items():
            if count == MAX_CHARGES:
                continue
            for delta, score, action_id in choices:
                total = net + delta
                if abs(total) > 3 * (MAX_CHARGES - count - 1):
                    continue
                dest = pending.setdefault((count + 1, total), [])
                dest.extend((value + score, code * radix - action_id) for value, code in paths)
        states = {key: nlargest(top_k, paths) for key, paths in pending.items()}

    def unpack(code):
        actions = []
        code = -code
        while code:
            code, action = divmod(code, radix)
            actions.append(indexed[action])
        return tuple(reversed(actions))

    per_size = [states[k, 0] for k in range(2, MAX_CHARGES + 1) if (k, 0) in states]
    best = nlargest(top_k, (p for group in per_size for p in group))
    return [()] + list(dict.fromkeys(unpack(code) for _, code in best + [g[0] for g in per_size]))


def connected_bond_groups(proposals, per_size=24):
    """Connected, site-compatible subsets of up to 16 scored 1-based proposals.

    Keep the highest-prior per_size options per cardinality after counting every
    structural subset. Chemical validity is evaluated only after attaching Q.
    """
    proposals = list(proposals)[:16]
    n = len(proposals)
    sites = [row[:2] for row in proposals]
    links = [sum(1 << j for j in range(n) if a in sites[j] or b in sites[j]) for a,b in sites]
    clashes = [sum(1 << j for j in range(n) if pair == sites[j]) for pair in sites]
    heaps = defaultdict(list)
    counts = Counter()
    seen = bytearray(1 << n)
    stack = []
    for i, (*_, score) in enumerate(proposals):
        mask = 1 << i
        seen[mask] = 1
        stack.append((mask, links[i], clashes[i], 1, score))
    while stack:
        mask, adjacent, blocked, size, score = stack.pop()
        counts[size] += 1
        entry = (score, -mask)
        heap = heaps[size]
        if len(heap) < per_size:
            heappush(heap, entry)
        elif entry > heap[0]:
            heapreplace(heap, entry)
        if size == MAX_BONDS:
            continue
        remaining = adjacent & ~blocked
        while remaining:
            bit = remaining & -remaining
            remaining ^= bit
            new = mask | bit
            if not seen[new]:
                seen[new] = 1
                j = bit.bit_length() - 1
                stack.append((new, adjacent | links[j], blocked | clashes[j], size + 1, score + proposals[j][3]))
    by_size = []
    for size, heap in sorted(heaps.items()):
        group = []
        for score, neg_mask in sorted(heap, reverse=True):
            moves = tuple(sorted(proposals[i][:3] for i in range(n) if -neg_mask & (1 << i)))
            group.append((score, moves))
        by_size.append(group)
    return by_size, counts


def charge_pairs(sites, qscores, partners):
    """Score balanced +/- pairs by magnitude, keeping both transfer directions."""
    groups = defaultdict(dict)
    for i in sites:
        for d in CHARGE_DELTAS:
            if (i, d) not in qscores:
                continue
            for j in set(partners[-d]).union(sites):
                if i == j or (j, -d) not in qscores:
                    continue
                q = tuple(sorted(((i, d), (j, -d))))
                groups[j in sites, abs(d)][q] = qscores[i, d] + qscores[j, -d]
    ordered = []
    for is_local in (True, False):
        levels = []
        for mag in (1, 2, 3):
            scores = groups[is_local, mag]
            levels.append(sorted(scores, key=lambda q: (-scores[q], q))[:8])
        # Start with the two best unit transfers before exploring larger magnitudes.
        ordered.append(list(dict.fromkeys([*levels[0][:2], *round_robin(levels)])))
    return ordered


def weakening_doubles(weakening, bscores):
    """Adjacent changes on distinct existing bonds, ordered by their Core logits."""
    pairs = []
    for pos, left in enumerate(weakening):
        for right in weakening[pos+1:]:
            if left[:2] != right[:2] and set(left[:2]).intersection(right[:2]):
                moves = tuple(sorted((left, right)))
                pairs.append((bscores[left] + bscores[right], moves))
    return [moves for _, moves in sorted(pairs, key=lambda p: (-p[0], p[1]))[:24]]


def variations(direct, bscores, qscores, reactant, smiles, native_stats):
    """Protect direct/identity, then give each B a bounded list of balanced Qs."""
    del smiles  # The mapped Mol already carries the R-only bond inventory.
    trials = {}
    native_stats.update(bond_charge_trials=[], bond_only_valence_filter=False, q_top_k=8,
                        b_retained_per_size=100, q_max_sites=MAX_CHARGES)
    seen = set()

    def trial(edit):
        if edit in seen:
            return False
        seen.add(edit)
        row = trials.get(edit.bonds)
        if row is None:
            row = {"bonds": [list(b) for b in edit.bonds], "assignments": 0, "nonempty": 0, "empty": False}
            trials[edit.bonds] = row
            native_stats["bond_charge_trials"].append(row)
        row["assignments"] += 1
        row["nonempty"] += bool(edit.charges)
        row["empty"] |= not edit.charges
        return True

    for edit in (direct, Edits()):
        if trial(edit):
            yield edit

    existing = {tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()))):
                b.GetBondTypeAsDouble() for b in reactant.GetBonds()}
    ranked_b = sorted(bscores, key=lambda b: (-bscores[b], b))
    changed = [b for b in ranked_b if b[2] != existing.get(b[:2], 0.)]
    weakening = [b for b in changed if b[2] < existing.get(b[:2], 0.)][:16]
    core = [(*b, bscores[b]) for b in changed[:16]]
    groups, counts = connected_bond_groups(core, per_size=100)
    native_stats["valid_bond_sets"] = sum(counts.values())  # structural validity only
    native_stats["structural_bond_sets"] = sum(counts.values())
    native_stats["max_bonds"] = max(counts, default=0)
    native_stats["weakening_single_options"] = len(weakening)
    best_first = sorted((entry for g in groups for entry in g), key=lambda e: (-e[0], e[1]))
    size_first = round_robin(groups)
    ordered = [direct.bonds, ()]
    families = [[(b,) for b in weakening], [edits for _, edits in best_first],
                weakening_doubles(weakening, bscores), [edits for _, edits in size_first],
                [(b,) for b in changed[:30]]]
    ordered.extend(round_robin(families))
    ordered = list(dict.fromkeys(ordered))

    global_q = balanced_charge_hypotheses(qscores)
    ranked_q = sorted(qscores, key=lambda q: (-qscores[q], q))
    partners = {d: [i for i, delta in ranked_q if delta == d][:8] for d in CHARGE_DELTAS}
    top_sites = {i for ids in partners.values() for i in ids}
    pure_pairs, _ = charge_pairs(top_sites, qscores, partners)
    native_stats["global_charge_hypotheses"] = len(global_q)
    native_stats["global_charge_sizes"] = sorted({len(q) for q in global_q})
    # Decode several short alternatives across a wide set of B first. A long
    # series of Q repairs for one high-scoring invalid B can consume the budget.
    for start in range(0, len(ordered), 24):
        schedules = []
        for b in ordered[start:start+24]:
            sites = {i for x,y,_ in b for i in (x,y)}
            anchored, remote = charge_pairs(sites, qscores, partners) if b else (pure_pairs, [])
            charges = [(), *global_q[1:2], *anchored[:2], *global_q[2:3]]
            charges.extend(round_robin([anchored[2:], global_q[3:], remote, pure_pairs]))
            schedules.append((b, list(dict.fromkeys(charges))))
        # The first three assignments include the empty state and two distinct
        # nonempty repairs when available; later rounds vary sign, magnitude
        # and cardinality across B before opening the next window.
        for b, options in schedules:
            for q in options[:3]:
                edit = Edits(b, q)
                if trial(edit):
                    yield edit
        for col in range(3, max(len(opts) for _, opts in schedules)):
            for b, options in schedules:
                if col < len(options):
                    edit = Edits(b, options[col])
                    if trial(edit):
                        yield edit
