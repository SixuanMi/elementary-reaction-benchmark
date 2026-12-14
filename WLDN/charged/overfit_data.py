"""Freeze a training prefix and audit its mapped labels under Core-input automorphisms."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from rdkit import rdBase

from . import core
from .edits import identity, parse_label


def sha(data):
    return hashlib.sha256(data).hexdigest()


def core_graph(reactant):
    record = core.prepare(reactant)
    with rdBase.BlockLogs():
        x, bond, atom_nb, bond_nb, deg, mask, pair = core.packed_inputs([record])
    sites = record.ids
    nodes = [(x[0, i].tobytes(), int(deg[0, i]), float(mask[0, i])) for i in range(len(sites))]
    edges = {}
    for i in range(len(sites)):
        for k in range(deg[0, i]):
            j = int(atom_nb[0, i, k, 1])
            if (i, j) in edges:
                raise ValueError("Duplicate neighbors in the Core reactant tensor")
            edges[i, j] = bond[0, bond_nb[0, i, k, 1]].tobytes()
    colors = []
    for i, a in enumerate(sites):
        colors.append([(pair[0, i, j].tobytes(), edges.get((i, j), b""),
                        record.orders.get(tuple(sorted((a, b))), 0.)) for j, b in enumerate(sites)])
    if any(colors[i][j] != colors[j][i] for i in range(len(sites)) for j in range(i)):
        raise ValueError("Asymmetric Core relation tensor")
    # Equitable refinement filters impossible assignments without excluding any
    # automorphism. The subsequent bijection checks every colored pair exactly.
    def compress(signatures):
        keys = {}
        return [keys.setdefault(key, len(keys)) for key in signatures]

    classes = compress(nodes)
    while True:
        refined = compress([(c, tuple(sorted((v, classes[j]) for j, v in enumerate(colors[i]))))
                            for i, c in enumerate(classes)])
        if refined == classes:
            return sites, classes, colors
        classes = refined


class SearchLimit(Exception):
    pass


def symmetry(reactant, edits, max_states=100000):
    sites, classes, colors = core_graph(reactant)
    position = {site: i for i, site in enumerate(sites)}
    domains = [[j for j, d in enumerate(classes) if d == c] for c in classes]
    states = 0

    def extend(mapping):
        nonlocal states
        states += 1
        if states > max_states:
            raise SearchLimit
        if len(mapping) == len(sites):
            return mapping
        used = set(mapping.values())
        choices = []
        for i, domain in enumerate(domains):
            if i in mapping:
                continue
            options = [j for j in domain if j not in used and
                       all(colors[i][a] == colors[j][b] for a, b in mapping.items())]
            if not options:
                return None
            choices.append((len(options), i, options))
        _, i, options = min(choices)
        for j in options:
            result = extend({**mapping, i: j})
            if result is not None:
                return result
        return None

    def audit(actions, kind):
        positive = set(actions)
        for action in actions:
            originals = [position[i] for i in action[:-1]]
            if kind == "charges":
                moves = ((v,) for v in domains[originals[0]])
            else:
                a, b = originals
                moves = ((u, v) for u in domains[a] for v in domains[b]
                         if u != v and colors[a][b] == colors[u][v])
            for new in moves:
                image = (*sorted(sites[v] for v in new), action[-1])
                if image in positive:
                    continue
                permutation = extend(dict(zip(originals, new)))
                if permutation is not None:
                    mapped = [[sites[i], sites[j]] for i, j in sorted(permutation.items()) if i != j]
                    return {"status": "conflict", "positive": action, "symmetry_equivalent_negative": image,
                            "map_permutation_moved_sites": mapped}
        return {"status": "invariant"}

    result = {}
    for kind, actions in (("bonds", edits.bonds), ("charges", edits.charges)):
        try:
            result[kind] = audit(actions, kind)
        except SearchLimit:
            result[kind] = {"status": "indeterminate_search_limit"}
    result["mapping_search_states"] = states
    result["invariant"] = all(result[t]["status"] == "invariant" for t in ("bonds", "charges"))
    return result


def manifest_for(out, chosen, common, rule):
    training = b"".join(raw for raw, _, _ in chosen)
    reactants = "".join(r + "\n" for _, r, _ in chosen).encode()
    (out / "train.proc").write_bytes(training)
    (out / "reactants.smi").write_bytes(reactants)
    rows = [detail for _, _, detail in chosen]
    duplicates = defaultdict(list)
    for row in rows:
        duplicates[row["canonical_reactant"]].append(row["source_row_1based"])
    delta = Counter(q for row in rows for _, q in row["edits"]["charges"])
    order = Counter(b for row in rows for _, _, b in row["edits"]["bonds"])
    manifest = {
        **common, "selection": rule, "row_count": len(rows),
        "sha256": {"train.proc": sha(training), "reactants.smi": sha(reactants)},
        "distinct_canonical_inputs": len(duplicates),
        "duplicate_canonical_groups": [ids for ids in duplicates.values() if len(ids) > 1],
        "rows_with_charge": sum(bool(r["edits"]["charges"]) for r in rows),
        "charge_delta_counts": dict(delta), "charge_actions": sum(delta.values()),
        "bond_target_order_counts": dict(order), "bond_actions": sum(order.values()),
        "symmetry_counts": {t: dict(Counter(r["symmetry"][t]["status"] for r in rows))
                            for t in ("bonds", "charges")},
        "all_label_invariant_rows": sum(r["symmetry"]["invariant"] for r in rows), "rows": rows,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {k: manifest[k] for k in ("row_count", "distinct_canonical_inputs", "rows_with_charge",
                                       "charge_actions", "bond_actions", "symmetry_counts", "all_label_invariant_rows")}


def prepare(source, out, count, clear):
    if min(count, clear) < 1:
        raise ValueError("Both requested sample sizes must be positive")
    # Only training records and the training section of the source manifest are used.
    metadata = json.loads((source / "manifest.json").read_bytes())
    train_meta = metadata["splits"]["train"]
    data = (source / "train.proc").read_bytes()
    train_hash = sha(data)
    if train_hash != train_meta["sha256"]:
        raise ValueError("Frozen training file differs from its manifest")
    lines = data.splitlines(keepends=True)
    ids = train_meta.get("ids")
    if len(lines) != train_meta["rows"] or (ids is not None and len(ids) != len(lines)):
        raise ValueError("Training row counts differ from frozen manifest")
    prefix, controls = [], []
    offset = 0
    for i, raw in enumerate(lines):
        reaction, label = raw.decode().split()
        reactant, _, _ = reaction.split(">")
        edits = parse_label(label)
        result = symmetry(reactant, edits)
        detail = {"source_row_1based": i + 1, "source_byte_offset_0based": offset,
                  "line_sha256": sha(raw), "mapped_reactant_sha256": sha(reactant.encode()),
                  "original_id": ids[i] if ids is not None else None, "canonical_reactant": identity(reactant),
                  "edits": edits.as_dict(), "symmetry": result}
        entry = raw, reactant, detail
        if len(prefix) < count:
            prefix.append(entry)
        if result["invariant"] and len(controls) < clear:
            controls.append(entry)
        offset += len(raw)
        if len(prefix) == count and len(controls) == clear:
            break
    if len(prefix) != count or len(controls) != clear:
        raise ValueError(f"Available training records yielded {len(prefix)} prefix and {len(controls)} controls")
    common = {
        "source_train": str((source / "train.proc").resolve()), "source_train_sha256": train_hash,
        "source_train_rows": len(lines), "source_manifest": str((source / "manifest.json").resolve()),
        "upstream_fixture_source": metadata.get("source"), "upstream_train_sha256": train_meta.get("source_sha256"),
        "highest_source_row_audited": i + 1, "rdkit": rdBase.rdkitVersion,
        "canonical_identity": "Map- and stereo-cleared project identity, all explicit H and fragments retained.",
        "symmetry_method": "Exact bijections of the mapped-reactant graph considered without map identities. "
            "Node colors preserve the actual 91 Core atom features, degree and mask. Pair colors preserve "
            "the ten binary features, neighbor/bond-feature incidence and input bond order. A conflict "
            "witness maps a positive labeled action to an unlabeled action of the same type. Invariance "
            "is established only after ruling out all such witnesses. Limit 100000 search states per row.",
        "interpretation": "A conflict prevents strict threshold logits from selecting the exact mapped labels "
            "under exact equivariance. Index-based tie-breaking, caps and floating-point effects can break ties. "
            "An invariant label need not be learnable by this finite-depth model. Symmetry-related mapped edits "
            "can yield the same map-free product.",
    }
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "data"
        staging.mkdir()
        main_stats = manifest_for(staging, prefix, common, f"First {count} training rows, in order, unfiltered.")
        (staging / "clear").mkdir()
        clear_stats = manifest_for(staging / "clear", controls, common,
                                   f"First {clear} training rows with invariant B and Q labels, in source order.")
        staging.rename(out)
    print(json.dumps({"unfiltered": main_stats, "clear": clear_stats,
                      "clear_source_rows": [v[2]["source_row_1based"] for v in controls]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--clear", type=int, default=4)
    args = parser.parse_args()
    sys.path.insert(0, os.environ.get("COLEY_RUNTIME", str(core.DEFAULT_COLEY)))
    prepare(args.source, args.out, args.count, args.clear)


if __name__ == "__main__":
    main()
