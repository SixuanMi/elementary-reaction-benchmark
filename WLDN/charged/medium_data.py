"""Freeze dispersed, query-disjoint QMER train/validation subsets for Coley."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from rdkit import rdBase
from .edits import identity, parse, parse_label

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def reaction(line):
    smiles, label = line.split()
    r, p = smiles.split('>>')
    return r, p, label


def sample(source, count, meta, seed, excluded):
    # Sampling across the complete original file avoids prefix/order effects.
    indices = random.Random(seed).sample(range(1, meta['rows'] + 1), min(meta['rows'], 2 * count + 128))
    wanted = set(indices)
    lines = {}
    total = 0
    h = hashlib.sha256()
    with source.open('rb') as f:
        for total, line in enumerate(f, 1):
            h.update(line)
            if total in wanted:
                lines[total] = line.decode().rstrip('\n')
    if total != meta['rows'] or h.hexdigest() != meta['sha256'] or meta['failed'] != 0:
        raise ValueError(f'Full split differs from frozen preparation {source}')
    rows, selected, skipped = [], set(), Counter()
    for idx in indices:
        line = lines[idx]
        r, _, _ = reaction(line)
        key = identity(r)
        if key in excluded:
            skipped['prior_split_or_smoke'] += 1
        elif key in selected:
            skipped['within_split_duplicate'] += 1
        else:
            rows.append((idx, line))
            selected.add(key)
            if len(rows) == count:
                return rows, selected, dict(skipped)
    raise ValueError('Insufficient distinct queries in fixed oversample')


def write_split(out, name, rows):
    proc, smi = (out / (name + ext) for ext in ('.proc', '.smi'))
    atoms, bonds, charges = Counter(), Counter(), Counter()
    with proc.open('w') as p, smi.open('w') as s:
        for _, line in rows:
            r, _, label = reaction(line)
            e = parse_label(label)
            atoms[parse(r).GetNumAtoms()] += 1
            bonds[len(e.bonds)] += 1
            charges[len(e.charges)] += 1
            p.write(line + '\n')
            s.write(r + '\n')
    return dict(rows=len(rows), source_rows=[i for i, _ in rows], proc_sha256=digest(proc),
                smi_sha256=digest(smi), atoms=dict(sorted(atoms.items())),
                bond_edits=dict(sorted(bonds.items())), charge_sites=dict(sorted(charges.items())),
                with_charge=len(rows)-charges[0])


def references(source, rows, out, expected):
    ids = source / 'val.ids.jsonl.gz'
    targets = {i: reaction(line) for i, line in rows}
    selected_ids = {}
    with gzip.open(ids, 'rb') as f:
        for idx, record in enumerate(f, 1):
            if idx in targets:
                selected_ids[idx] = json.loads(record)['R_endpoint_id']
    by_id = {selected_ids[idx]: identity(r) for idx, (r, _, _) in targets.items()}
    if len(by_id) != len(rows):
        raise ValueError('Duplicate validation query endpoints')
    products = defaultdict(lambda: defaultdict(list))
    end = 0
    with gzip.open(ids, 'rb') as f, (source / 'val.proc').open('rb') as p:
        for end, (meta, line) in enumerate(zip_longest(f, p), 1):
            if meta is None or line is None:
                raise ValueError('Validation row alignment failed')
            key = json.loads(meta)['R_endpoint_id']
            if key in by_id:
                r, product, _ = reaction(line.decode())
                if identity(r) != by_id[key]:
                    raise ValueError(f'Endpoint/graph mismatch at validation row {end}')
                products[key][identity(product)].append(end)
    if end != expected:
        raise ValueError('Inconsistent validation source length')
    path = out / 'val.references.jsonl'
    distribution = Counter()
    with path.open('w') as f:
        for row, line in rows:
            r, p, _ = reaction(line)
            key = selected_ids[row]
            ref = products[key]
            if row not in ref[identity(p)]:
                raise ValueError('Sampled product absent from its references')
            distribution[len(ref)] += 1
            record = dict(reactant=r, R_endpoint_id=key, query_source_row=row,
                          products=sorted(ref), source_rows_by_product=dict(ref))
            f.write(json.dumps(record, sort_keys=True) + '\n')
    return dict(queries=len(rows), sha256=digest(path), val_ids_sha256=digest(ids),
                full_validation_rows=end, reference_product_counts=dict(sorted(distribution.items())),
                total_products=sum(n*c for n,c in distribution.items()),
                matching_source_rows=sum(len(v) for ref in products.values() for v in ref.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT.parent / 'WLDN/runs/fulltrain_20261106')
    parser.add_argument('--old', type=Path, default=ROOT / 'data/qmer_charge_smoke_20261127')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261127)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    meta = json.loads((args.source / 'preparation.json').read_text())
    if not meta['passed'] or rdBase.rdkitVersion != '2026.03.1':
        raise ValueError('Requires accepted QMER splits and project RDKit 2026.03.1')
    old = {k: {identity(r) for r in (args.old / (k + '.smi')).read_text().splitlines()}
           for k in ('train', 'val')}
    old_queries = old['train'] | old['val']
    train, tr, train_skips = sample(args.source/'train.proc', 8192, meta['splits']['train'], args.seed, old_queries)
    val, va, val_skips = sample(args.source/'val.proc', 512, meta['splits']['val'], args.seed+1, old_queries | tr)
    rank_indices = random.Random(args.seed+2).sample(range(len(train)), 2048)
    rank = [train[i] for i in rank_indices]
    with TemporaryDirectory(dir=out.parent) as work:
        stage = Path(work)/'frozen'
        stage.mkdir()
        splits = {k: write_split(stage, k, v) for k,v in [('train',train),('val',val),('rank_train',rank)]}
        splits['rank_train']['train_subset_rows'] = [i+1 for i in rank_indices]
        overlap = {k: {s: len(keys & other) for s,other in old.items()} for k,keys in [('train',tr),('val',va)]}
        overlap['train_vs_val'] = len(tr & va)
        assert not any(tr & va) and not (old_queries & (tr | va))
        manifest = dict(rdkit=rdBase.rdkitVersion, seed=args.seed, source=str(args.source.resolve()),
                        preparation_sha256=digest(args.source/'preparation.json'),
                        source_splits={s:meta['splits'][s] for s in ('train','val')},
                        source_script_sha256=digest(Path(__file__)), splits=splits,
                        prior_smoke_root=str(args.old.resolve()), old_queries={s:len(v) for s,v in old.items()},
                        query_overlap=overlap, skipped={'train':train_skips,'val':val_skips},
                        sampling='Uniform row-priority without replacement; first eligible distinct reactants per split. One-based source rows; no charge or product filtering.',
                        references=references(args.source,val,stage,meta['splits']['val']['rows']))
        (stage/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        stage.rename(out)
    print(json.dumps({k: len(v) for k,v in [('train',train),('val',val),('rank_train',rank)]}), flush=True)
    print(manifest['references'], manifest['query_overlap'], flush=True)


if __name__ == '__main__':
    main()
