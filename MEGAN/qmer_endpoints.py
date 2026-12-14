"""Full endpoint validation using the selected representation and train properties."""
import argparse
import collections
import gzip
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path

os.environ.setdefault('PROJECT_ROOT', str(Path(__file__).resolve().parent))
from qmer_prepare import rows, write, sha
from src.qmer.core import *
from src.feat.mol_graph import unravel_atom_features, unravel_bond_features

V, MODE = None, None


def init(v, mode):
    global V, MODE
    V, MODE = v, mode


def worker(row):
    out = {'node_number': row['node_number'], 'in_fit': row['in_fit'], 'passed': False}
    try:
        original = public.parse(row['canonical_unmapped_smiles'])
        out['pure_h_components'] = sorted(identity(f) for f in Chem.GetMolFrags(original, asMols=True)
                                           if all(a.GetAtomicNum() == 1 for a in f.GetAtoms()))
        # Already canonical endpoint. No need to rebuild the public input JSON here.
        m = Chem.Mol(original)
        if MODE == 'explicit':
            explicit_contract(m)
        else:
            m = fix_explicit_hs(m)
        for i, a in enumerate(m.GetAtoms(), 1):
            a.SetAtomMapNum(i)
        check_features(m, V)
        adj, nodes = graph(m, V)
        ar, nr = graph(m, V, ravel=True)
        nd = [len(V['props']['atom'][k]) + 1 for k in AK]
        bd = [len(V['props']['bond'][k]) + 1 for k in BK]
        equal = np.array_equal(nodes, np.moveaxis(unravel_atom_features(nr, nd), 0, -1)) and \
                np.array_equal(adj, np.moveaxis(unravel_bond_features(ar, bd), 0, -1))
        out.update(normalization_exact=identity(m) == identity(original), ravel_equal=bool(equal),
                   tensor_exact=identity(decode(m, adj, nodes, V, MODE)) == identity(original),
                   nodes=len(nodes))
        out['passed'] = all(out[k] for k in ('normalization_exact', 'ravel_equal', 'tensor_exact'))
    except Exception as exc:
        out['error'] = repr(exc)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True)
    p.add_argument('--properties', required=True)
    p.add_argument('--mode', choices=MODES, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    v = make_vocab(json.loads(Path(args.properties).read_text()))
    counts = collections.Counter()
    hydrogen_components = collections.Counter()
    stream = rows(args.source, 'endpoints')
    with mp.Pool(args.workers, initializer=init, initargs=(v, args.mode)) as pool, \
         gzip.open(out / 'endpoints.jsonl.gz', 'wt') as f:
        while True:
            block = list(itertools.islice(stream, 2000))
            if not block:
                break
            for result in pool.imap(worker, block, chunksize=50):
                counts['n'] += 1
                counts['passed'] += result['passed']
                counts['max_nodes'] = max(counts['max_nodes'], result.get('nodes', 0))
                hydrogen_components.update(result.get('pure_h_components', []))
                f.write(json.dumps(result) + '\n')
            write(out / 'progress.json', counts)
    if counts['n'] != 861888:
        raise ValueError('endpoint_count')
    write(out / 'summary.json', {'counts': counts, 'complete': True, 'mode': args.mode,
                                'pure_H_component_counts': hydrogen_components,
                                'properties_sha256': sha(args.properties)})
