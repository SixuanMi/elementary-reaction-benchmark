"""Read-only SQLite cache, keyed by exact fixed R-only mapped input.
Arrays: node[N,7], node_observed[N,7], mayer[N,N], pair_observed[N,N],
same_fragment[N,N]. Float32 values standardized using train-only statistics.
A manifest is mandatory; absence of a key is an error, never an all-zero R.
"""
import io,json,os,sqlite3
from functools import lru_cache
import numpy as np
import torch

@lru_cache(maxsize=8)
def connection(path,pid):
    con=sqlite3.connect('file:'+os.path.abspath(path)+'?mode=ro',uri=True)
    row=con.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()
    if row is None:raise ValueError('Missing quantum cache manifest')
    m=json.loads(row[0])
    if m.get('schema')!='flower-quantum-seven-v1' or not m.get('ready'):
        raise ValueError('Quantum cache is not ready')
    if m.get('node_features')!=['mulliken_charge','d4_alpha','population_s','population_p','population_d','local_softness_plus','local_softness_minus']:
        raise ValueError('Feature order mismatch')
    if m.get('normalizer_fit_split')!='train':raise ValueError('Normalizer must be fit on train only')
    return con

@lru_cache(maxsize=2048)
def record(path,pid,smi):
    row=connection(path,pid).execute('SELECT arrays FROM features WHERE r_smiles=?',(smi,)).fetchone()
    if row is None:raise KeyError('R is missing from quantum cache: '+smi)
    with np.load(io.BytesIO(row[0]),allow_pickle=False) as z:
        out=[np.array(z[k]) for k in ['node','node_observed','mayer','pair_observed','same_fragment']]
    n=len(out[0]);assert out[0].shape==out[1].shape==(n,7)
    assert all(x.shape==(n,n) for x in out[2:])
    assert all(np.isfinite(x).all() for x in out)
    assert np.allclose(out[2],out[2].T,atol=1e-6)
    assert np.array_equal(out[3],out[3].T) and np.array_equal(out[4],out[4].T)
    return out

def load_batch(path,smiles,max_len):
    if not path:raise ValueError('FLOWER_QUANTUM_CACHE must be set')
    batch=[[] for _ in range(5)]
    for smi in smiles:
        arrays=record(path,os.getpid(),smi);n=len(arrays[0]);assert n<=max_len
        for i,x in enumerate(arrays):
            pad=((0,max_len-n),(0,0)) if i<2 else ((0,max_len-n),(0,max_len-n))
            batch[i].append(np.pad(x,pad))
    return tuple(torch.from_numpy(np.stack(v)).to(torch.float32 if i in (0,2) else torch.bool) for i,v in enumerate(batch))
