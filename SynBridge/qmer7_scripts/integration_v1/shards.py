"""Iterate compact cache shards, with deterministic resume at an epoch/row cursor."""
import json
from pathlib import Path
import numpy as np
import torch
from qmer import batch,get_element_type

def unpack(atoms):
    a=torch.from_numpy(atoms.astype(np.int64))
    n=len(a)
    types=torch.tensor([get_element_type(int(z)) for z in a[:,0]])
    item=dict(elements=a[:,0],padding_masks=torch.zeros(n,dtype=torch.bool),
              reactant_flags=torch.ones(n,dtype=torch.long))
    for prefix,j in [('reactant',1),('product',9)]:
        item.update({prefix+'_elements':a[:,0],prefix+'_element_types':types,
                     prefix+'_bonds':a[:,j+2:j+8],prefix+'_charges':a[:,j],
                     prefix+'_segments':a[:,j+1],prefix+'_aromas':torch.zeros(n,dtype=torch.long),
                     prefix+'_masks':torch.zeros(n,dtype=torch.bool)})
    return item

def read_epoch(cache,split,epoch,seed,skip=0):
    meta=json.loads((cache/'summary.json').read_text())[split]
    shards=sorted((cache/split).glob('*.npz'))
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch]))
    if split=='train':rng.shuffle(shards)
    count=0
    for file in shards:
        with np.load(file,allow_pickle=False) as shard:
            offsets=shard['offsets']; indices=np.arange(len(offsets)-1)
            if split=='train':rng.shuffle(indices)
            if count+len(indices)<=skip:
                count+=len(indices);continue
            atoms=shard['atoms']
            for i in indices[max(0,skip-count):]:
                yield unpack(atoms[offsets[i]:offsets[i+1]])
            count+=len(indices)
    if count!=meta.get('stored',meta['exact']):raise ValueError('cache row count mismatch')

if __name__=='__main__':
    from qmer import WORK,ID,supervised
    import csv,gzip
    cache=WORK/'id_cache_check_64'
    for split in ['train','val']:
        rows=list(read_epoch(cache,split,1,42))
        restored=list(read_epoch(cache,split,1,42,skip=17))
        assert len(restored)==47 and all(torch.equal(x[k],y[k]) for x,y in zip(rows[17:],restored) for k in x)
    with gzip.open(ID/'val.csv.gz','rt') as f:
        for row,item in zip(csv.DictReader(f),rows):
            reference=supervised(row)
            assert all(torch.equal(reference[k],item[k]) for k in reference)
    print('PASS: 64 validation tensors identical; seeded train/val cursor restore passed')
