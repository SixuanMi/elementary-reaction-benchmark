"""Create one validation-mode input index per formal split; labels are scoring-only."""
import csv
import gzip
import importlib.util
import sys
from functools import lru_cache
from types import SimpleNamespace
from rdkit import Chem
from charged import full_rank_data as data
from gate import OUT, TRAIN, SIZES, Path, read, require_frozen_selection

def make_index(name):
    require_frozen_selection()
    data.runtime()
    import os
    base = Path(os.environ.get('QMER_DATA_DIR', str(Path(__file__).resolve().parents[2] / 'data')))
    cache = OUT / name
    cache.mkdir(exist_ok=True)
    if name == 'ID':
        val_path = Path(read(TRAIN/'cache/manifest.json')['splits']['val']['source']['path'])
        proc = val_path.with_name('test.proc')
    else:
        folder = base/'ood/Reaction-QM_OOD_20kR_intact_formula_20261109'
        src = folder / (name.lower().replace('-','_') + '.csv.gz')
        adapter_path = Path(os.environ.get('QMER_ADAPTER_PATH', str(Path(__file__).resolve().parents[3] / 'shared/r_only_adapter.py')))
        spec = importlib.util.spec_from_file_location('release_adapter', adapter_path)
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        @lru_cache(maxsize=25000)
        def mapped(smiles):
            mol = adapter.parse(adapter.build_query_input(smiles)['smiles'])
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(atom.GetIdx()+1)
            return Chem.MolToSmiles(mol, canonical=False,isomericSmiles=True,allHsExplicit=True)
        proc = cache/'input.proc'
        tmp = proc.with_suffix('.partial')
        if not proc.exists():
            with gzip.open(src,'rt',newline='') as f, tmp.open('w') as out:
                for row in csv.DictReader(f):
                    print(mapped(row['R_unmapped_smiles'])+'>>'+row['P_smiles'], '-', file=out)
            tmp.replace(proc)
    seed = read(TRAIN/'cache/manifest.json')['seed']
    meta = data.index_split(SimpleNamespace(val=proc,cache=cache,seed=seed,queries_per_shard=128),'val')
    assert (meta['rows'],meta['queries']) == SIZES[name], (name,meta)
    manifest = read(TRAIN/'cache/manifest.json')
    manifest['splits'] = {'val':meta}
    data.bind(cache/'manifest.json',manifest)

if __name__ == '__main__':
    make_index(sys.argv[1])
