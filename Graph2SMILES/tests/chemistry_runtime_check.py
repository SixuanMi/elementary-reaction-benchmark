"""Run without Torch in the benchmark RDKit identity runtime."""
import sys,json,gzip,csv,itertools,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark_io import chemistry,endpoint,sha256,write_json


if __name__=='__main__':
    adapter=chemistry('2026.03.1')
    dataset=Path(sys.argv[1]);out=Path(sys.argv[2])
    spec=importlib.util.spec_from_file_location('original_adapter',dataset/'r_only_adapter.py')
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    n=0
    with gzip.open(dataset/'train.csv.gz','rt') as f:
        for row in itertools.islice(csv.DictReader(f),200):
            for side in ['R','P']:
                s=row[side+'_unmapped_smiles']
                expected=original.build_query_input(s)
                normalized,key=endpoint(adapter,s)
                assert normalized==expected['smiles'] and key==original.input_hash(expected)
                n+=1
    key=lambda s:endpoint(adapter,s)[1]
    assert key('CC')==key('[CH3][CH3]')
    assert key('C.C')!=key('C')
    assert key('[13CH4]')!=key('C')
    assert key('[CH3]')!=key('C')
    write_json(out,{'status':'PASS','rdkit':'2026.03.1','actual_train_endpoints_compared':n,
                   'original_adapter_sha256':sha256(dataset/'r_only_adapter.py'),
                   'scope':'first 200 train rows, no held-out reads; includes equivalent-H and isotope/radical fixtures'})
