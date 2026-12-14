"""Cross-check complete cache contents and independent scoring before releasing a benchmark."""
import csv,gzip,json,hashlib,random,tempfile
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from qmer import WORK,ID,OOD,supervised
from cache import sha
from shards import unpack
from prepare_eval import EXPECTED
from score import score

def check_cache():
    root=WORK/'id_cache_v1';summary=json.loads((root/'summary.json').read_text())
    for split in ['train','val']:
        cursor=kept=0;sample={}
        for file in sorted((root/split).glob('*.json')):
            record=json.loads(file.read_text())
            assert cursor==record['start']
            path=file.with_suffix('.npz')
            assert sha(path)==record['sha256']
            with np.load(path,allow_pickle=False) as data:
                indices=data['source_row'];offsets=data['offsets']
                assert len(offsets)==len(indices)+1 and offsets[0]==0 and np.all(np.diff(offsets)>0)
                assert len(indices)==record['exact']
                if len(indices):assert np.all(np.diff(indices)>0) and indices[0]>=cursor and indices[-1]<cursor+record['rows']
                atoms=data["atoms"]
                assert atoms.ndim==2 and atoms.shape==(offsets[-1],17) and atoms.dtype==np.int16
                missing=[e[0] for e in record["failures"]]
                assert sorted([*indices,*missing])==list(range(cursor,cursor+record["rows"]))
                if len(indices) and (not sample or random.Random(cursor).random()<.008):
                    sample[int(indices[0])]=unpack(atoms[:offsets[1]])
            assert record['rows']==len(indices)+len(record['failures'])
            cursor+=record['rows'];kept+=len(indices)
        assert (cursor,kept)==(summary[split]['rows'],summary[split]['exact'])
        with gzip.open(ID/(split+'.csv.gz'),'rt') as f:
            for idx,row in enumerate(csv.DictReader(f)):
                if idx in sample:
                    ex=supervised(row);assert all(torch.equal(v,sample[idx][k]) for k,v in ex.items())
                    del sample[idx]
                    if not sample:break
        assert not sample
    return summary

def check_eval():
    root=WORK/'eval_v1';summary=json.loads((root/'counts.json').read_text())
    for split,(n,m) in EXPECTED.items():
        x=summary[split];assert (x['queries'],x['labels'])==(n,m)
        assert all(sha(root/file)==digest for file,digest in x['files'].items())
        assert len(json.loads((root/(split+'.exceptions.json')).read_text()))==x['R_encoding_failures']
    # Hand-constructed answers over real validation gold labels; independent non-model scoring check.
    with gzip.open(root/'val.gold.jsonl.gz','rt') as f:
        a,b=[json.loads(next(f)) for _ in range(2)]
    with tempfile.NamedTemporaryFile('w',dir=root) as f:
        f.write(json.dumps({'R_id':a['R_id'],'products':[a['products'][0]]})+'\n')
        f.write(json.dumps({'R_id':b['R_id'],'products':[]})+'\n');f.flush()
        result=score('val',f.name,klist=(1,),limit=2)
    assert result['labels']==len(a['products'])+len(b['products'])
    assert result['metrics'][1]['query_hit']==.5
    assert result['metrics'][1]['micro_recall']==1/result['labels']
    assert result['metrics'][1]['macro_recall']==.5/len(a['products'])
    return summary

if __name__=='__main__':
    torch.set_num_threads(1)
    report=dict(cache=check_cache(),eval=check_eval(),integrity_checks='passed')
    heldout=json.loads((WORK/'heldout_replay_v1.json').read_text())
    for split in ('test','ood_size','ood_element'):
        rec=heldout[split]
        root=ID if split=='test' else OOD
        assert rec['source_sha256']==sha(root/(split+'.csv.gz'))
        assert rec['rows']==EXPECTED[split][1]==rec['exact']+len(rec['exceptions'])
    report['heldout']={s:{'rows':v['rows'],'exact':v['exact'],'excluded':len(v['exceptions'])} for s,v in heldout.items()}
    (WORK/'verified_data_v1.json').write_text(json.dumps(report,indent=2))
