"""Independent R-query shards; each query uses untouched native beam defaults."""
import argparse
import gzip
import json
import os
import time
from pathlib import Path
from evaluate import Predictor,write,sha,score_dataset

E=Path(__file__).resolve().parent

def run(a):
    root=Path(a.worker_dir);root.mkdir(parents=True,exist_ok=True)
    if a.mode=='score':
        from rdkit import RDLogger
        RDLogger.DisableLog('rdApp.*')
        start=time.time()
        for name in json.loads((E/'manifest.json').read_text())['datasets']:
            write(root/'progress.json',dict(phase='scoring',dataset=name,unix=time.time()))
            score_dataset(E/f'seed_{a.seed}',name)
        write(root/'completion.json',dict(success=True,elapsed_seconds=time.time()-start,unix=time.time()))
        return
    predictor=Predictor(a.seed)
    if a.mode=='probe':
        parent=root.parent
        first=json.loads((E/'inputs/id_test/pilot_queries.jsonl').read_text().splitlines()[0])
        predictor.one(first)
        write(root/'ready.json',dict(unix=time.time()))
        while not (parent/'go.json').exists():time.sleep(.2)
        stats={}
        for name in ['id_test','ood_size','ood_element']:
            write(root/(name+'_ready.json'),dict(unix=time.time()))
            while not (parent/(name+'_go.json')).exists():time.sleep(.2)
            rows=[json.loads(l) for l in (E/'inputs'/name/'pilot_queries.jsonl').read_text().splitlines()]
            rows=rows[a.index::a.workers]
            start=time.time();count_paths=0;statuses={}
            with gzip.open(root/(name+'_predictions.jsonl.gz'),'wt') as f:
                for row in rows:
                    out=predictor.one(row);f.write(json.dumps(out)+'\n');count_paths+=len(out['candidates'])
                    statuses[out['status']]=statuses.get(out['status'],0)+1
            stats[name]=dict(queries=len(rows),start_unix=start,end_unix=time.time(),completed_paths=count_paths,statuses=statuses)
            write(root/(name+'_done.json'),stats[name])
        write(root/'completion.json',dict(success=True,datasets=stats,peak_allocated_gib=predictor.torch.cuda.max_memory_allocated()/2**30))
        return
    seed_dir=E/f'seed_{a.seed}'
    for name,meta in predictor.manifest['datasets'].items():
        assert sha(E/'inputs'/name/'queries.jsonl')==meta['input_sha256']
        rows=[json.loads(l) for l in (E/'inputs'/name/'queries.jsonl').read_text().splitlines()]
        outdir=seed_dir/name;outdir.mkdir(parents=True,exist_ok=True)
        start=time.time();completed=0
        total=sum(len(rows[i:i+256]) for i in range(0,len(rows),256) if i//256%a.workers==a.index)
        for offset in range(0,len(rows),256):
            if offset//256%a.workers!=a.index:continue
            block=rows[offset:offset+256];dest=outdir/f'part_{offset//256:05d}.jsonl.gz'
            if dest.exists():
                with gzip.open(dest,'rt') as f:old=[json.loads(l)['query_id'] for l in f]
                assert old==[q['query_id'] for q in block]
                completed+=len(block);continue
            tmp=dest.with_name(dest.name+'.partial')
            with gzip.open(tmp,'wt') as f:
                for row in block:
                    value=predictor.one(row);f.write(json.dumps(value)+'\n');completed+=1
                    if completed%16==0:
                        write(root/'progress.json',dict(phase='inference',dataset=name,completed=completed,total=total,elapsed_seconds=time.time()-start,unix=time.time()))
            os.replace(tmp,dest)
        assert completed==total
        write(root/(name+'_done.json'),dict(queries=completed,elapsed_seconds=time.time()-start,unix=time.time()))
    write(root/'completion.json',dict(success=True,seed=a.seed,index=a.index,workers=a.workers,unix=time.time()))
    write(root/'progress.json',dict(phase='completed',unix=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=['probe','full','score'],required=True)
    p.add_argument('--index',type=int,default=0);p.add_argument('--workers',type=int,default=1)
    p.add_argument('--worker-dir',required=True);a=p.parse_args()
    try:run(a)
    except Exception as exc:
        write(Path(a.worker_dir)/'failure.json',dict(type=type(exc).__name__,error=str(exc),unix=time.time()))
        raise
