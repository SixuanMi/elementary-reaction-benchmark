"""Score a complete stream of per-query ranked canonical product lists including empty predictions."""
import argparse,csv,gzip,itertools,json
from pathlib import Path
from qmer import ID,OOD,WORK

def locations(split):
    if split not in ('val','test','ood_element','ood_size'):raise ValueError(split)
    root=OOD if split.startswith('ood') else ID
    return root,root/(split+'_queries.jsonl.gz')

def query_inputs(split):
    locations(split)
    with gzip.open(WORK/'eval_v1'/(split+'.inputs.jsonl.gz'),'rt') as f:
        for line in f:
            q=json.loads(line)
            yield q['R_id'],q['R']

def score(split,path,klist=(1,5,10,50,128),limit=None):
    locations(split)
    queries=WORK/'eval_v1'/(split+'.gold.jsonl.gz')
    totals={k:[0,0.,0] for k in klist}
    count=nlabels=0
    with gzip.open(queries,'rt') as gold,open(path) as pred:
        for line,answer in itertools.zip_longest(itertools.islice(gold,limit),pred):
            if line is None or answer is None:raise ValueError('Incomplete or extra query predictions')
            q,p=json.loads(line),json.loads(answer)
            if q['R_id']!=p['R_id']:raise ValueError('Query order or identity mismatch')
            ref=set(q['products'])
            assert len(ref)==len(q['products'])>0
            ranked=p['products']
            if len(ranked)!=len(set(ranked)):raise ValueError('Duplicate candidate')
            for k in totals:
                hits=len(set(ranked[:k]) & ref)
                totals[k][0]+=hits;totals[k][1]+=hits/len(ref);totals[k][2]+=bool(hits)
            count+=1;nlabels+=len(ref)
    return dict(split=split,queries=count,labels=nlabels,metrics={k:dict(micro_recall=x/nlabels,macro_recall=y/count,query_hit=z/count) for k,(x,y,z) in totals.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split');p.add_argument('predictions');a=p.parse_args()
    print(json.dumps(score(a.split,a.predictions),indent=2))
