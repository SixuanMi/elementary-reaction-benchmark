import os,json,sys,time,hashlib,statistics,collections,math
from pathlib import Path
from set_metrics import evaluate_queries,self_test
root=Path(os.environ['FLOWER_EVAL_RUN']);run=root/sys.argv[1];meta=json.loads((run/'PREPARATION.json').read_text())
self_test();queries=[];seen=set();lengths=[];categories=collections.Counter()
with (run/'candidate_lists.partial').open('x') as out:
 for ci in range(meta['chunk_count']):
  c=run/'chunks'/f'{ci:04d}';m=json.loads((c/'metrics_summary.json').read_text());assert m['rdkit_version']=='2026.03.1'
  categories.update(m['candidate_diagnostics']['native_sample_categories_total'])
  for line in (c/'candidate_lists.jsonl').open():
   r=json.loads(line);assert r['query_index']==len(queries) and r['R_endpoint_id'] not in seen;seen.add(r['R_endpoint_id'])
   assert sum(r['native_sample_categories'])==128
   cand=r['candidates'];assert len(cand)<=128 and cand==sorted(cand,key=lambda x:(-x['sample_count'],x['smiles']))
   syms=[x['matched_P_endpoint_id'] or 'unmatched:'+hashlib.sha256(x['smiles'].encode()).hexdigest() for x in cand];assert len(syms)==len(set(syms))
   queries.append(dict(labels=r['known_P_endpoint_ids'],candidates=syms));lengths.append(len(cand));out.write(line)
assert len(queries)==meta['selected_unique_R'];assert sum(len(q['labels']) for q in queries)==meta['unique_directed_labels']
metrics=evaluate_queries(queries,meta['K'])
for row in metrics:
 hits=[len(set(q['labels'])&set(q['candidates'][:row['K']])) for q in queries]
 assert sum(hits)==row['hits']
 assert math.isclose(row['Recall'],math.fsum(h/len(q['labels']) for h,q in zip(hits,queries))/len(queries),rel_tol=1e-10)
 for name in ['Hit','Recall','Acc','AllKnown']:assert 0<=row[name]<=row[name+'_upper']+1e-12
(run/'candidate_lists.partial').replace(run/'candidate_lists.jsonl')
result=dict(completed_unix=time.time(),split=sys.argv[1],unique_R=len(queries),labels=sum(len(q['labels']) for q in queries),raw_samples=len(queries)*128,metrics=metrics,candidate_diagnostics=dict(mean=statistics.mean(lengths),median=statistics.median(lengths),min=min(lengths),max=max(lengths),zero=lengths.count(0),histogram=dict(collections.Counter(lengths)),native_sample_categories=dict(categories)),verification_passed=True)
(run/'metrics_summary.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
