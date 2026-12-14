import sys,json,time,traceback,statistics,functools
from pathlib import Path
R=Path(sys.argv[1]);sys.path.insert(0,str(R/'repo'));sys.path.insert(0,str(R))
import benchmark_score
from formal_common import write_json,sha256
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*');benchmark_score.endpoint=functools.lru_cache(maxsize=100000)(benchmark_score.endpoint)
C=json.loads((R/'config.json').read_text());results={};coverage={};deadline=time.time()+86400
try:
 for name,spec in C['sets'].items():
  O=R/name;E=Path(spec['export']);meta=O/'predictions.txt.meta.json';unsupported=O/'UNSUPPORTED.json'
  while not meta.exists() and not unsupported.exists():
   if (R/'GPU_FAILURE.json').exists():raise RuntimeError('GPU job failed')
   if time.time()>deadline:raise TimeoutError('Evaluation deadline exceeded')
   time.sleep(10)
  reason=json.loads(unsupported.read_text())['reason'] if unsupported.exists() else None
  if not reason:assert json.loads(meta.read_text())['checkpoint_sha256']==C['checkpoint_sha256']
  write_json(R/'score_phase.json',dict(stage=name,time=time.time()))
  s=benchmark_score.score(E/'test-gold.jsonl',O/'predictions.txt.jsonl',O/'scores.json','2026.03.1',tuple(C['ks']),128,True,E/'manifest.json',None if reason else meta,reason)
  assert s['counts']['queries']==spec['queries'] and s['counts']['gold_labels']==spec['labels'];results[name]=s
  counts=[];low=[]
  with (O/'scores.json.queries.jsonl').open() as f:
   for line in f:
    q=json.loads(line);n=q['accepted_count'];counts.append(n)
    if n<50:low.append(dict(query_id=q['query_id'],candidates=n))
  write_json(O/'below50.json',low);coverage[name]=dict(queries=len(counts),at_least_50=sum(n>=50 for n in counts),fraction_at_least_50=sum(n>=50 for n in counts)/len(counts),median=statistics.median(counts),min=min(counts),max=max(counts),below50_histogram={str(n):counts.count(n) for n in sorted(set(counts)) if n<50},unsupported=bool(reason));write_json(O/'coverage.json',coverage[name]);print(name,json.dumps(s['metrics']),flush=True)
  benchmark_score.endpoint.cache_clear()
 while not (R/'GPU_COMPLETE.json').exists():
  if (R/'GPU_FAILURE.json').exists():raise RuntimeError('GPU job failed')
  time.sleep(2)
 table=[dict(K=k,**{name:dict(Hit=100*results[name]['metrics'][str(k)]['Hit'],Recall=100*results[name]['metrics'][str(k)]['MacroRecall']) for name in results}) for k in C['ks']]
 write_json(R/'COMPLETE.json',dict(status='PASS',checkpoint=C['checkpoint'],checkpoint_sha256=C['checkpoint_sha256'],metrics_percent=table,candidate_coverage=coverage,results=results));print('ID_OOD_B128_COMPLETE',flush=True)
except BaseException:
 write_json(R/'SCORING_FAILURE.json',dict(traceback=traceback.format_exc()));raise
