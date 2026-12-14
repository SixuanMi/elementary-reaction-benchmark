import json,gzip,collections,numpy as np,torch
from pipeline import A,CONFIG,key,mol,source_only,tensorbatch,pair,restore,inv
runs=sorted(A.glob('*/RUN_INPUT.json'));assert len(runs)==2
review={};prior_total=0;posterior_total=0
for manifest in runs:
 root=manifest.parent;data=json.loads(manifest.read_text());queries={q['R_endpoint_id']:q for q in data['queries']};rows=data['rows'];lookup={r['sample_id']:r for r in rows}
 sources={qid:tensorbatch([source_only(q['R_unmapped_smiles'])]) for qid,q in queries.items()};inventories={qid:inv(mol(q['R_unmapped_smiles'])) for qid,q in queries.items()}
 labels={qid:{key(mol(r['P_smiles'])) for r in rows if r['R_endpoint_id']==qid} for qid in queries}
 phases=sorted(root.glob('*/summary.json'));assert len(phases)==10
 result={}
 for summary in phases:
  s=json.loads(summary.read_text());byq=collections.defaultdict(list)
  for line in gzip.open(summary.parent/'raw_predictions.jsonl.gz','rt'):
   rec=json.loads(line);qid=rec['query_id'];prior_total+=1
   if rec['raw'] is not None:
    out={k:torch.tensor(v).unsqueeze(0) for k,v in rec['raw'].items()};d=restore(out,sources[qid]);conserved=bool(d.get('complete_valid') and 'inventory' in d and all(d['inventory'][k]==inventories[qid][k] for k in ['elements','H','charge','isotopes']))
    assert conserved==rec['accepted']
    if conserved:assert d['key']==rec['key']
   else:assert not rec['accepted']
   byq[qid].append(rec)
  assert set(byq)==set(queries)
  perq=[]
  for q in s['queries']:
   qid=q['query_id'];records=byq[qid];assert len(records)==128
   assert [(r['level'],r['draw']) for r in records]==[(l,d) for l in range(4) for d in range(32)]
   unique=list(dict.fromkeys(r['key'] for r in records if r['accepted']));assert unique==q['ranked_unique']
   frequencies={label:sum(r['accepted'] and r.get('key')==label for r in records) for label in labels[qid]}
   perq.append({'query_id':qid,'target_draw_counts':frequencies,'covered_labels':sum(v>0 for v in frequencies.values()),'label_count':len(frequencies),'accepted':sum(r['accepted'] for r in records),'unique':len(unique)})
  for k in CONFIG['K']:
   hits=[len(set(q['ranked_unique'][:k])&labels[q['query_id']]) for q in s['queries']];degrees=[len(labels[q['query_id']]) for q in s['queries']]
   actual={'MacroRecall':float(np.mean([h/d for h,d in zip(hits,degrees)])),'Hit':float(np.mean([h>0 for h in hits])),'MicroRecall':sum(hits)/sum(degrees),'Fill':float(np.mean([min(len(q['ranked_unique']),k)/k for q in s['queries']]))}
   assert actual==s['metrics'][str(k)]
  pool_recall=float(np.mean([q['covered_labels']/q['label_count'] for q in perq]));assert pool_recall==s['pool_macro_recall']
  result[summary.parent.name]={'metrics':s['metrics'],'pool_macro_recall':pool_recall,'per_query':perq}
 posterior={}
 paths=sorted(root.glob('step_*_posterior.jsonl.gz'));assert len(paths)==8
 for path in paths:
  bysample=collections.defaultdict(list)
  for line in gzip.open(path,'rt'):
   rec=json.loads(line);row=lookup[rec['sample_id']];b=tensorbatch([pair(row,queries[row['R_endpoint_id']])]);out={k:torch.tensor(v).unsqueeze(0) for k,v in rec['raw'].items()};d=restore(out,b)
   assert (d.get('key')==key(mol(row['P_smiles'])))==rec['exact'];bysample[rec['sample_id']].append(rec['exact']);posterior_total+=1
  assert set(bysample)==set(lookup) and all(len(v)==16 for v in bysample.values())
  posterior[path.name]={sample:sum(v)/len(v) for sample,v in bysample.items()}
 log=[json.loads(l) for l in (root/'training.jsonl').read_text().splitlines()];assert len(log)==8000
 counts=collections.Counter(i for r in log for i in r['sample_indices'])
 review[root.name]={'prior':result,'posterior_exact_by_label':posterior,'training_exposures':dict(counts),'last_loss100':float(np.mean([r['loss'] for r in log[-100:]]))}
assert prior_total==40960 and posterior_total==7168,(prior_total,posterior_total)
(A/'STAGE_REVIEW.json').write_text(json.dumps(review,indent=2))
(A/'REPLAY_VERIFIED.json').write_text(json.dumps({'passed':True,'runs':2,'prior_draws':prior_total,'posterior_draws':posterior_total,'raw_tensor_reconstruction':True,'ranking_and_metrics':True,'per_target_frequencies':True},indent=2))
print('REPLAY_AND_REVIEW_PASS')
