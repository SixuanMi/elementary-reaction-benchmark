import sys,json,gzip,math,time,hashlib,importlib.util,functools,collections
from pathlib import Path
from rdkit import rdBase,RDLogger
R=Path(sys.argv[1]);m=json.loads((R/'manifest.json').read_text());KS=m['Ks']
assert rdBase.rdkitVersion=='2026.03.1';RDLogger.DisableLog('rdApp.error');RDLogger.DisableLog('rdApp.warning')
assert hashlib.sha256(Path(m['adapter']).read_bytes()).hexdigest()==m['adapter_sha256']
spec=importlib.util.spec_from_file_location('adapter',m['adapter']);a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
@functools.lru_cache(maxsize=100000)
def graph(s):
 if not s:return None
 try:
  d=a.build_query_input(s);return (a.input_hash(d),d['smiles'])
 except (ValueError,AssertionError,RuntimeError):return None

def score(truth,keys,k):
 h=len(set(keys[:k])&truth);return int(h>0),h/len(truth)
assert score({'a','b'},['a','x','b'],1)==(1,.5)
assert score({'a','b'},['a','x','b'],3)==(1,1.)
assert score({'a'},[],50)==(0,0.)
# Explicit-H public graph roundtrip and alternate traversal equivalence.
assert graph('[H][C]([H])([H])[H]')==graph('[C]([H])([H])([H])[H]')
queries={};stats={}
for name in m['splits']:
 with gzip.open(R/name/'queries.jsonl.gz','rt') as f:queries[name]=list(map(json.loads,f))
 stats[name]={'N':0,'labels':0,'Hit':dict.fromkeys(KS,0),'Recall':dict.fromkeys(KS,0.),'Recall_upper':dict.fromkeys(KS,0.),'length_histogram':collections.Counter(),'filters':collections.Counter(),'unk_output_candidates':0,'changed_by_replace_unk':0}

def publish(final=False):
 result={}
 for name,s in stats.items():
  n=s['N'];hist=s['length_histogram'];lengths=sorted([int(k) for k,num in hist.items() for _ in range(num)])
  if not n:continue
  def quant(q):return lengths[round((len(lengths)-1)*q)]
  result[name]={'completed_R':n,'expected_R':m['splits'][name]['unique_R'],'complete':n==m['splits'][name]['unique_R'],'labels':s['labels'],'OOV_diagnostic':name=='ood_element','metrics':[{'K':k,'Hit_percent':100*s['Hit'][k]/n,'Recall_percent':100*s['Recall'][k]/n,'Recall_upper_percent':100*s['Recall_upper'][k]/n,'Hit_upper_percent':100.} for k in KS],'candidate_lengths':{'definition':'valid finite-score EOS-terminated chemical-graph unique candidates; no replenishment','histogram':dict(sorted(hist.items())),'min':min(lengths),'p05':quant(.05),'median':quant(.5),'p95':quant(.95),'max':max(lengths),'mean':sum(lengths)/n,'at_least_50_R':sum(l>=50 for l in lengths),'at_least_50_percent':100*sum(l>=50 for l in lengths)/n,'below_50_R':sum(l<50 for l in lengths)},'filters':dict(s['filters']),'unk_output_candidates':s['unk_output_candidates'],'changed_by_replace_unk':s['changed_by_replace_unk']}
 obj={'status':'completed' if final else 'running','updated_at':time.time(),'checkpoint':m['checkpoint'],'checkpoint_sha256':m['checkpoint_sha256'],'beam_size':128,'n_best':128,'rdkit':rdBase.rdkitVersion,'splits':result}
 tmp=R/'metrics.json.tmp';tmp.write_text(json.dumps(obj,indent=2));tmp.replace(R/'metrics.json')
 if final:
  lines=['OriginMT seed%s checkpoint%s; beam=128, n_best=128, replace_unk=true.' % (m['seed'],m['selected_step']),'One candidate list per unique R; no refill after graph deduplication.','OOD-element is an OOV diagnostic: unseen input tokens collapse to <unk>; replacement only copies attention-selected raw source tokens.','All Hit/Recall values below are percentages.']
  for name,d in result.items():
   lines+=['',name+': '+str(d['completed_R'])+' R, '+str(d['labels'])+' labels','K\tHit\tRecall\tHit_upper\tRecall_upper']
   lines+=['%d\t%.6f\t%.6f\t100.000000\t%.6f'%(x['K'],x['Hit_percent'],x['Recall_percent'],x['Recall_upper_percent']) for x in d['metrics']]
   lines+=['Effective candidate lengths: '+json.dumps(d['candidate_lengths'],sort_keys=True)]
  (R/'evaluation_report.txt').write_text('\n'.join(lines)+'\n')
for c in m['chunks']:
 raw=R/(c['stem']+'.raw.jsonl.gz')
 while not raw.exists():
  if (R/'inference_failed.json').exists():raise RuntimeError('Inference failed; metrics incomplete')
  time.sleep(5)
 name=c['split'];s=stats[name];n=0;out=R/(c['stem']+'.scored.jsonl.gz');tmp=Path(str(out)+'.tmp')
 with gzip.open(raw,'rt') as f,gzip.open(tmp,'wt') as g:
  for line in f:
   row=json.loads(line);i=c['start']+n;assert row['query_index']==i;q=queries[name][i];assert ''.join(row['source_tokens'])==q['R']
   truth={graph(p)[0] for p in q['P']};assert len(truth)==len(q['P'])
   assert len(row['candidates'])==128
   seen=set();kept=[];counts=collections.Counter()
   cand=sorted(row['candidates'],key=lambda x:-(x['score'] if isinstance(x['score'],(float,int)) and math.isfinite(x['score']) else -float('inf')))
   for x in cand:
    counts['raw']+=1;s['unk_output_candidates']+=x['unk_output_tokens']>0;s['changed_by_replace_unk']+=x['smiles']!=x['raw_smiles']
    if not isinstance(x['score'],(int,float)) or not math.isfinite(x['score']):counts['nonfinite']+=1;continue
    if not x['ended_with_eos']:counts['not_ended']+=1;continue
    key=graph(x['smiles'])
    if key is None:counts['invalid_graph']+=1;continue
    if key[0] in seen:counts['duplicates']+=1;continue
    seen.add(key[0]);kept.append({'canonical_smiles':key[1],'graph_hash':key[0],'raw_rank':x['rank'],'score':x['score']});counts['unique_valid']+=1
   assert sum(counts[k] for k in ['nonfinite','not_ended','invalid_graph','duplicates','unique_valid'])==128
   hits={};keys=[x['graph_hash'] for x in kept]
   for k in KS:
    h,r=score(truth,keys,k);s['Hit'][k]+=h;s['Recall'][k]+=r;s['Recall_upper'][k]+=min(k,len(truth))/len(truth);hits[k]={'hit':h,'recall':r}
   L=len(kept);s['N']+=1;s['labels']+=len(truth);s['length_histogram'][L]+=1;s['filters'].update(counts)
   g.write(json.dumps({'query_index':i,'R':q['R'],'oov_tokens':q['oov_tokens'],'label_count':len(truth),'effective_candidate_count':L,'raw_unique_strings':len(set(x['smiles'] for x in cand)),'at_least_50':L>=50,'filters':dict(counts),'metrics':hits,'candidates':kept})+'\n');n+=1
 assert n==c['end']-c['start'];tmp.replace(out);publish()
for name,s in stats.items():assert s['N']==m['splits'][name]['unique_R'] and s['labels']==m['splits'][name]['labels']
publish(True)
# Compact table: one row per R for convenient downstream candidate-count analysis.
with gzip.open(R/'candidate_lengths.tsv.gz','wt') as f:
 f.write('split\tquery_index\teffective_unique_candidates\tat_least_50\tR\n')
 for c in m['chunks']:
  with gzip.open(R/(c['stem']+'.scored.jsonl.gz'),'rt') as inp:
   for line in inp:
    q=json.loads(line);f.write('%s\t%d\t%d\t%d\t%s\n'%(c['split'],q['query_index'],q['effective_candidate_count'],q['at_least_50'],q['R']))
(R/'scoring_done.json').write_text(json.dumps({'status':'completed','updated_at':time.time()}))
