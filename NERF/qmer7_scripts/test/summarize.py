import json,datetime
from pathlib import Path
A=Path(__file__).resolve().parent
cfg=json.loads((A/'CONFIG.json').read_text());result={};lines=[f"NERF fixed beta 0.1 checkpoint {cfg['checkpoint_epoch']} ID/OOD evaluation",f"Macro recall over all queries. Percent units. Training seed {cfg['training_seed']}.",'128 draws per supported R: 32 each at temperatures 0.7, 0.91, 1.183, 1.5379.','Whole-system valid identity; first-occurrence dedup; no replenishment or conservation filtering.','']
for name in cfg['datasets']:
 s=json.loads((A/'results'/(name+'_metrics.json')).read_text());hist={int(k):v for k,v in s['effective_candidate_histogram'].items()};n=sum(hist.values());assert n==cfg['datasets'][name]['queries']
 def quantile(q):
  pos=(n-1)*q;lo=int(pos);hi=min(lo+1,n-1)
  def at(i):
   count=0
   for k,v in sorted(hist.items()):
    count+=v
    if count>i:return k
  return at(lo)+(pos-lo)*(at(hi)-at(lo))
 length={'mean':s['mean_effective_candidates'],'min':min(hist),'p25':quantile(.25),'median':quantile(.5),'p75':quantile(.75),'p90':quantile(.9),'max':max(hist),'zero_queries':s['zero_candidate_queries'],'zero_fraction':s['zero_candidate_queries']/n,'below_50_queries':s['below_50_queries'],'below_50_fraction':s['below_50_queries']/n,'histogram':hist}
 metrics={k:{m:v*100 for m,v in x.items() if m in ['Hit','MacroRecall','MicroRecall','RowRecall']} for k,x in s['metrics'].items()};result[name]={'queries':n,'metrics_percent':metrics,'candidate_lengths':length,'query_status':s['query_status'],'unsupported_reasons':s['unsupported_reasons']}
 lines.extend([name+f' ({n} queries)','K\tHit (%)\tRecall (%)'])
 for k in cfg['K']:lines.append(f"{k}\t{metrics[str(k)]['Hit']:.4f}\t{metrics[str(k)]['MacroRecall']:.4f}")
 lines.extend(['Candidate lengths: '+json.dumps({k:v for k,v in length.items() if k!='histogram'}),'Query status: '+json.dumps(s['query_status']),''])
(A/'SUMMARY.json').write_text(json.dumps({'checkpoint':cfg['checkpoint'],'checkpoint_sha256':cfg['checkpoint_sha256'],'datasets':result},indent=2));(A/'SUMMARY.txt').write_text('\n'.join(lines));print('\n'.join(lines))
