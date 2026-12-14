import json,os,sys,time,subprocess,traceback,shutil
from pathlib import Path
R=Path(sys.argv[1]);os.chdir(R);sys.path.insert(0,str(R/'repo'));sys.path.insert(0,str(R))
from formal_common import sha256,write_json
from benchmark_io import tokens
C=json.loads((R/'config.json').read_text());PY=sys.executable;env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1')
def run(stage,args):
 write_json(R/'gpu_phase.json',dict(stage=stage,time=time.time()));start=time.time()
 with (R/(stage+'.log')).open('w') as f:p=subprocess.run([PY,*args],cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT)
 with (R/'stages.jsonl').open('a') as f:f.write(json.dumps(dict(stage=stage,seconds=time.time()-start,exit_code=p.returncode))+'\n')
 return p.returncode
def predict(binary,out,batch):
 return [str(R/'repo/predict.py'),'--do_predict','--model','g2s_series_rel','--task','reaction_prediction','--data_name','seed2025_best_B128','--load_from',C['checkpoint'],'--test_bin',str(binary/'queries.npz'),'--query_manifest',str(binary/'encoded_queries.jsonl'),'--result_file',str(out),'--batch_type','tokens','--predict_batch_size',str(batch),'--beam_size','128','--n_best','128','--predict_max_len','128','--temperature','1.0','--seed','42']
try:
 assert sha256(C['checkpoint'])==C['checkpoint_sha256']
 for name,spec in C['sets'].items():
  E=Path(spec['export']);B=Path(spec['binary']);O=R/name;O.mkdir()
  meta=json.loads((B/'encoding_summary.json').read_text());assert meta['total_queries']==spec['queries']
  if meta['rows']==0:
   (O/'predictions.txt.jsonl').write_text('');write_json(O/'UNSUPPORTED.json',dict(reason='All source queries unencodable with frozen training vocabulary',encoding_summary=str(B/'encoding_summary.json'),query_status=str(B/'query_status.jsonl')));continue
  # Stress-test B=128 on the 64 longest encodable R before full inference.
  qs=[json.loads(x) for x in (B/'encoded_queries.jsonl').read_text().splitlines()];probe=sorted(qs,key=lambda x:len(tokens(x['R'])),reverse=True)[:64];PE=O/'probe_export';PE.mkdir();shutil.copy2(E/'vocab_smiles.txt',PE/'vocab_smiles.txt');(PE/'test-queries.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in probe));m=json.loads((E/'manifest.json').read_text());m['max_src_len']=128;m['files']={p.name:sha256(p) for p in PE.iterdir()};write_json(PE/'manifest.json',m);(PE/'READY').write_text('probe\n');PB=O/'probe_binary'
  assert run('probe_encode_'+name,[str(R/'repo/benchmark_binarize.py'),'--export',str(PE),'--split','test','--output',str(PB),'--queries','--workers','1'])==0
  chosen=None
  for batch in [1024,512,256]:
   if run(f'probe_{name}_{batch}',predict(PB,O/f'probe_{batch}.txt',batch))==0:chosen=batch;break
   log=(R/f'probe_{name}_{batch}.log').read_text()
   if 'out of memory' not in log.lower():raise RuntimeError('Non-OOM probe failure: '+name)
  assert chosen is not None
  write_json(O/'inference_config.json',dict(source_token_budget=chosen,beam_size=128,n_best=128,max_length=128,expected_encoded_queries=meta['rows']))
  assert run('predict_'+name,predict(B,O/'predictions.txt',chosen))==0
  pm=json.loads((O/'predictions.txt.meta.json').read_text());assert pm['rows']==meta['rows'] and pm['checkpoint_sha256']==C['checkpoint_sha256']
 write_json(R/'GPU_COMPLETE.json',dict(status='PASS'));(R/'gpu_exit_code').write_text('0\n')
except BaseException:
 write_json(R/'GPU_FAILURE.json',dict(traceback=traceback.format_exc()));(R/'gpu_exit_code').write_text('1\n');raise
