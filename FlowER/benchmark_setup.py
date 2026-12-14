"""Prepare NEW runs with frozen settings. CPU-only; never submit or run a GPU job."""
import argparse,csv,gzip,hashlib,json,os,shlex,shutil,sys,collections,re,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n')
def main():
 a=argparse.ArgumentParser(description=__doc__)
 a.add_argument('mode',choices=['train','test','component_test','convert'])
 a.add_argument('--run',type=Path,required=True,help='New, nonexistent output directory outside repository')
 a.add_argument('--data',type=Path,required=True,help='Split root containing CSV.gz/query JSONL.gz and FlowER/*.txt')
 a.add_argument('--checkpoint',type=Path)
 a.add_argument('--compare-test',type=Path,help='Completed test run for combined component plots')
 a.add_argument('--python-bin',default=os.path.dirname(sys.executable))
 args=a.parse_args();run=args.run.resolve();data=args.data.resolve()
 assert not run.exists(),'Never overwrite an existing run'
 assert ROOT not in run.parents,'Keep output outside the source repository'
 manifest=read(ROOT/'provenance/trained_source_manifest.json')
 for n,h in manifest.items():assert sha(ROOT/n)==h,n
 files=read(ROOT/'reports/DATA_FILES.json')
 modes=['train','val','test','component_test'] if args.mode=='convert' else (['train','val'] if args.mode=='train' else [args.mode])
 for s in modes:
  names=[s+'.csv.gz',s+'_queries.jsonl.gz'] if args.mode!='train' else ['FlowER/'+s+'.txt']
  for n in names:assert sha(data/n)==files[n]['sha256'],n
 run.mkdir(parents=True)
 if args.mode=='convert':
  for s in modes:
   p=run/(s+'.txt')
   with gzip.open(data/(s+'.csv.gz'),'rt',newline='') as f,p.open('w',newline='') as o:
    for row in csv.DictReader(f):o.write(row['R_smiles']+'>>'+row['P_smiles']+'|'+row['sample_id']+'\n')
   assert sha(p)==files['FlowER/'+s+'.txt']['sha256'],s
  write(run/'CONVERSION_VERIFIED.json',{'passed':True,'files':{p.name:sha(p) for p in run.glob('*.txt')}});return
 env=read(ROOT/'configs/effective_environment.json')
 env.update(FLOWER_ROOT=str(ROOT),FLOWER_RUN=str(run),FLOWER_DATA=str(data/'FlowER'),TRAIN_FILE=str(data/'FlowER/train.txt'),VAL_FILE=str(data/'FlowER/val.txt'),TEST_FILE=str(data/'FlowER/test.txt'),MODEL_PATH=str(run/'checkpoints'),RESULT_PATH=str(run/'validation_outputs'),MODEL_NAME='',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(run/'matplotlib'),CUDA_VISIBLE_DEVICES='0',NODE_RANK='0',MASTER_ADDR='localhost',MASTER_PORT='1249')
 if args.mode=='train':
  plan=read(ROOT/'configs/historical_training_plan.json')
  plan.update(variant=str(ROOT),data_paths={s:str(data/'FlowER'/(s+'.txt')) for s in ['train','val','test']},full_job_status='prepared_not_submitted')
  write(run/'TRAINING_PLAN.json',plan)
  shutil.copy2(ROOT/'benchmark/templates/full_train.py',run/'full_train.py')
  driver='full_train.py'
 else:
  s=args.mode;ref=read(ROOT/'configs'/(s+'_reference.json'))
  ck=(args.checkpoint or Path(read(ROOT/'configs/benchmark.json')['selected_checkpoint'])).resolve()
  assert sha(ck)==ref['checkpoint_sha256'],'This release fixes the evaluated 825000-step checkpoint'
  with gzip.open(data/(s+'_queries.jsonl.gz'),'rt') as f:queries=[json.loads(x) for x in f]
  groups={q['R_endpoint_id']:{'query':q,'labels':{},'representative_R_smiles':None,'sample_ids':[],'query_index':i} for i,q in enumerate(queries)}
  assert len(groups)==len(queries)==ref['selected_unique_R']
  with gzip.open(data/(s+'.csv.gz'),'rt',newline='') as f:
   for row in csv.DictReader(f):
    assert row['split']==s
    g=groups[row['R_endpoint_id']]
    if g['representative_R_smiles'] is None:g['representative_R_smiles']=row['R_smiles']
    assert row['P_endpoint_id'] not in g['labels']
    g['labels'][row['P_endpoint_id']]={k:row[k] for k in ['P_endpoint_id','P_smiles','P_unmapped_smiles','P_node_number']}
    g['sample_ids'].append(row['sample_id'])
  ordered=list(groups.values());degrees=[]
  for g in ordered:
   q=g['query'];g['labels']=list(g['labels'].values());d=len(g['labels']);degrees.append(d)
   assert d==q['n_labels']==q['full_n_products']==len(g['sample_ids'])
   assert {int(x['P_node_number']) for x in g['labels']}==set(q['P_node_numbers'])
  assert sum(degrees)==ref['unique_directed_labels']
  meta={**ref,'split':s,'variant':str(ROOT),'checkpoint':str(ck),'prepared_unix':time.time(),'source_hashes':manifest}
  meta.pop('comparison_test_run',None);meta.pop('comparison_test_metrics_sha256',None)
  if args.compare_test:
   assert s=='component_test'
   comparison=args.compare_test.resolve();b=read(comparison/'metrics_summary.json')
   assert b['unique_R']==72232 and b['preparation']['checkpoint_sha256']==ref['checkpoint_sha256']
   meta.update(comparison_test_run=str(comparison),comparison_test_metrics_sha256=sha(comparison/'metrics_summary.json'))
  hashes={}
  for c,start in enumerate(range(0,len(ordered),500)):
   folder=run/'chunks'/f'{c:04d}';folder.mkdir(parents=True)
   batch=ordered[start:start+500]
   (folder/'queries_and_labels.json').write_text(json.dumps(batch)+'\n')
   inp=folder/'reactants_only_native_interface.txt'
   inp.write_text(''.join(g['representative_R_smiles']+'>>'+g['representative_R_smiles']+'|'+g['query']['R_endpoint_id']+'\n' for g in batch))
   hashes[folder.name]=sha(inp)
   write(folder/'PREPARATION.json',{**meta,'chunk_index':c,'query_offset':start,'selected_unique_R':len(batch),'generation_seed':20261027+c})
  assert hashes==ref['chunk_input_sha256'],'All inference inputs must exactly reproduce the original benchmark'
  meta['chunk_input_sha256']=hashes;write(run/'PREPARATION.json',meta)
  write(run/'theoretical_bounds.json',{'N':len(degrees),'unique_directed_labels':sum(degrees),'bounds':[{'K':k,'Hit_upper':1.,'Recall_upper':sum(min(k,d)/d for d in degrees)/len(degrees),'Acc_upper':sum(min(k,d) for d in degrees)/sum(degrees),'AllKnown_upper':sum(d<=k for d in degrees)/len(degrees)} for k in meta['K']]})
  for n in ['infer.py','score_chunk.py','score_watch.py','finalize.py','set_metrics.py','report_metrics.py']:shutil.copy2(ROOT/'benchmark/templates'/n,run/n)
  env.update(TEST_FILE=str(run/'chunks'),MODEL_NAME='model.825000_54.pt',SCALE='1',RESULT_PATH=str(run/'results'));driver='infer.py'
 (run/'environment.sh').write_text('#!/bin/bash\n'+''.join('export '+k+'='+shlex.quote(str(v))+'\n' for k,v in env.items()))
 (run/'launch_gpu.sh').write_text('''#!/bin/bash
set -euo pipefail
RUN=$(cd "$(dirname "$0")" && pwd)
source "$RUN/environment.sh"
export PATH='''+shlex.quote(args.python_bin)+''':"$PATH"
exec 9>"$RUN/execution.lock"
flock -n 9 || exit 75
test ! -e "$RUN/LAUNCH_STARTED" || exit 76
touch "$RUN/LAUNCH_STARTED"
exec >>"$RUN/console.log" 2>&1
finish() { rc=$?; trap - EXIT; echo "$rc" > "$RUN/exit_code.txt"; exit "$rc"; }
trap finish EXIT
cd "$RUN"
python -c 'import torch,rdkit; assert torch.cuda.device_count()==1; assert rdkit.__version__=="2024.03.3"; assert torch.__version__=="2.4.0+cu121"'
torchrun --nnodes=1 --nproc_per_node=1 --rdzv-backend=c10d --rdzv-endpoint="localhost:$MASTER_PORT" "$RUN/'''+driver+'''"
'''+('python "$RUN/score_watch.py"\npython "$RUN/report_metrics.py"\n' if args.mode!='train' else ''))
 write(run/'PORTABLE_SETUP_VERIFIED.json',{'passed':True,'source_hashes_match':True,'mode':args.mode,'GPU_executed':False,'all_chunk_inputs_match_reference':args.mode!='train','note':'New launcher scores after inference; numerical inference and score_chunk/set_metrics scripts are byte-identical to the completed historical run.'})
 print(json.dumps({'run':str(run),'mode':args.mode,'submitted':False}))
if __name__=='__main__':main()
