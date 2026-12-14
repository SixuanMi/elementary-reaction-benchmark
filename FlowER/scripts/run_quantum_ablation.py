"""Run under torchrun on a scheduled GPU node, after dataset release checks."""
import argparse,json,os,runpy
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--mode',choices=['r_only','r_quantum'],required=True)
p.add_argument('--data',required=True)
p.add_argument('--output-dir',required=True)
p.add_argument('--seed',type=int,default=None,help='Override random seed in config (e.g. 2025, 2026, 2027)')
p.add_argument('--resume-from',type=str,default='',help='Optional checkpoint path to resume from')
p.add_argument('--allow-custom-counts',action='store_true',help='Allow non-2.8M dataset counts for smoke/custom runs')
a=p.parse_args()
import rdkit
assert rdkit.__version__=='2026.03.1',rdkit.__version__
r=Path(__file__).resolve().parents[1];data=Path(a.data).resolve();run=Path(a.output_dir).resolve()
meta=json.loads((data/'PREPARATION.json').read_text())
if not a.allow_custom_counts:
    assert meta['ready'] and not meta['smoke'],'Dataset release validation is incomplete'
    assert meta['counts']=={'train':2808778,'val':351080,'test':351114}
cfg=json.loads((r/'configs/quantum_ablation'/(a.mode+'.json')).read_text())
if a.seed is not None:
    cfg['seed']=a.seed
if a.resume_from:
    cfg['resume']=True
    cfg['load_from']=str(Path(a.resume_from).resolve())
else:
    cfg['resume']=False
    cfg['load_from']=''
run.mkdir(parents=True,exist_ok=False)
(run/'TRAINING_PLAN.json').write_text(json.dumps({'base_lr':cfg['lr'],'warmup_steps':cfg['warmup_steps'],'seed':cfg['seed'],'train_token_budget':8192,'epochs':cfg['epoch'],'train_rows':meta['counts']['train'],'val_rows':meta['counts']['val'],'ablation':cfg},indent=2))
for key,value in {'FLOWER_ROOT':r,'FLOWER_RUN':run,'FLOWER_QUANTUM':int(cfg['quantum_enabled']),'FLOWER_QUANTUM_CACHE':data/'quantum.sqlite','TRAIN_FILE':data/'train.txt','VAL_FILE':data/'val.txt','TEST_FILE':data/'test.txt','MODEL_PATH':run/'checkpoints','RESULT_PATH':run/'validation_outputs','DATA_NAME':'QMER7_no_spectators_20261104','EXP_NAME':a.mode,'EMB_DIM':256,'RBF_HIGH':18,'RBF_GAP':.1,'SIGMA':.15,'TRAIN_BATCH_SIZE':8192,'VAL_BATCH_SIZE':4096,'TEST_BATCH_SIZE':4096,'NUM_WORKERS':4,'FLOWER_PARSE_WORKERS':16,'NUM_GPUS_PER_NODE':1,'NUM_NODES':1,'ACCUMULATION_COUNT':1,'EPOCH':cfg['epoch'],'SAVE_ITER':15000,'EVAL_ITER':15000,'LOG_ITER':100,'SCALE':4,'OMP_NUM_THREADS':1,'MKL_NUM_THREADS':1,'OPENBLAS_NUM_THREADS':1,'PYTHONDONTWRITEBYTECODE':1}.items():os.environ[key]=str(value)
runpy.run_path(str(r/'benchmark/templates/full_train.py'),run_name='__main__')
