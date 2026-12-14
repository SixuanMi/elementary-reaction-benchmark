"""GPU integration of actual train.py -> bound R-only predict.py -> scorer.
Only synthetic data; fixture budgets deliberately short, never formal training.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import torch
from rdkit import rdBase
import train,predict
from benchmark_prepare import prepare
from benchmark_binarize import encode
from benchmark_score import score
from benchmark_io import jsonl,sha256,write_json
from test_benchmark_contracts import csv_file
from utils.train_utils import set_seed


def main(output):
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    for s,pairs in {'train':[('CC','CO'),('CC','CC')],'val':[('O','CC'),('O','CO')]}.items():
        csv_file(out/(s+'.csv'),pairs)
    data=out/'export';prepare({s:out/(s+'.csv') for s in ['train','val']},data,rdBase.rdkitVersion,64,64)
    encode(data,'train',out/'train');encode(data,'val',out/'val');encode(data,'val',out/'queries',queries=True)
    args=train.get_train_parser().parse_args([
        '--model=g2s_series_rel','--task=reaction_prediction','--representation_end=smiles',
        '--mpn_type=dgat','--encoder_norm=','--encoder_skip_connection=',
        '--encoder_positional_encoding=none','--encoder_emb_scale=sqrt',
        '--attn_enc_num_layers=6','--decoder_num_layers=6','--dropout=0.3','--attn_dropout=0.3',
        '--rel_pos=emb_only','--rel_pos_buckets=11','--max_relative_positions=4','--compute_graph_distance',
        '--epoch=2','--max_steps=100','--lr=4','--accumulation_count=1','--save_iter=1','--eval_iter=100',
        '--train_batch_size=4096','--valid_batch_size=4096','--predict_batch_size=4096',
        '--beam_size=2','--predict_max_len=8','--num_workers=0',
        '--vocab_file='+str(data/'vocab_smiles.txt'),'--train_bin='+str(out/'train/train.npz'),
        '--valid_bin='+str(out/'val/val.npz'),'--save_dir='+str(out/'checkpoints')])
    set_seed(args.seed);train.main(args)
    checkpoints=sorted((out/'checkpoints').glob('*.pt'))
    assert len(checkpoints)==2
    ckpt=checkpoints[-1];state=torch.load(ckpt,map_location='cpu')
    previous=torch.load(checkpoints[0],map_location='cpu')
    assert any(not torch.equal(value,previous['state_dict'][name]) for name,value in state['state_dict'].items())
    assert state['vocab_sha256']==sha256(data/'vocab_smiles.txt')
    assert all(torch.isfinite(x).all() for x in state['state_dict'].values())
    a=predict.get_predict_parser().parse_args(['--do_predict','--model=g2s_series_rel','--task=reaction_prediction',
        '--load_from='+str(ckpt),'--test_bin='+str(out/'queries/queries.npz'),
        '--query_manifest='+str(out/'queries/encoded_queries.jsonl'),
        '--result_file='+str(out/'prediction.txt'),'--batch_type=tokens','--predict_batch_size=4096',
        '--beam_size=5','--n_best=5','--predict_max_len=16'])
    predict.main(a)
    rows=list(jsonl(out/'prediction.txt.jsonl'));assert len(rows)==1
    assert rows[0]['query_id']==next(jsonl(data/'val-queries.jsonl'))['query_id']
    assert len(rows[0]['candidates'])==5
    r=score(data/'val-gold.jsonl',out/'prediction.txt.jsonl',out/'scores.json',rdBase.rdkitVersion,(1,3,5),5,
        export_manifest=data/'manifest.json',prediction_meta=out/'prediction.txt.meta.json')
    assert r['counts']['queries']==1 and r['counts']['gold_labels']==2
    try:predict.main(a)
    except FileExistsError:pass
    else:raise AssertionError('Existing output silently reused')
    mapping=Path(a.query_manifest);original=mapping.read_text();mapping.write_text(original+'\n')
    a.result_file=str(out/'tampered.txt')
    try:predict.main(a)
    except ValueError:pass
    else:raise AssertionError('Tampered mapping accepted')
    finally:mapping.write_text(original)
    write_json(out/'acceptance.json',{'status':'PASS','device':torch.cuda.get_device_name(),
        'fixture_sha256':sha256(__file__),'native_parameters_changed':True,
        'training_updates':2,'native_checkpoints':2,'unique_R':1,'gold_labels':2,'raw_candidates':5,
        'scope':'synthetic GPU train/predict/scorer integration, not accuracy or full-data acceptance'})


if __name__=='__main__':main(sys.argv[1])
