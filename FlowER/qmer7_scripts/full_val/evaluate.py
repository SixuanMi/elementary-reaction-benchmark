import os, sys, json, time, hashlib, math, traceback
from pathlib import Path
import numpy as np
import torch
import rdkit

RUN = Path(__file__).resolve().parent
TRAIN = RUN.parent
SOURCE = TRAIN/'source'
DATA = TRAIN.parent.parent/'qmer7_quantum_cpu_cache_20261112/data'
sys.path.insert(0,str(SOURCE))
from settings import Args
from model.attn_encoder import AttnEncoderXL
from model.flow_matching import ConditionalFlowMatcher
from utils.data_utils import ReactionDataset
from torch.utils.data import DataLoader, SequentialSampler

def save(name, data):
    p=RUN/name; t=p.with_suffix('.tmp'); t.write_text(json.dumps(data,indent=2));t.replace(p)

def main():
    assert torch.cuda.device_count()==1
    assert rdkit.__version__=='2026.03.1'
    assert json.loads((DATA/'PREPARATION.json').read_text())['ready']
    assert json.loads((DATA/'CACHE_VERIFICATION.json').read_text())['passed']
    raw=(DATA/'val.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='f8d9fde047962baddb54c2d3688aef3836ff8972465453e8e9649854ed0fcf01'
    lines=raw.decode().splitlines();assert len(lines)==351080
    ckpts=sorted((TRAIN/'r_only/checkpoints').glob('model.*.pt'),key=lambda p:int(p.name.split('.')[1].split('_')[0]))
    ckpts.append(TRAIN/'r_only/checkpoints/last.pt');assert len(ckpts)==1+json.loads((TRAIN/'r_only/TRAINING_COMPLETED.json').read_text())['total_step']//15000-985320//15000 and all(p.is_file() for p in ckpts)
    assert not (RUN/'full_results.json').exists()
    save('manifest.json',dict(started_unix=time.time(),source=str(SOURCE),revision=(TRAIN/'SOURCE_REVISION.txt').read_text().strip(),val_sha256=hashlib.sha256(raw).hexdigest(),rows=len(lines),checkpoints=[dict(name=p.name,bytes=p.stat().st_size) for p in ckpts],seed=2026,token_budget=4096,precision='FP32',device=torch.cuda.get_device_name(0),torch=torch.__version__,rdkit=rdkit.__version__,loss_definition='Sum of squared masked vector-field errors per reaction, then mean over ALL 351080 label rows. Same t/noise sequence for every checkpoint; one MC draw per row. Mirrors training fixed_val_loss; not product generation accuracy.',training_changed=False,test_used=False))
    Args.device=torch.device('cuda');Args.local_rank=-1;Args.quantum_enabled=False
    model=AttnEncoderXL(Args).to('cuda').eval();flow=ConditionalFlowMatcher(Args).to('cuda')
    save('status.json',dict(phase='loading_prepared_validation',unix=time.time()))
    ds=ReactionDataset(Args,lines);assert ds.data_size==351080
    ds.sort();ds.batch('tokens_sum',4096)
    loader=DataLoader(ds,batch_size=1,sampler=SequentialSampler(ds),num_workers=4,collate_fn=lambda b:b[0])
    batches=[]
    for b in loader:batches.append(b)
    assert sum(len(b.src_lens) for b in batches)==351080
    order=np.concatenate([b.src_data_indices.numpy() for b in batches]);assert np.array_equal(np.sort(order),np.arange(351080))
    assert np.array_equal(order,np.load(DATA.parent.parent/'r_only_all66_full_val_20261114/validation_row_order.npy')); np.save(RUN/'validation_row_order.npy',order)
    nbytes=sum(getattr(b,k).numel()*getattr(b,k).element_size() for b in batches for k in ['src_token_ids','src_lens','src_matrices','tgt_matrices','matrix_masks','src_data_indices'])
    assert nbytes<20*1024**3, nbytes
    for b in batches:b.to('cuda')
    save('validation_loaded.json',dict(rows=351080,batches=len(batches),tensor_bytes=nbytes,first8_rows=sum(len(b.src_lens) for b in batches[:8])))
    fixed={r['step']:r['loss'] for r in map(json.loads,(TRAIN/'r_only/fixed_val_loss.jsonl').read_text().splitlines())}
    results=[]
    for ci,p in enumerate(ckpts):
        start=time.time();state=torch.load(p,map_location='cpu',weights_only=False)
        assert not state['quantum_enabled']
        step=state['total_step'];model.load_state_dict({k.removeprefix('module.'):v for k,v in state['state_dict'].items()},strict=True);del state
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        numerator=0.;denominator=0;first8=None;errors=[]
        with torch.no_grad():
            for bi,b in enumerate(batches):
                rx,px=b.src_matrices,b.tgt_matrices
                noisy=flow.sample_be_matrix(rx);t=torch.rand(rx.shape[0],device='cuda')
                xt=flow.sample_conditional_pt(rx,px,t)
                target=flow.compute_conditional_vector_field(noisy,px)
                pred=model(model.id2emb(b.src_token_ids),b.src_lens,xt,t,rx,quantum=model.encode_quantum(b))
                squared=(((pred-target)*b.matrix_masks)**2)
                numerator+=squared.sum().item();denominator+=len(rx)
                errors.append(squared.sum(dim=(1,2)).cpu().numpy())
                if bi==7:
                    first8=numerator/denominator
                    if step in fixed:assert abs(first8-fixed[step])<1e-5,(step,first8,fixed[step])
                if bi%250==0:save('status.json',dict(phase='evaluating',completed_checkpoints=ci,total_checkpoints=len(ckpts),checkpoint=p.name,step=step,batch=bi,total_batches=len(batches),unix=time.time()))
        assert denominator==351080 and math.isfinite(numerator)
        arr=np.concatenate(errors);assert len(arr)==351080 and np.isfinite(arr).all()
        np.save(RUN/f'per_row_loss_{step}.npy',arr)
        result=dict(checkpoint=p.name,step=step,full_val_loss=numerator/denominator,rows=denominator,first8_loss=first8,recorded_first8_loss=fixed.get(step),seconds=time.time()-start)
        results.append(result);save('full_results.json',results);print(json.dumps(result),flush=True)
    ranked=sorted(results,key=lambda r:r['full_val_loss'])
    save('summary.json',dict(completed_unix=time.time(),count=len(results),ranked=ranked,best=ranked[0],last=results[-1]))
    save('status.json',dict(phase='completed',completed_checkpoints=len(results),unix=time.time()))

if __name__=='__main__':
    try:main()
    except Exception as e:
        save('status.json',dict(phase='failed',error=repr(e),unix=time.time()));raise
