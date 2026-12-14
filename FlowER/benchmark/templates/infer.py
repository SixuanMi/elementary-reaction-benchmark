import ast,datetime,hashlib,json,os,random,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
run=Path(__file__).resolve().parent
meta=json.loads((run/'PREPARATION.json').read_text());root=Path(meta['variant'])
sys.path.insert(0,str(root))
from settings import Args
from train import init_model,init_loader
from eval_multiGPU import get_predictions
from utils.data_utils import ReactionDataset
from utils.train_utils import setup_logger,log_args
def atomic(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)
def main():
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    for p,h in meta['source_hashes'].items():assert hashlib.sha256((root/p).read_bytes()).hexdigest()==h,p
    ckpt=Path(meta['checkpoint']);assert hashlib.sha256(ckpt.read_bytes()).hexdigest()==meta['checkpoint_sha256']
    Args.sample_size=50;Args.test_batch_size=4096;Args.local_rank=int(os.environ['LOCAL_RANK']);Args.device=torch.device('cuda')
    torch.cuda.set_device(Args.local_rank)
    dist.init_process_group(backend=Args.backend,init_method='env://',timeout=datetime.timedelta(seconds=7200))
    torch.backends.cudnn.benchmark=True
    setup_logger(Args,'eval');log_args(Args,'full_component_test_single_step_50')
    state=torch.load(ckpt,map_location=Args.device,weights_only=False)
    preargs=state['args'];preargs.load_from=None;preargs.device=Args.device;preargs.local_rank=-1
    model,flow,_=init_model(preargs)
    model.load_state_dict({k.removeprefix('module.'):v for k,v in state['state_dict'].items()},strict=True)
    assert any('initial_r_projection' in k for k in model.state_dict())
    del state
    began=time.time();completed=0
    atomic(run/'INFERENCE_STARTED.json',{'unix':began,'device':torch.cuda.get_device_name(0),'checkpoint':str(ckpt),'sample_size':50,'true_labels_read_by_generator':False,'fixed_initial_R_condition':True,'strict_state_dict_loaded':True,'source_hashes_match':True})
    for c in range(meta['chunk_count']):
        folder=run/'chunks'/f'{c:04d}'
        assert not (folder/'native_predictions.txt').exists(),'Never silently regenerate completed R'
        path=folder/'reactants_only_native_interface.txt'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['chunk_input_sha256'][folder.name]
        lines=path.read_text().splitlines()
        assert all(x.split('|')[0].split('>>')[0]==x.split('|')[0].split('>>')[1] for x in lines)
        seed=meta['generation_seed_base']+c
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
        # Parse R-only placeholder inputs; generator never opens gold-label JSON.
        dataset=ReactionDataset(Args,lines,parallel=False)
        assert dataset.data_size==len(lines)
        assert dataset.src_smis==[x.split('>>')[0] for x in lines]
        loader=init_loader(Args,dataset,Args.test_batch_size,shuffle=False,use_sort=False)
        class OrderedLoader:
            def __iter__(self):
                position=0
                for batch in loader:
                    ids=batch.src_data_indices.tolist()
                    assert ids==list(range(position,position+len(ids))),ids
                    position+=len(ids);yield batch
                assert position==len(lines)
        partial=folder/'native_predictions.partial'
        with partial.open('x') as output:
            class Writer:
                count=0
                def write(self,line):
                    assert sum(ast.literal_eval(line.split('|')[0]))==50
                    output.write(line);self.count+=1
                    if self.count%50==0:
                        now=time.time();n=completed+self.count
                        atomic(run/'progress.json',{'unix':now,'completed_R':n,'total_R':meta['selected_unique_R'],'chunk':c,'elapsed_s':now-began,'R_per_s':n/(now-began),'estimated_remaining_s':(meta['selected_unique_R']-n)*(now-began)/n})
                def flush(self):output.flush()
            writer=Writer();get_predictions(Args,model,flow,OrderedLoader(),write_o=writer)
            assert writer.count==len(lines)
        partial.replace(folder/'native_predictions.txt');completed+=len(lines)
        atomic(folder/'INFERENCE_COMPLETED.json',{'unix':time.time(),'R':len(lines),'seed':seed,'input_order_verified':True,'samples_per_R':50})
        print(f'CHUNK_COMPLETED {c} {completed}/{meta["selected_unique_R"]}',flush=True)
    assert completed==meta['selected_unique_R']
    atomic(run/'INFERENCE_COMPLETED.json',{'unix':time.time(),'unique_R':completed,'raw_samples':completed*50,'elapsed_s':time.time()-began})
    dist.destroy_process_group()
if __name__=='__main__':main()
