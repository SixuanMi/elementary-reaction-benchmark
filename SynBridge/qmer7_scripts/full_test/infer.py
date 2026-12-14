import os
import torch
from omegaconf import OmegaConf
from qmer import batch, source, decode
from synflow.models.diffusion import get_vae_diffusion
from protocol import BASE, WEIGHT, SPLITS, CHUNK, file, dump, digest, inputs, read

rank = int(os.environ['LOCAL_RANK'])
world = int(os.environ['WORLD_SIZE'])
torch.cuda.set_device(rank)
torch.set_float32_matmul_precision('medium')
from protocol import checked_weight
state = checked_weight()
model = get_vae_diffusion(OmegaConf.create(state['identity']['config']['model'])).cuda().eval()
model.load_state_dict(state['model'],strict=True)
del state
with torch.inference_mode():
    for s,split in enumerate(SPLITS):
        rows = inputs(split)
        for start in range(100+rank*CHUNK,len(rows),world*CHUNK):
            path = file(split,start)
            if path.is_file():
                continue
            results = {}
            for idx in range(start,min(start+CHUNK,len(rows))):
                row = rows[idx]
                data = {k:v.cuda() for k,v in batch([source(row['R'])]*128).items()}
                assert not any(k.startswith('product_') for k in data)
                seed = 42 + s*100000 + idx
                torch.random.default_generator.manual_seed(seed)
                torch.cuda.manual_seed(seed)
                pred = model.sample(data,sample_steps=100,mode='forward')
                fields = [pred[k].cpu() for k in ('elements','masks','bonds','aromas','charges')]
                draws = [decode(*args) for args in zip(*fields,strict=True)]
                assert len(draws)==128
                results[row['R_id']] = draws
            dump(path,results)
