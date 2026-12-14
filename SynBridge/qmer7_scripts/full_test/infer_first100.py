import json
import os
from pathlib import Path

import torch
from omegaconf import OmegaConf
from qmer import batch, source, decode
from synflow.models.diffusion import get_vae_diffusion
from validation import save_json

from protocol import OLD, RUN, checked_weight
rank = int(os.environ['LOCAL_RANK'])
assert int(os.environ['WORLD_SIZE']) == 8
torch.cuda.set_device(rank)
torch.set_float32_matmul_precision('medium')
frozen = json.loads((OLD/'inputs.json').read_text())
state = checked_weight()
model = get_vae_diffusion(OmegaConf.create(state['identity']['config']['model'])).cuda().eval()
model.load_state_dict(state['model'], strict=True)
del state
for s, (split, rows) in enumerate(frozen.items()):
    graphs = [source(r['R']) for r in rows]
    values = {r['R_id']: [] for r in rows}
    for j, start in enumerate(range(0, 100, 50)):
        data = {k:v.cuda() for k,v in batch(graphs[start:start+50]).items()}
        assert not any(k.startswith('product_') for k in data)
        for rep in range(rank*16, (rank+1)*16):
            seed = 42 + 512*s + 128*j + rep
            torch.random.default_generator.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            with torch.inference_mode():
                pred = model.sample(data, sample_steps=100, mode='forward')
            fields = [pred[k].cpu() for k in ('elements','masks','bonds','aromas','charges')]
            for row, sample in zip(rows[start:start+50], zip(*fields, strict=True), strict=True):
                values[row['R_id']].append(decode(*sample))
    save_json(RUN/f'first100.{split}.{rank}.json', values)
del model
