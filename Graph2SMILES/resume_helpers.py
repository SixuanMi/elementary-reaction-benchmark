import random
import numpy as np
import torch
class SavedOrderSampler:
    def __init__(self,order,start):self.order=list(order);self.start=start
    def __iter__(self):return iter(self.order[self.start:])
    def __len__(self):return len(self.order)-self.start
def restore_optimizer(optimizer,scheduler,state):
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    assert optimizer.state
    assert optimizer.param_groups[0]['lr']==scheduler.get_last_lr()[0]
def restore_rng(state):
    random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'])
    if torch.cuda.is_available():torch.cuda.set_rng_state_all(state['cuda_rng'])
