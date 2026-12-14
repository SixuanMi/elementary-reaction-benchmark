"""Fixed reactant quantum conditions; seven node channels, one Mayer value.
Inputs are standardized offline with TRAIN-ONLY statistics. Availability masks
are separate from values; finite missing values must never imply observation.
"""
import torch
from torch import nn

NODE_FEATURES = ('mulliken_charge', 'd4_alpha', 'population_s', 'population_p',
                 'population_d', 'local_softness_plus', 'local_softness_minus')

class QuantumCondition(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.node = nn.Sequential(nn.Linear(14,128),nn.SiLU(),nn.Linear(128,width))
        self.pair = nn.Sequential(nn.Linear(3,64),nn.SiLU(),nn.Linear(64,width))
        # ID d populations are identically zero: avoid a random OOD-only effect.
        with torch.no_grad():
            self.node[0].weight[:,4].zero_()
        for block in (self.node,self.pair):
            nn.init.zeros_(block[-1].weight); nn.init.zeros_(block[-1].bias)

    def forward(self, node, node_observed, mayer, pair_observed, same_fragment, valid):
        # valid: real atoms, including explicit hydrogen; not bond existence.
        b,n = valid.shape
        if node.shape != (b,n,7) or node_observed.shape != node.shape:
            raise ValueError('Expected node values/masks [B,N,7]')
        if any(x.shape != (b,n,n) for x in (mayer,pair_observed,same_fragment)):
            raise ValueError('Expected pair values/masks [B,N,N]')
        # Check BEFORE encoding; never let NaN * 0 enter the network.
        observed = node_observed.bool() & valid.unsqueeze(-1)
        pairs = valid.unsqueeze(1) & valid.unsqueeze(2)
        pair_observed = pair_observed.bool() & pairs
        node = torch.where(observed,node,torch.zeros_like(node))
        mayer = torch.where(pair_observed,mayer,torch.zeros_like(mayer))
        # Finite checks belong to preprocessing/tests to avoid GPU synchronization.
        h=self.node(torch.cat((node,observed.to(node.dtype)),dim=-1))
        p=self.pair(torch.stack((mayer,pair_observed.to(mayer.dtype),same_fragment.to(mayer.dtype)),dim=-1))
        return h.masked_fill(~valid.unsqueeze(-1),0),p.masked_fill(~pairs.unsqueeze(-1),0)
