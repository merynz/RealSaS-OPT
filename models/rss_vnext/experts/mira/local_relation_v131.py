"""V131 research diagnostics. No source labels in readout."""
import torch
from torch import nn
import torch.nn.functional as F

MODES=('CONTINUE_DUAL','LOCAL_STABILITY','CONTINUE_STANDALONE','STRUCTURED_STANDALONE')

def combined_v131(mode):
    if mode not in MODES: raise ValueError(mode)
    return mode in MODES[:2]

class BilinearCompatibilityV131(nn.Module):
    def __init__(self,dim=16):
        super().__init__()
        self.kernel=nn.Parameter(torch.zeros(2,dim,dim))
    def forward(self,zv,zj):
        q=torch.einsum('vd,kde,je->vjk',zv,self.kernel,zj)
        return q[...,0],q[...,1]

@torch.no_grad()
def fit_hard_pool_v131(pred,target,matrices,bind,pose_error,k=2048):
    error=torch.cat([pose_error(pred[i:i+512],target[i:i+512],matrices,bind[i:i+512]).amax(0) for i in range(0,len(pred),512)])
    return error.topk(min(k,len(error))).indices.cpu()

def preservation_v131(s,t,anchor):
    # Anchor only identifies rows correctly decoded at warm start. Labels are
    # ALWAYS native source support, not predicted labels or teacher logits.
    y=t>0; pos=(F.relu(1-s).square()*y).sum(-1)/y.sum(-1).clamp_min(1)
    neg=F.relu(1+s).square().masked_fill(y,0).topk(min(8,s.shape[-1]),dim=-1).values.mean(-1)
    return ((pos+neg)*anchor).sum()/anchor.sum().clamp_min(1)
