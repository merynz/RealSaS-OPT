"""Research-only support-margin and annealing diagnostics."""
import math
import torch
import torch.nn.functional as F

MODES=('CONTINUE_DUAL','ANNEAL_LR','WEAK_MARGIN','FIT_ONLY_MINING')

def lr_scale_v132(mode,step,steps):
    if mode not in MODES:raise ValueError(mode)
    if not 0<=step<=steps or steps<1:raise ValueError((step,steps))
    return .1+.4*(1+math.cos(math.pi*step/steps))/2 if mode=='ANNEAL_LR' else 1.

def signed_margin_v132(s,t):
    return torch.where(t>0,s,-s).amin(-1)

@torch.no_grad()
def weak_anchor_v132(s,t,threshold=.5):
    m=signed_margin_v132(s,t)
    correct=((s>=0)==(t>0)).all(-1)
    return correct & (m<threshold)

def weak_margin_loss_v132(s,t,weak):
    # Worst signed relation only, for the fixed warm weak-correct stratum.
    # Native labels are supervision, not an inference-time mask.
    m=signed_margin_v132(s,t)
    return (F.relu(1.-m).square()*weak).sum()/weak.sum().clamp_min(1)
