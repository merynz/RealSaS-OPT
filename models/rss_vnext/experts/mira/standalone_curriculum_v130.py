"""Research-only readout curriculum; source W remains encoder-only."""
import math
import torch

MODES=('CONTINUE_DUAL','FIXED_LATENT_PROBE','ADAPTIVE_STANDALONE','GRADUAL_HANDOFF')

def legacy_weight_v130(mode, step):
    if mode=='CONTINUE_DUAL':return 1.
    if mode=='GRADUAL_HANDOFF':return max(0.,1.-step/1536.)
    if mode in MODES:return 0.
    raise ValueError(mode)

def mechanics_ramp_v130(mode,step):
    return 1. if mode=='CONTINUE_DUAL' else min(1.,max(0.,(step-512)/512.))

def configure_v130(mode, model, codec, extension, dual):
    if mode not in MODES:raise ValueError(mode)
    for m in (model,codec,extension):m.requires_grad_(mode=='CONTINUE_DUAL')
    dual.requires_grad_(True)
    if mode=='FIXED_LATENT_PROBE':
        dual.requires_grad_(False);dual.relation.requires_grad_(True)

def reset_readout_v130(dual,seed=13003):
    # Identical fresh pairwise readout for B/C, including nonzero output init.
    with torch.random.fork_rng(devices=[dual.relation[0].weight.device.index] if dual.relation[0].weight.is_cuda else []):
        torch.manual_seed(seed)
        for layer in dual.relation:
            if isinstance(layer,torch.nn.Linear):layer.reset_parameters()

def compose_v130(dual_logits, legacy_readout, alpha):
    if alpha==0:return dual_logits
    s,w=legacy_readout();ds,dw=dual_logits
    return alpha*s+ds,alpha*w+dw

def calibrate_v130(base,mean,tail,parameters):
    """Measure actual trainable parameter gradients, not just loss values."""
    params=tuple(p for p in parameters if p.requires_grad)
    def norm(loss):
        gs=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        return math.sqrt(sum(float(g.detach().float().square().sum()) for g in gs if g is not None))
    b,m,t=map(norm,(base,mean,tail))
    if not all(math.isfinite(x) for x in (b,m,t)) or b<=0:raise ValueError('V130_CALIBRATION_INVALID')
    # zero gradient => no useful signal on this calibration batch, log and keep zero until next phase.
    return dict(base_parameter_grad=b,mean_parameter_grad=m,tail_parameter_grad=t,mean_coefficient=min(1e4,.25*b/m) if m>0 else 0.,tail_coefficient=min(1e4,.25*b/t) if t>0 else 0.)
