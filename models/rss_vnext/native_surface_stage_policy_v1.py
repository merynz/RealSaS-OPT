"""Mesh flow stage boundaries: fixed voxel statistics and optimizer ownership.

Stats are fitted once on the admitted Stage-I training split, then persisted.
Stage-II learning-rate ratio follows the paper; no per-batch re-normalization.
"""
import math
import torch
from torch import nn


class VoxelLatentStats(nn.Module):
    def __init__(self,mean,std):
        super().__init__()
        m=torch.as_tensor(mean,dtype=torch.float32).detach().clone()
        s=torch.as_tensor(std,dtype=torch.float32).detach().clone()
        if (m.ndim!=1 or not len(m) or s.shape!=m.shape
            or not bool(torch.isfinite(m).all()) or not bool(torch.isfinite(s).all())
            or bool((s<=0).any())):
            raise ValueError('VOXEL_LATENT_STATISTICS_DOMAIN')
        self.register_buffer('mean',m)
        self.register_buffer('std',s)

    @classmethod
    @torch.no_grad()
    def fit(cls,batches):
        # Streaming parallel variance; each row is a flattened spatial cell.
        # Population variance, FP64 accumulation, no silent epsilon floor.
        n=0;mean=m2=None
        for batch in batches:
            if batch.ndim!=5 or not batch.numel() or not bool(torch.isfinite(batch).all()):
                raise ValueError('VOXEL_LATENT_STATISTICS_BATCH')
            x=batch.detach().double().movedim(1,-1).reshape(-1,batch.shape[1]).cpu()
            k=len(x);mu=x.mean(0);ss=(x-mu).square().sum(0)
            if mean is None:
                n=k;mean=mu;m2=ss
            else:
                if mu.shape!=mean.shape:raise ValueError('VOXEL_LATENT_CHANNEL_DRIFT')
                delta=mu-mean
                m2=m2+ss+delta.square()*(n*k/(n+k))
                mean=mean+delta*(k/(n+k));n+=k
        if n<2:raise ValueError('VOXEL_LATENT_STATISTICS_EMPTY')
        return cls(mean,(m2/n).sqrt())

    def _check(self,x):
        if x.ndim!=2 or x.shape[-1]!=len(self.mean) or not bool(torch.isfinite(x).all()):
            raise ValueError('VOXEL_LATENT_TOKEN_DOMAIN')
        return self.mean.to(x),self.std.to(x)

    def standardize(self,x):
        m,s=self._check(x)
        return (x-m)/s

    def restore(self,x):
        m,s=self._check(x)
        return x*s+m


def stage2_parameter_groups(model,*,base_lr):
    """Freeze the target-generating system, fine-tune only voxel encoder+flow.

    Requires explicit reconfiguration if model.train() is called afterwards.
    External IRIS vision/triplane producer must be frozen by its caller.
    """
    if not math.isfinite(base_lr) or base_lr<=0:
        raise ValueError('STAGE2_LEARNING_RATE')
    model.requires_grad_(False)
    model.eval()
    vae=model.iris.voxel_vae
    modules=(vae.input,vae.enc,vae.down,vae.posterior)
    voxel=[]
    for module in modules:
        module.requires_grad_(True)
        module.train()
        voxel.extend(module.parameters())
    model.flow.requires_grad_(True)
    model.flow.train()
    flow=list(model.flow.parameters())
    a={id(p) for p in voxel};b={id(p) for p in flow}
    if not a or not b or a&b or (a|b)!={id(p) for p in model.parameters() if p.requires_grad}:
        raise RuntimeError('STAGE2_OPTIMIZER_OWNERSHIP_DRIFT')
    return [{'params':flow,'lr':base_lr,'name':'surface_flow'},
            {'params':voxel,'lr':base_lr*.25,'name':'voxel_encoder'}]
