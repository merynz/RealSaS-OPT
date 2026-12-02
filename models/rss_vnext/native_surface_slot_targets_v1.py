"""Reference squared-Euclidean Sobol assignment with deterministic tie order.

Canonical sorting changes only the tie policy, not the transport objective.
A production large-N backend remains required; refuse oversized dense costs.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import Tensor
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class SlotTargets:
    clean: Tensor
    slot_xyz: Tensor
    vertex_to_slot: Tensor


def sobol_slots(n,device,dtype):
    if n<1:
        raise ValueError("SOBOL_SLOT_COUNT")
    return (torch.quasirandom.SobolEngine(3,scramble=False).draw(n)*2-1).to(device=device,dtype=dtype)


def exact_slot_targets(z,xyz,n,*,max_cost_elements):
    if (z.ndim!=2 or not len(z) or xyz.shape!=(len(z),3)
        or xyz.device!=z.device or not xyz.is_floating_point() or not z.is_floating_point()
        or n<len(z) or n*len(z)>max_cost_elements):
        raise ValueError("OT_ADDRESS_OR_WORKSPACE_EXCEEDED")
    if not bool(torch.isfinite(xyz).all()) or not bool(torch.isfinite(z).all()):
        raise ValueError("OT_SOURCE_DOMAIN")
    # Float64 matching avoids precision collapse when two coordinates differ
    # by much less than one latent slot spacing. Sorting is independent of
    # original vertex IDs; latent values break exact-coordinate ties.
    with torch.no_grad():
        a=xyz.detach().double().cpu().numpy()
        lat=z.detach().double().cpu().numpy()
        order=np.lexsort(tuple(np.concatenate((a,lat),1).T[::-1]))
        a=a[order]
        b=sobol_slots(n,torch.device('cpu'),torch.float64).numpy()
        cost=(a*a).sum(1)[:,None]+(b*b).sum(1)[None]-2*a@b.T
        rows,cols=linear_sum_assignment(cost)
        if not np.array_equal(rows,np.arange(len(z))):
            raise RuntimeError("OT_NOT_INJECTIVE")
        source_to_slot=np.empty(len(z),dtype=np.int64)
        source_to_slot[order]=cols
        ix=torch.as_tensor(source_to_slot,device=z.device,dtype=torch.long)
    slot=sobol_slots(n,z.device,z.dtype)
    clean=torch.cat((z.new_zeros(n,z.shape[-1]),z.new_full((n,1),-1.)),1)
    clean=clean.index_copy(0,ix,torch.cat((z,z.new_ones(len(z),1)),1))
    return SlotTargets(clean,slot,ix)
