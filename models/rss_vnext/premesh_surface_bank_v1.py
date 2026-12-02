"""Pre-decode surface memory from the actual generative flow.

Single actor, same hard existence selection and Euler/CFG solver as inference.
Neither native latent targets nor native skeletons enter this interface.
The articulation prior must be predicted upstream; the caller must qualify
its provenance. Sobol slot positions are addresses, NOT decoded vertices.
No downstream production dispatcher or admission is asserted.
"""
from dataclasses import dataclass
import torch
from .latent_domain_readout_v1 import LatentBanks


@dataclass(frozen=True)
class PremeshSurfaceBank:
    banks: LatentBanks
    slot_ids: torch.Tensor
    slot_xyz: torch.Tensor
    existence: torch.Tensor


def generate_premesh_bank(flow, *, count, image, image_xyz, voxel, voxel_xyz,
                          articulation_prior, prior_xyz, steps, guidance, generator=None):
    if (flow.rig is None or articulation_prior.ndim != 2 or not len(articulation_prior)
        or articulation_prior.shape[1] != flow.rig.in_features
        or prior_xyz.shape != (len(articulation_prior),3)):
        raise ValueError('PREMESH_PREDICTED_ARTICULATION_PRIOR_REQUIRED')
    result = flow.rollout(count,image=image,image_xyz=image_xyz,voxel=voxel,voxel_xyz=voxel_xyz,
                          rig=articulation_prior,rig_xyz=prior_xyz,steps=steps,guidance=guidance,
                          generator=generator)
    if not len(result['latent']):
        raise ValueError('PREMESH_EMPTY_GENERATED_SURFACE')
    if not bool(torch.isfinite(result['existence']).all() and torch.isfinite(result['latent']).all()):
        raise ValueError('PREMESH_NONFINITE_GENERATION')
    # Do not append Sobol xyz as if it were true surface position. Keep slot
    # lineage explicit for later decoder use. Hard active IDs have no gradient.
    return PremeshSurfaceBank(LatentBanks(result['latent'][None],articulation_prior[None]),
                             result['slot_ids'],result['slot_xyz'],result['existence'])
