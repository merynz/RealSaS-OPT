from __future__ import annotations

"""Memory-bounded exact-forward K-sparse (4/8/12) source FSQ teacher for MIRA V6.

The legacy MIRA encoder expands [B,J,V,H] activations; Pieta SK190 requires
55,794 x 495 x H. TESSA refinement can merge two 4-sparse vertex teachers into up to 8
source-positive influences; never silently prune these to four.

This preserves the identical vertex_encode, joint_encode,
latent_head, FSQ codebook and hard-token decoder. The source loss remains
train-only. It does NOT invent an M* correspondence or source joint labels.

At a given joint, most vertices have zero weights. Encode all zero-weight
vertices ONCE, and only the source-positive (vertex,joint) pairs separately.
Area-weighted means use index_add; maximum pooling excludes each joint's
positive vertices from the common baseline before combining active maxima.
The max selector is detached, as with argmax; gradient goes through the
selected exact baseline/active embedding values. Ties select the first stable
baseline index rather than the dense amax subgradient split at tied vertices.
"""

import math

import torch
from torch import Tensor
import torch.nn.functional as F

from .humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
from models.mira.skin_fsq_codec_v6 import MIRASkinFSQCodecV6

SPARSE_ENCODER_SCHEMA = "BUSTED.MIRASourceSparseFSQEncoder.v1"


def _check(codec: MIRASkinFSQCodecV6, indices: Tensor, weights: Tensor,
           vertex_features: Tensor, joint_features: Tensor, mass: Tensor):
    if type(codec) is not MIRASkinFSQCodecV6:
        raise ValueError("MIRA_SPARSE_SOURCE_CODEC_TYPE")
    b, n, j = codec._check_inputs(vertex_features, joint_features)
    qualify_humanoid_skin_capacity_v1(vertex_count=n, joint_count=j)
    if (
        indices.ndim != 3 or indices.shape[:2] != (b, n)
        or not 1 <= indices.shape[-1] <= 12
        or indices.dtype != torch.long
        or weights.shape != indices.shape or not weights.is_floating_point()
        or not torch.is_floating_point(vertex_features)
        or weights.device != vertex_features.device
        or joint_features.device != vertex_features.device
        or indices.device != vertex_features.device
        or mass.shape != (b, n) or not mass.is_floating_point()
        or mass.device != vertex_features.device
        or not bool(torch.isfinite(weights).all())
        or not bool(torch.isfinite(vertex_features).all())
        or not bool(torch.isfinite(joint_features).all())
        or not bool(torch.isfinite(mass).all())
        or bool((weights < 0).any()) or bool((weights > 1).any())
        or bool((indices < 0).any()) or bool((indices >= j).any())
        or bool((mass < 0).any()) or bool((mass.sum(dim=1) <= 0).any())
        or not bool(torch.allclose(weights.sum(-1), torch.ones_like(weights[...,0]),
                                    atol=1e-6,rtol=0.))
    ):
        raise ValueError("MIRA_SPARSE_SOURCE_DOMAIN_INVALID")
    # Repeated positive joint indices cannot be represented by separate
    # (vertex,joint) embeddings: dense teacher would sum these influences.
    active = torch.nonzero(weights > 0, as_tuple=False)
    bidx, vidx, sidx = active.unbind(-1)
    jidx = indices[bidx,vidx,sidx]
    key = (bidx * j + jidx) * n + vidx
    if torch.unique(key).numel() != key.numel():
        raise ValueError("MIRA_SPARSE_SOURCE_DUPLICATE_POSITIVE_JOINT")
    return b, n, j, bidx, vidx, sidx, jidx, key


def _zero_source_baseline_max(
    baseline: Tensor, mass: Tensor, occupied: Tensor,
    *, rank_window: int,
) -> Tensor:
    """Max over *zero-weight* positive-area vertices for each source joint.

    Stable channelwise sorting once avoids materializing [B,J,V,H]. Each
    window tests all joints against the highest remaining baseline candidates.
    If a joint influences all vertices, its zero max is -inf (the active
    branch necessarily contributes a finite max).
    """
    b, n, h = baseline.shape
    j = occupied.shape[1]
    with torch.no_grad():
        ordered = torch.argsort(baseline.detach(),dim=1,
                                descending=True,stable=True)
        valid_area = mass > 0
        found = torch.zeros((b,j,h), device=baseline.device,dtype=torch.bool)
        selected = torch.zeros((b,j,h),device=baseline.device,dtype=torch.long)
        for start in range(0,n,rank_window):
            stop=min(n,start+rank_window)
            ids=ordered[:,start:stop,:]
            k=stop-start
            eligibility = ~occupied.unsqueeze(-1).expand(b,j,n,h).gather(
                2,ids[:,None,:,:].expand(b,j,k,h))
            area_good = valid_area.unsqueeze(-1).expand(b,n,h).gather(1,ids)
            eligibility &= area_good[:,None,:,:]
            present = eligibility.any(dim=2)
            first = eligibility.int().argmax(dim=2)
            picked = ids[:,None,:,:].expand(b,j,k,h).gather(
                2, first.unsqueeze(2)).squeeze(2)
            selected = torch.where(present & ~found,picked,selected)
            found |= present
            if bool(found.all()):
                break
    source = baseline[
        torch.arange(b,device=baseline.device)[:,None,None],
        selected,
        torch.arange(h,device=baseline.device)[None,None,:],
    ]
    return torch.where(found,source,torch.full_like(source,-math.inf))


def sparse_source_fsq_latents_v1(
    codec: MIRASkinFSQCodecV6,
    source_joint_indices_4: Tensor,
    source_weights_4: Tensor,
    vertex_features: Tensor,
    joint_features: Tensor,
    *, surface_vertex_mass: Tensor,
    rank_window: int = 32,
) -> Tensor:
    """One-to-one sparse *forward* equivalent to dense MIRA source latents."""
    if type(rank_window) is not int or not 1 <= rank_window <= 512:
        raise ValueError("MIRA_SPARSE_SOURCE_RANK_WINDOW_INVALID")
    (b,n,j,bi,vi,si,ji,flat) = _check(
        codec,source_joint_indices_4,source_weights_4,
        vertex_features,joint_features,surface_vertex_mass,
    )
    area=surface_vertex_mass.detach().float()
    totals=area.sum(dim=1)
    zero=torch.zeros((b,n,1),device=vertex_features.device,
                     dtype=vertex_features.dtype)
    baseline=codec.vertex_encode(torch.cat((vertex_features,zero),dim=-1))
    h=baseline.shape[-1]
    sparse_w=source_weights_4[bi,vi,si].unsqueeze(-1)
    positive=codec.vertex_encode(torch.cat((
        vertex_features[bi,vi],
        sparse_w.to(dtype=vertex_features.dtype),
    ),dim=-1))
    baseline_weighted=(baseline.float()*area[:,:,None]).sum(dim=1)
    delta=(positive.float()-baseline[bi,vi].float())*area[bi,vi,None]
    correction=torch.zeros((b*j,h),device=vertex_features.device,
                           dtype=torch.float32).index_add(0,bi*j+ji,delta)
    mean=((baseline_weighted[:,None,:]+correction.view(b,j,h))
          /totals[:,None,None]).to(dtype=baseline.dtype)

    occupied=torch.zeros((b,j,n),device=vertex_features.device,
                         dtype=torch.bool)
    occupied[bi,ji,vi]=True
    zero_max=_zero_source_baseline_max(
        baseline,area,occupied,rank_window=rank_window,
    )
    pos_for_max=positive.masked_fill(
        ~(area[bi,vi,None] > 0),-math.inf,
    )
    positive_max=torch.full((b*j,h),-math.inf,
                            device=vertex_features.device,
                            dtype=positive.dtype).scatter_reduce(
        0,(bi*j+ji)[:,None].expand(-1,h),pos_for_max,
        reduce="amax",include_self=True,
    ).reshape(b,j,h)
    maximum=torch.maximum(zero_max,positive_max)
    if not bool(torch.isfinite(maximum).all()):
        raise ValueError("MIRA_SPARSE_SOURCE_MAX_POOL_EMPTY")
    joint_state=codec.joint_encode(joint_features)
    latent=codec.latent_head(torch.cat((mean,maximum,joint_state),dim=-1))
    return latent.view(b,j,codec.config.tokens_per_joint,codec.config.latent_dim)


def sparse_source_ste_fsq_tokens_v1(
    codec: MIRASkinFSQCodecV6,
    source_joint_indices_4: Tensor, source_weights_4: Tensor,
    vertex_features: Tensor, joint_features: Tensor,
    *, surface_vertex_mass: Tensor, rank_window: int = 32,
) -> tuple[Tensor,Tensor,Tensor]:
    """Trainable MIRA FSQ hard tokens, same codec/STE/commitment as dense."""
    latent=sparse_source_fsq_latents_v1(
        codec,source_joint_indices_4,source_weights_4,
        vertex_features,joint_features,
        surface_vertex_mass=surface_vertex_mass,rank_window=rank_window,
    )
    codes, token_ids, hard=codec.quantizer(latent)
    commitment=F.mse_loss(torch.tanh(latent),hard.detach())
    return token_ids,codes,commitment


def sparse_source_influence_fsq_latents_v1(
    codec: MIRASkinFSQCodecV6, source_joint_indices: Tensor,
    source_weights: Tensor, vertex_features: Tensor, joint_features: Tensor,
    *, surface_vertex_mass: Tensor,
) -> Tensor:
    """R4 candidate: influence-mass mean and positive-area support max.

    Same existing encoder, latent head and FSQ width. Only source-teacher
    pooling changes. No source support is supplied to the decoder. Zero
    influence joints keep their native address and joint feature; their two
    source pooling vectors are zero. This is a diagnostic alternative, not
    an automatic replacement of the historical checkpoint pooling ABI.
    """
    b,n,j,bi,vi,si,ji,_ = _check(codec,source_joint_indices,source_weights,
        vertex_features,joint_features,surface_vertex_mass)
    area=surface_vertex_mass.detach().float()
    w=source_weights[bi,vi,si].detach()
    mass=area[bi,vi]*w.float()
    positive=codec.vertex_encode(torch.cat((vertex_features[bi,vi],
        w[:,None].to(vertex_features)),dim=-1))
    h=positive.shape[-1]
    index=bi*j+ji
    totals=mass.new_zeros(b*j).index_add(0,index,mass)
    known=totals>0
    safe=torch.where(known,totals,torch.ones_like(totals))
    mean=mass.new_zeros((b*j,h)).index_add(0,index,positive.float()*mass[:,None])/safe[:,None]
    z=positive.masked_fill(~(area[bi,vi,None]>0),-math.inf)
    maximum=positive.new_full((b*j,h),-math.inf).scatter_reduce(
        0,index[:,None].expand(-1,h),z,reduce="amax",include_self=True)
    maximum=torch.where(known[:,None],maximum,torch.zeros_like(maximum))
    mean=mean.to(positive).reshape(b,j,h)
    maximum=maximum.reshape(b,j,h)
    latent=codec.latent_head(torch.cat((mean,maximum,codec.joint_encode(joint_features)),dim=-1))
    return latent.view(b,j,codec.config.tokens_per_joint,codec.config.latent_dim)


__all__ = [
    "SPARSE_ENCODER_SCHEMA", "sparse_source_fsq_latents_v1",
    "sparse_source_influence_fsq_latents_v1",
    "sparse_source_ste_fsq_tokens_v1",
]