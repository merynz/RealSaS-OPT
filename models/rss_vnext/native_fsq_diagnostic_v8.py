"""Diagnostic only: isolate quantization from support pruning and codec fit.

Same indexed surface, joint features and decoder for every path. No learned
capacity admission, source correspondence, or change to the objective.
"""
from __future__ import annotations
import math
import torch

@torch.no_grad()
def native_fsq_rate_distortion_v8(*,latent,token_ids,quantizer,continuous_dense,
        hard_dense,hard_sparse,target,mass):
    if (latent.ndim!=4 or token_ids.shape!=latent.shape[:-1]
            or token_ids.dtype!=torch.long or latent.shape[-1]!=len(quantizer.levels)
            or target.ndim!=2 or not target.numel()
            or latent.shape[0]!=1 or latent.shape[1]!=target.shape[1]
            or mass.shape!=(len(target),)):
        raise ValueError("NATIVE_FSQ_DIAGNOSTIC_DOMAIN")
    for x in (continuous_dense,hard_dense,hard_sparse,target):
        if (x.shape!=target.shape or x.device!=target.device or not x.is_floating_point()
                or not bool(torch.isfinite(x).all()) or bool((x<0).any())
                or not torch.allclose(x.sum(-1),torch.ones_like(x[:,0]),atol=1e-5,rtol=0)):
            raise ValueError("NATIVE_FSQ_DIAGNOSTIC_SIMPLEX")
    if (mass.device!=target.device or not mass.is_floating_point()
            or not bool(torch.isfinite(mass).all()) or bool((mass<0).any())
            or float(mass.sum())<=0 or not bool(torch.isfinite(latent).all())):
        raise ValueError("NATIVE_FSQ_DIAGNOSTIC_MASS_OR_LATENT")
    expected=quantizer(latent)[1]
    if not torch.equal(expected,token_ids):
        raise ValueError("NATIVE_FSQ_DIAGNOSTIC_TOKEN_DRIFT")
    area=mass.double()/mass.double().sum()
    def tv(a,b):
        return float(.5*(area*(a.double()-b.double()).abs().sum(-1)).sum())
    slots=[]
    for col in token_ids[0].T:
        counts=torch.bincount(col,minlength=quantizer.vocab_size)
        prob=counts[counts>0].double()/len(col)
        slots.append(dict(used_symbols=int(len(prob)),observations=int(len(col)),
            empirical_entropy_bits=float(-(prob*prob.log2()).sum()),
            largest_symbol_fraction=float(prob.max()),
            vocabulary_size=quantizer.vocab_size))
    inds=quantizer.token_ids_to_indices(token_ids)
    levels=torch.tensor(quantizer.levels,device=inds.device)
    bounded=latent.tanh()
    hard=quantizer.token_ids_to_codes(token_ids).to(bounded)
    return dict(schema="BUSTED.NativeFSQRateDistortionDiagnostic.v8",
        source_joint_count=target.shape[1],tokens_per_joint=token_ids.shape[-1],
        scalar_levels=list(quantizer.levels),
        nominal_bits_per_joint=token_ids.shape[-1]*math.log2(quantizer.vocab_size),
        slot_usage=slots,scalar_endpoint_fraction=( (inds==0)|(inds==levels-1)).float().mean((0,1,2)).tolist(),
        bounded_latent_saturation_fraction=float((bounded.abs()>.99).float().mean()),
        latent_quantization_mse=float((bounded-hard).square().mean()),
        continuous_to_source_tv=tv(continuous_dense,target),
        hard_dense_to_source_tv=tv(hard_dense,target),
        hard_sparse_to_source_tv=tv(hard_sparse,target),
        quantization_only_tv=tv(continuous_dense,hard_dense),
        support_pruning_only_tv=tv(hard_dense,hard_sparse),
        checkpoint_fit_or_capacity_admitted=False,heldout_pose_evaluated=False)
