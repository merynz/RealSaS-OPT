"""Recover a coherent bind carrier from generated reference rows and raw graph.

This is an opt-in numeric bridge, not a source simulator or a training receipt.
Unobserved, unsupported or morph rows cannot be silently promoted to skin.
"""
from dataclasses import dataclass
import math
import torch
from torch import Tensor
from .native_bind_parameter_v1 import inverse_bind_from_parameters_v1
from .native_local_trs_pose_v1 import native_local_trs_worlds_v1
from .experts.axis.native_graph_first_candidate_v1 import native_graph_order_v1
from .mars_generated_geometry_v1 import GeneratedMaterialGeometryV1

SKIN=1
RIGID=2
MORPH=3
UNKNOWN=0

@dataclass(frozen=True)
class GeneratedPhysicalLimitsV1:
    max_condition: float
    min_singular_value: float
    max_reference_replay: float
    max_weights: int
    face_chunk: int=2048

@torch.no_grad()
def realize_generated_physical_v1(*, reference_xyz:Tensor, faces:Tensor, vertex_component_ids:Tensor,
       parents:tuple[int,...], bind_parameters:Tensor, translation:Tensor, rotation6d:Tensor,
       logscale:Tensor, output_origin_offset:Tensor, support_count:Tensor, support_raw:Tensor,
       support_weight:Tensor, row_kind:Tensor, row_valid:Tensor, allow_forest:bool,
       limits:GeneratedPhysicalLimitsV1):
    """Caller declares the entire scope. No nearest transfer, drops or repair."""
    def req(ok,why):
        if not ok: raise ValueError("MARS_GENERATED_PHYSICAL_"+why)
    req(type(limits) is GeneratedPhysicalLimitsV1 and
        all(math.isfinite(x) and x>0 for x in (limits.max_condition,limits.min_singular_value,limits.max_reference_replay))
        and limits.max_condition>=1 and type(limits.max_weights) is int and limits.max_weights>0
        and type(limits.face_chunk) is int and limits.face_chunk>0,"LIMITS")
    req(type(parents) is tuple and type(allow_forest) is bool,"GRAPH")
    order=native_graph_order_v1(parents,allow_forest=allow_forest)
    req(order is not None,"GRAPH")
    n,j=len(reference_xyz),len(parents); dev=reference_xyz.device
    req(j>=4 and n*j<=limits.max_weights,"CAPACITY")
    GeneratedMaterialGeometryV1(reference_xyz,faces,vertex_component_ids).validate()
    for x,shape in ((bind_parameters,(j,15)),(translation,(j,3)),(rotation6d,(j,6)),
                    (logscale,(j,3)),(output_origin_offset,(3,)),(support_weight,(n,4))):
        req(isinstance(x,Tensor) and x.shape==shape and x.device==dev and x.is_floating_point()
            and bool(torch.isfinite(x).all()),"FIELD")
    req(row_valid.shape==(n,) and row_valid.dtype==torch.bool and row_valid.device==dev
        and row_kind.shape==(n,) and row_kind.dtype==torch.long and row_kind.device==dev,"ROW_DOMAIN")
    req(bool(row_valid.all()) and bool(((row_kind==SKIN)|(row_kind==RIGID)).all()),"UNKNOWN_OR_MORPH_HOLD")
    req(support_count.shape==(n,) and support_count.dtype==torch.long and support_count.device==dev
        and support_raw.shape==(n,4) and support_raw.dtype==torch.long and support_raw.device==dev,"SUPPORT")
    active=torch.arange(4,device=dev)[None]<support_count[:,None]
    req(bool(((support_count>=1)&(support_count<=4)).all()),"SUPPORT_WIDTH")
    req(bool(((support_raw>=0)&(support_raw<j)).all()) and bool(((support_raw==0)|active).all()),"ADDRESS")
    dup=(support_raw[:,:,None]==support_raw[:,None,:])&active[:,:,None]&active[:,None,:]
    req(not bool((dup&~torch.eye(4,dtype=torch.bool,device=dev)[None]).any()),"DUPLICATE")
    req(bool((support_weight>=0).all()) and bool(((support_weight>0)==active).all()) and
        torch.allclose(support_weight.double().sum(1),torch.ones(n,dtype=torch.float64,device=dev),atol=1e-6,rtol=0),"SIMPLEX")
    req(bool(((row_kind!=RIGID)|(support_count==1)).all()),"RIGID_SUPPORT")
    # Rigid components have one affine carrier, not a fabricated skin label.
    order=torch.tensor(order,dtype=torch.long,device=dev)
    inv=torch.empty_like(order);inv[order]=torch.arange(j,device=dev)
    causal=tuple(-1 if parents[q]==-1 else int(inv[parents[q]]) for q in order.tolist())
    worlds=native_local_trs_worlds_v1(causal,translation[order].double(),rotation6d[order].double(),logscale[order].double())[inv]
    matrices=worlds@inverse_bind_from_parameters_v1(bind_parameters.double())
    diag=(reference_xyz.double().amax(0)-reference_xyz.double().amin(0)).norm()
    req(bool(diag>1.e-5),"EXTENT")
    binds=[];maxc=0.;mins=float("inf");maxerr=0.
    for i in range(0,n,limits.face_chunk):
        ix=slice(i,i+limits.face_chunk)
        a=(support_weight[ix].double()[:,:,None,None]*matrices[support_raw[ix]]).sum(1)
        M,t=a[:,:3,:3],a[:,:3,3]
        sv=torch.linalg.svdvals(M);cond=sv[:,0]/sv[:,-1]
        req(bool((sv[:,-1]>=limits.min_singular_value).all()) and bool((cond<=limits.max_condition).all()),"INVERSE_CONDITION_HOLD")
        b=torch.linalg.solve(M,(reference_xyz[ix].double()-output_origin_offset.double()-t)[...,None])[...,0]
        # The actual float32 owner boundary is part of the measured replay.
        b=b.float()
        projected=(M@b.double()[...,None])[...,0]+t+output_origin_offset.double()
        err=((projected-reference_xyz[ix].double()).norm(dim=-1)/diag).max()
        req(bool(torch.isfinite(b).all()) and bool(err<=limits.max_reference_replay),"REFERENCE_REPLAY_HOLD")
        maxc=max(maxc,float(cond.max()));mins=min(mins,float(sv[:,-1].min()));maxerr=max(maxerr,float(err))
        binds.append(b)
    b=torch.cat(binds)
    witness=GeneratedMaterialGeometryV1(b,faces,vertex_component_ids).validate()
    dense=torch.zeros((n,j),device=dev,dtype=torch.float32).scatter_add_(1,support_raw,support_weight.float())
    return dict(witness=witness,bind_xyz=b,reference_joints=(worlds[:,:3,3]+output_origin_offset.double()).float(),
        skin=dense,raw_parents=parents,causal_order=order,row_kind=row_kind.clone(),row_valid=row_valid.clone(),
        supervision_skin_mask=row_kind==SKIN,rigid_carrier_mask=row_kind==RIGID,
        max_condition=maxc,min_singular=mins,max_reference_replay=maxerr,training_admission=False)
