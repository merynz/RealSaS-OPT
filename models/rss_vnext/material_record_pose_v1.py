from __future__ import annotations

"""Predicted canonical pose and sparse G transport on actor-local addresses.

Local rotations are expressed in the common bind basis, not source DOF
frames. This is an A-pose hypothesis, not a qualified physical control.
No native target rig, vertex map, or source skin matrix is consumed here.
"""
from dataclasses import dataclass
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .material_record_condition_v1 import MaterialShapeProposalV1, G_WIDTH


def _parents(parents, j):
    if (type(parents) is not tuple or len(parents) != j or j < 1
            or any(type(p) is not int or p < -1 or p >= i for i,p in enumerate(parents))):
        raise ValueError('MATERIAL_POSE_PARENT_DOMAIN')


def predicted_canonical_skin_matrices_v1(pivots: Tensor, parents: tuple[int,...],
        rotation6d: Tensor, root_delta: Tensor) -> Tensor:
    """Compose local rotations about predicted bind pivots, including forests."""
    j=len(pivots)
    _parents(parents,j)
    if (pivots.shape!=(j,3) or rotation6d.shape!=(j,6) or root_delta.shape!=(j,3)
            or any(t.device!=pivots.device or not t.is_floating_point()
                   or not bool(torch.isfinite(t).all()) for t in (pivots,rotation6d,root_delta))):
        raise ValueError('MATERIAL_POSE_JOINT_DOMAIN')
    dtype=torch.float64 if pivots.dtype==torch.float64 else torch.float32
    with torch.autocast(device_type=pivots.device.type,enabled=False):
        x=pivots.to(dtype); a,b=rotation6d.to(dtype).split(3,-1)
        if bool((a.norm(dim=-1)<1e-6).any()): raise ValueError('MATERIAL_POSE_ROTATION_DEGENERATE')
        u=F.normalize(a,dim=-1); v=b-(u*b).sum(-1,keepdim=True)*u
        if bool((v.norm(dim=-1)<1e-6).any()): raise ValueError('MATERIAL_POSE_ROTATION_DEGENERATE')
        v=F.normalize(v,dim=-1); local=torch.stack((u,v,torch.cross(u,v,dim=-1)),-1)
        rs=[]; ts=[]
        for i,p in enumerate(parents):
            if p==-1:
                r=local[i]; posed=x[i]+root_delta[i].to(dtype)
            else:
                r=rs[p]@local[i]; posed=rs[p]@x[i]+ts[p]
            rs.append(r);ts.append(posed-r@x[i])
        upper=torch.cat((torch.stack(rs),torch.stack(ts)[...,None]),-1)
        return torch.cat((upper,upper.new_tensor([0,0,0,1]).expand(j,1,4)),1)


def _skin_domain(x,w,m):
    if (x.ndim!=2 or x.shape[-1]!=3 or not len(x) or w.ndim!=2 or w.shape[0]!=len(x)
            or m.shape!=(w.shape[1],4,4) or not w.shape[1]
            or any(t.device!=x.device or not t.is_floating_point() or not bool(torch.isfinite(t).all()) for t in (x,w,m))
            or bool((w<0).any()) or bool(((w.sum(-1)-1).abs()>1e-4).any())
            or not torch.equal(m[:,3],m.new_tensor([0,0,0,1]).expand(len(m),4))):
        raise ValueError('MATERIAL_POSE_SKIN_DOMAIN')


def bind_to_canonical_v1(x:Tensor,w:Tensor,m:Tensor)->Tensor:
    from .animation_ready_mesh import posed_lbs_from_joint_matrices
    _skin_domain(x,w,m)
    dtype=torch.float64 if x.dtype==torch.float64 else torch.float32
    with torch.autocast(device_type=x.device.type,enabled=False):
        return posed_lbs_from_joint_matrices(x.to(dtype)[None],w.to(dtype)[None],m.to(dtype)[None,None])[0,0]


def native_trs_replay_candidate_v1(x:Tensor,w:Tensor,*,parents,translation,rotation6d,logscale,
        inverse_bind,output_origin_offset):
    """Explicit native-local execution candidate through the existing indexed LBS.

    The provided parameters may be predicted or source-measured. This function
    neither grants teacher authority nor claims the current head predicts them.
    The fixed chart-origin translation is applied AFTER blending; source weight
    sums are not silently renormalized. Existing rigid paths remain unchanged.
    """
    from .native_local_trs_pose_v1 import native_local_trs_skin_matrices_v1
    if (not isinstance(output_origin_offset,Tensor) or output_origin_offset.shape!=(3,)
            or output_origin_offset.device!=x.device or not output_origin_offset.is_floating_point()
            or not bool(torch.isfinite(output_origin_offset).all())):
        raise ValueError("MATERIAL_NATIVE_TRS_ORIGIN_HOLD")
    m=native_local_trs_skin_matrices_v1(parents,translation,rotation6d,logscale,inverse_bind)
    y=bind_to_canonical_v1(x,w,m)
    return y+output_origin_offset.to(y.dtype)


def native_reference_trs_terms_v1(bind, predicted, *, parents, skin, reference_xyz,
        reference_joints, target, area):
    """Differentiable native reference pose closure on the current indexed ABI.

    The source target is used only by the loss. Predicted world matrices,
    affine inverse bind, skin and chart offset are the sole replay inputs.
    Caller is responsible for independently qualified target and action order.
    This function does not grant teacher admission.
    """
    from .material_bind_relation_v1 import NativeMaterialBindRelationV1,basis6d_v1
    from .native_local_trs_pose_v1 import native_local_trs_worlds_v1
    fields={"translation","rotation6d","logscale","output_origin_offset"}
    if (not isinstance(bind,NativeMaterialBindRelationV1) or
            type(predicted) is not dict or set(predicted)!=fields or
            type(target) is not dict or set(target)!=fields|{"reference_xyz"}):
        raise ValueError("MATERIAL_NATIVE_REFERENCE_TARGET_FIELDS")
    j=len(bind.parameters);_parents(parents,j)
    shapes=dict(translation=(j,3),rotation6d=(j,6),logscale=(j,3),output_origin_offset=(3,))
    x=bind.xyz
    if (x.ndim!=2 or x.shape[-1]!=3 or reference_xyz.shape!=x.shape or
            target["reference_xyz"].shape!=x.shape or reference_joints.shape!=(j,3) or
            area.shape!=(len(x),) or not len(x) or skin.shape!=(len(x),j) or
            any(predicted[k].shape!=v or target[k].shape!=v for k,v in shapes.items()) or
            any(t.device!=x.device or not t.is_floating_point() or not bool(torch.isfinite(t).all())
                for t in (*predicted.values(),*target.values(),reference_xyz,reference_joints,area)) or
            bool((area<0).any()) or not bool(area.sum()>0)):
        raise ValueError("MATERIAL_NATIVE_REFERENCE_TARGET_DOMAIN")
    with torch.autocast(device_type=x.device.type,enabled=False):
        p={k:v for k,v in predicted.items() if k!="output_origin_offset"}
        q={k:target[k].detach().to(p[k]) for k in p}
        # Validate the target TRS domain, never project an invalid source to rigid.
        native_local_trs_worlds_v1(parents,**q)
        world=native_local_trs_worlds_v1(parents,**p)
        matrices=world@bind.inverse_bind().to(world)
        offset=predicted["output_origin_offset"].to(world)
        replay=bind_to_canonical_v1(x,skin,matrices)+offset.to(x)
        joints=world[:,:3,3]+offset
        a=area.to(replay);a=a/a.sum()
        def surface_loss(y):
            return (a*(replay-y.to(replay)).square().sum(-1)).sum()
        terms=dict(
            reference_local_translation=F.mse_loss(p["translation"],q["translation"]),
            reference_local_rotation=F.mse_loss(basis6d_v1(p["rotation6d"]),basis6d_v1(q["rotation6d"])),
            reference_local_logscale=F.mse_loss(p["logscale"],q["logscale"]),
            reference_origin=F.mse_loss(offset,target["output_origin_offset"].detach().to(offset)),
            reference_joint_cycle=F.mse_loss(joints,reference_joints.to(joints)),
            reference_cycle=surface_loss(reference_xyz),
            reference_source_replay=surface_loss(target["reference_xyz"].detach()))
        if any(not bool(torch.isfinite(v)) for v in terms.values()):
            raise ValueError("MATERIAL_NATIVE_REFERENCE_NUMERIC_HOLD")
    return dict(terms=terms,xyz=replay,matrices=matrices,joint_xyz=joints,
                output_origin_offset=offset)


def canonical_to_bind_v1(a:Tensor,w:Tensor,m:Tensor,*,min_singular_value:float,chunk:int=2048)->Tensor:
    """Inverse of the *blended affine*, not a blend of joint inverses."""
    _skin_domain(a,w,m)
    if (type(min_singular_value) not in (int,float) or not 0<min_singular_value<=1
            or type(chunk) is not int or chunk<1):
        raise ValueError('MATERIAL_POSE_INVERSE_POLICY')
    out=[]
    with torch.autocast(device_type=a.device.type,enabled=False):
        for x,skin in zip(a.split(chunk),w.split(chunk)):
            blend=torch.einsum('vj,jkc->vkc',skin.double(),m[:,:3].double())
            linear=blend[:,:,:3]
            if bool((torch.linalg.svdvals(linear.detach()).amin(-1)<min_singular_value).any()):
                raise ValueError('MATERIAL_POSE_INVERSE_SINGULAR_HOLD')
            value,info=torch.linalg.solve_ex(linear,(x.double()-blend[:,:,3])[...,None])
            if bool((info!=0).any()) or not bool(torch.isfinite(value).all()):
                raise ValueError('MATERIAL_POSE_INVERSE_SINGULAR_HOLD')
            out.append(value.squeeze(-1))
    return torch.cat(out).to(torch.float64 if a.dtype==torch.float64 else torch.float32)


@dataclass(frozen=True)
class SparseShapeReadV1:
    features: Tensor
    coverage: Tensor  # sum of interpolation weights with actual sparse support
    grid_xyz: Tensor


def sample_sparse_shape_v1(proposal:MaterialShapeProposalV1,a:Tensor,*,chunk:int=4096)->SparseShapeReadV1:
    """Trilinear sample at explicit A->G coordinate transform.

    Sparse holes and out-of-frame queries remain missing. Normalize only
    observed support, return its mass separately. No nearest-cell fallback.
    Floor/search addresses are discrete; weights are piecewise differentiable.
    """
    proposal.validate()
    if (a.ndim!=2 or a.shape[-1]!=3 or not len(a) or a.device!=proposal.coords.device
            or not a.is_floating_point() or not bool(torch.isfinite(a).all())
            or type(chunk) is not int or chunk<1):
        raise ValueError('MATERIAL_POSE_SPARSE_QUERY_DOMAIN')
    r=proposal.grid_resolution
    def key(c): return (c[...,0]*r+c[...,1])*r+c[...,2]
    keys,order=key(proposal.coords).sort()
    offsets=torch.cartesian_prod(*(torch.arange(2,device=a.device) for _ in range(3)))
    fs=[]; ms=[]; gs=[]
    with torch.autocast(device_type=a.device.type,enabled=False):
        m=proposal.grid_to_a.double()
        for x in a.split(chunk):
            g=torch.linalg.solve(m[:3,:3],(x.double()-m[:3,3]).T).T
            if not bool(torch.isfinite(g).all()): raise ValueError('MATERIAL_POSE_GRID_NONFINITE')
            # Avoid integer overflow for extreme out-of-grid coordinates.
            inside=((g>-1)&(g<r)).all(-1)
            safe=torch.where(inside[:,None],g,torch.zeros_like(g))
            base=safe.floor(); frac=safe-base
            ids=base.long()[:,None]+offsets[None]
            wanted=key(ids); ix=torch.searchsorted(keys,wanted.contiguous()).clamp_max(len(keys)-1)
            valid=inside[:,None]&((ids>=0)&(ids<r)).all(-1)&(keys[ix]==wanted)
            weight=torch.where(offsets[None].bool(),frac[:,None],1-frac[:,None]).prod(-1)*valid
            mass=weight.sum(-1)
            h=(proposal.features[order[ix]].double()*weight[...,None]).sum(1)
            h=h/mass.clamp_min(torch.finfo(torch.float64).tiny)[:,None]
            fs.append(h);ms.append(mass);gs.append(g)
    dtype=torch.float64 if a.dtype==torch.float64 else torch.float32
    return SparseShapeReadV1(torch.cat(fs).to(dtype),torch.cat(ms).to(dtype),torch.cat(gs))


class MaterialCanonicalPoseBridgeV1(nn.Module):
    """Predicted joint features read observation bank; sample G after LBS.

    Parameters belong to the future edit/mechanics stage, not native or
    stationary flow targets. No claim that random weights predict A-pose.
    """
    def __init__(self,width:int,heads:int,*,context_layers=0):
        super().__init__()
        if type(context_layers) is not int or not 0<=context_layers<=16:
            raise ValueError("MATERIAL_POSE_CONTEXT_CAPACITY")
        self.width=width
        self.read=nn.MultiheadAttention(width,heads,batch_first=True)
        self.pose=(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,9))
                   if context_layers else nn.Sequential(nn.LayerNorm(width),nn.Linear(width,9)))
        with torch.no_grad():
            self.pose[-1].weight.mul_(.01)
            self.pose[-1].bias.copy_(torch.tensor([1.,0,0,0,1.,0,0,0,0]))
        self.fuse=(nn.Sequential(nn.Linear(width+G_WIDTH+4,2*width),nn.GELU(),
                                 nn.Linear(2*width,2*width),nn.GELU(),nn.Linear(2*width,width))
                   if context_layers else nn.Sequential(nn.Linear(width+G_WIDTH+4,width),nn.GELU(),nn.Linear(width,width)))
        from .material_observation_context_v8 import PoseForestContextV8
        self.pose_context=PoseForestContextV8(width,heads,context_layers) if context_layers else None

    def matrices(self,ah:Tensor,memory:Tensor,pivots:Tensor,parents:tuple[int,...])->Tensor:
        if (ah.shape!=(1,len(pivots),self.width) or memory.ndim!=3 or memory.shape[0]!=1
                or not memory.shape[1] or memory.shape[-1]!=self.width
                or not bool(torch.isfinite(ah).all() and torch.isfinite(memory).all())):
            raise ValueError('MATERIAL_POSE_CONTEXT_DOMAIN')
        from .material_component_bank_v1 import axis_full_bank_attention_v1
        _parents(parents,len(pivots))
        h=ah+axis_full_bank_attention_v1(self.read,ah,memory)
        if self.pose_context is not None:
            h=self.pose_context(h,memory,pivots,parents)
        y=self.pose(h)[0]
        return predicted_canonical_skin_matrices_v1(pivots,parents,y[:,:6],y[:,6:])

    def read_a(self,proposal:MaterialShapeProposalV1,a:Tensor,h:Tensor,*,coverage_gated=False):
        if h.shape!=(len(a),self.width) or h.device!=a.device or not bool(torch.isfinite(h).all()):
            raise ValueError('MATERIAL_POSE_FEATURE_DOMAIN')
        read=sample_sparse_shape_v1(proposal,a)
        if type(coverage_gated) is not bool:
            raise ValueError("MATERIAL_POSE_COVERAGE_POLICY")
        residual=self.fuse(torch.cat((h,a.to(h),read.features.to(h),read.coverage[:,None].to(h)),-1))
        if coverage_gated:
            # V8: no measured sparse support means preserve the prior, not
            # hallucinate a G-conditioned feature. Partial support gates the
            # residual; normalized G and support mass remain distinct.
            residual=residual*read.coverage[:,None].to(residual)
        fused=h+residual
        if not bool(torch.isfinite(fused).all()):
            raise ValueError("MATERIAL_POSE_FUSED_FEATURE_NONFINITE")
        return fused,read

    def transport(self,proposal:MaterialShapeProposalV1,bind:Tensor,h:Tensor,w:Tensor,m:Tensor):
        a=bind_to_canonical_v1(bind,w,m)
        fused,read=self.read_a(proposal,a,h)
        return a,fused,read


def native_reference_replay_v1(bind_xyz: Tensor, weights: Tensor,
                               posed_global: Tensor, inverse_bind: Tensor,
                               frame: "AnatomicalFrameV1") -> Tensor:
    """Same indexed source vertices; matrices are actual source evidence.
    No claim of feasible reference pose or source admission is issued here.
    """
    from .material_canonical_frame_v1 import AnatomicalFrameV1
    if not isinstance(frame, AnatomicalFrameV1):
        raise TypeError("CANONICAL_FRAME_REQUIRED")
    if (posed_global.ndim != 3 or posed_global.shape[-2:] != (4, 4)
            or inverse_bind.shape != posed_global.shape
            or posed_global.device != inverse_bind.device
            or posed_global.device != bind_xyz.device
            or not bind_xyz.is_floating_point() or not weights.is_floating_point()
            or any(not a.is_floating_point() or not bool(torch.isfinite(a).all())
                   or not torch.equal(a[:, 3], a.new_tensor([0, 0, 0, 1]).expand(len(a), 4))
                   for a in (posed_global, inverse_bind))):
        raise ValueError("CANONICAL_SOURCE_MATRIX_DOMAIN")
    matrices = posed_global.double() @ inverse_bind.double()
    return frame.to_anatomical(bind_to_canonical_v1(bind_xyz.double(), weights.double(), matrices))


@dataclass(frozen=True)
class ReferenceBindRealizationV1:
    bind_xyz: Tensor
    replay_xyz: Tensor
    residual: Tensor
    realization: str


def realize_reference_bind_v1(reference_xyz: Tensor, weights: Tensor, reference_matrices: Tensor,
                              *, min_singular_value: float, max_residual: float,
                              bind_candidate: Tensor | None = None, chunk: int = 2048):
    """One actor's indexed generated bind realization in anatomical coordinates.

    All matrices and skin belong to this candidate, not a donor/native mesh.
    An explicit proposed bind need not be uniquely invertible; it must replay.
    Without that proposal, use only the well-conditioned blended inverse.
    A successful reference cycle alone does not establish motion quality.
    """
    import math
    _skin_domain(reference_xyz, weights, reference_matrices)
    if (type(max_residual) not in (int,float) or not math.isfinite(max_residual)
            or max_residual < 0 or type(min_singular_value) not in (int,float)
            or not 0 < min_singular_value <= 1 or type(chunk) is not int or chunk < 1):
        raise ValueError("MATERIAL_REFERENCE_BIND_POLICY")
    if bind_candidate is None:
        b = canonical_to_bind_v1(reference_xyz, weights, reference_matrices,
                                 min_singular_value=min_singular_value, chunk=chunk)
        mode = "CONDITIONED_BLEND_INVERSE"
    else:
        if bind_candidate.shape != reference_xyz.shape or bind_candidate.device != reference_xyz.device:
            raise ValueError("MATERIAL_REFERENCE_BIND_CANDIDATE_DOMAIN")
        _skin_domain(bind_candidate, weights, reference_matrices)
        b = bind_candidate
        mode = "EXPLICIT_INDEXED_BIND"
    replay = bind_to_canonical_v1(b, weights, reference_matrices)
    residual = (replay.double() - reference_xyz.double()).norm(dim=-1)
    if not bool((residual <= max_residual).all()):
        raise ValueError("MATERIAL_REFERENCE_BIND_REPLAY_HOLD")
    return ReferenceBindRealizationV1(b, replay, residual, mode)


def fuse_selected_canonical_records_v1(bridge,proposal,opened,record_ids,observation_frame):
    """V8 ADD: enrich only selected live slots; never change D, XYZ or counts.

    The decoder record routing keys are kept intact. Local slot features
    receive the same coverage-gated H/G residual as the retained proposal.
    Discrete record/pointer choices are not a differentiable target.
    """
    from dataclasses import replace
    from .material_record_codec_v1 import OpenMaterialRecordsV1
    from .material_observation_anatomical_frame_v1 import ObservationAnatomicalFrameV1
    if (type(opened) is not OpenMaterialRecordsV1
            or type(observation_frame) is not ObservationAnatomicalFrameV1
            or type(record_ids) is not tuple or not record_ids
            or len(set(record_ids))!=len(record_ids)
            or any(type(i) is not int or not 0<=i<len(opened.count_logits) for i in record_ids)):
        raise ValueError("MATERIAL_EDIT_ADD_RECORD_DOMAIN")
    realized=opened.realize()
    counts=realized.offsets.diff()
    selected=torch.zeros_like(counts,dtype=torch.bool)
    selected[list(record_ids)]=True
    live=torch.arange(opened.count_logits.shape[1],device=counts.device)[None]<counts[:,None]
    mask=live&selected[:,None]
    a=opened.xyz[mask]
    grid=(a.double()-observation_frame.center.double())/observation_frame.scale()
    h,read=bridge.read_a(proposal,grid,opened.features[mask],coverage_gated=True)
    features=opened.features.clone()
    features[mask]=h
    return replace(opened,features=features),realized.xyz,read.coverage
