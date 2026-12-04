from __future__ import annotations

"""Factory-only rigid skin action gauge diagnostic; never rewrites source data.

Given source actions A[t,j] = G[t,j] @ I[j], test the necessary condition
for one common positive similarity unit conversion between raw bind and posed
coordinates. A joint-local basis change applied to BOTH G and inverse(I)
cancels in A. It cannot remove joint-dependent action scales. Passing this
test does not prove a rigid bind basis, anatomical reference, FK, source
replay or permission to train. Inactive joint/frame authority is separate.
"""
import torch


@torch.no_grad()
def inspect_common_skin_action_scale_v1(posed_global, inverse_bind, active_joints, *, relative_tolerance=1e-5):
    from math import isfinite
    if (not isinstance(posed_global, torch.Tensor)
            or posed_global.ndim != 4 or posed_global.shape[-2:] != (4, 4)
            or min(posed_global.shape[:2]) < 1
            or not isinstance(inverse_bind, torch.Tensor)
            or inverse_bind.shape != posed_global.shape[1:]
            or not isinstance(active_joints, torch.Tensor)
            or active_joints.shape != (posed_global.shape[1],)
            or active_joints.dtype != torch.bool
            or active_joints.device != posed_global.device
            or inverse_bind.device != posed_global.device
            or not bool(active_joints.any())
            or type(relative_tolerance) not in (float, int)
            or not isfinite(relative_tolerance) or not 0 < relative_tolerance < 1):
        raise ValueError("FACTORY_COMMON_SKIN_GAUGE_DOMAIN")
    for x in (posed_global, inverse_bind):
        if (not x.is_floating_point() or not bool(torch.isfinite(x).all())
                or not torch.equal(x[..., 3, :], x.new_tensor([0, 0, 0, 1]).expand_as(x[..., 3, :]))):
            raise ValueError("FACTORY_COMMON_SKIN_GAUGE_AFFINE_DOMAIN")
    g=posed_global[:, active_joints].double()
    i=inverse_bind[active_joints].double()
    a=g @ i
    linear=a[..., :3, :3]
    sigma=torch.linalg.svdvals(linear)
    lo=float(sigma.amin()); hi=float(sigma.amax())
    orientation=bool((torch.linalg.det(linear)>0).all())
    # For s>0, minimize max |sigma/s - 1| over the observed singular values.
    # Arithmetic midrange is the exact minimax scale. This is a measurement,
    # NOT a suggested normalization or a transformed source payload.
    best=(hi+lo)/2
    relative_error=(hi-lo)/(hi+lo) if best>0 else 1.
    ok=orientation and lo>0 and relative_error<=relative_tolerance
    return dict(schema="BUSTED.FactoryCommonSkinActionScaleDiagnostic.v1",
        authority="NECESSARY_COMMON_SIMILARITY_CONDITION_ONLY",
        frames=int(g.shape[0]),active_joints=int(g.shape[1]),
        inactive_joints=int((~active_joints).sum()),
        singular_min=lo,singular_max=hi,
        singular_ratio=hi/lo if lo>0 else None,
        minimax_common_scale=best,
        minimax_relative_singular_error=relative_error,
        orientation_preserving=orientation,
        common_similarity_compatible=ok,
        relative_tolerance=float(relative_tolerance),
        status=("COMMON_SCALE_CANDIDATE" if ok else "JOINT_DEPENDENT_SCALE_OR_NONRIGID_HOLD"),
        source_modified=False,teacher_admission=False)


@torch.no_grad()
def native_indexed_source_action_replay_v1(vertices, weights, actions, observed, *, max_abs_error):
    """Exact same-address replay with full source weights, no approximated bind.

    This is intentionally usable for nonrigid affine actions as a diagnostic,
    unlike the V8 rigid frame contract. It neither declares them supported
    by the model nor substitutes relative transforms for original source truth.
    """
    from math import isfinite
    if (not all(isinstance(t,torch.Tensor) for t in (vertices,weights,actions,observed))
            or vertices.ndim!=2 or vertices.shape[-1]!=3 or not len(vertices)
            or weights.ndim!=2 or weights.shape[0]!=len(vertices) or not weights.shape[1]
            or actions.ndim!=4 or actions.shape[1:]!=(weights.shape[1],4,4)
            or not len(actions) or observed.shape!=(len(actions),len(vertices),3)
            or type(max_abs_error) not in (float,int) or not isfinite(max_abs_error) or max_abs_error<0
            or any(t.device!=vertices.device or not t.is_floating_point() or not bool(torch.isfinite(t).all())
                   for t in (vertices,weights,actions,observed))
            or not torch.equal(actions[...,3,:],actions.new_tensor([0,0,0,1]).expand_as(actions[...,3,:]))
            or bool((weights<0).any()) or bool(((weights.double().sum(-1)-1).abs()>1e-5).any())):
        raise ValueError("FACTORY_INDEXED_ACTION_REPLAY_DOMAIN")
    # Per-frame, bounded vertices. No P*V*J action bank.
    err=0.
    for m,y in zip(actions.double(),observed.double()):
        for x,w,target in zip(vertices.double().split(2048),weights.double().split(2048),y.split(2048)):
            h=torch.cat((x,torch.ones_like(x[:,:1])),-1)
            blend=torch.einsum("vj,jkl->vkl",w,m[:,:3])
            replay=torch.einsum("vkl,vl->vk",blend,h)
            err=max(err,float((replay-target).abs().max()))
    return dict(schema="BUSTED.FactoryIndexedSourceActionReplay.v1",
        max_abs_error=err,tolerance=float(max_abs_error),numeric_replay_compatible=err<=max_abs_error,
        source_modified=False,teacher_admission=False)


@torch.no_grad()
def native_indexed_csr_source_action_replay_v1(
        vertices, indptr, columns, weights, support, actions, observed, *,
        max_abs_error):
    """Read-only replay of the historical structural source CSR packet.

    Columns index the exact caller-bound palette of actions, not AXIS event
    order unless the caller has independently checked that mapping. Empty
    rows remain unknown: numeric compatibility is only on supported rows.
    No dense V*J allocation, rebind, top-k, renormalization or qualification.
    """
    from math import isfinite
    tensors=(vertices,indptr,columns,weights,support,actions,observed)
    if (not all(isinstance(x,torch.Tensor) for x in tensors)
            or vertices.ndim!=2 or vertices.shape[1]!=3 or not len(vertices)
            or indptr.shape!=(len(vertices)+1,) or columns.ndim!=1
            or weights.shape!=columns.shape or indptr.dtype!=torch.long
            or columns.dtype!=torch.long or support.dtype!=torch.bool
            or support.shape!=(len(vertices),)
            or actions.ndim!=4 or actions.shape[-2:]!=(4,4)
            or not len(actions) or not actions.shape[1]
            or observed.shape!=(len(actions),len(vertices),3)
            or type(max_abs_error) not in (float,int)
            or not isfinite(max_abs_error) or max_abs_error<0
            or any(x.device!=vertices.device for x in tensors)
            or any(not x.is_floating_point() or not bool(torch.isfinite(x).all())
                   for x in (vertices,weights,actions,observed))
            or not torch.equal(actions[...,3,:],
                actions.new_tensor([0,0,0,1]).expand_as(actions[...,3,:]))):
        raise ValueError("FACTORY_INDEXED_CSR_REPLAY_DOMAIN")
    counts=indptr[1:]-indptr[:-1]
    if (int(indptr[0])!=0 or int(indptr[-1])!=len(columns)
            or bool((counts<0).any()) or not torch.equal(support,counts>0)
            or not bool(support.any())
            or bool(((columns<0)|(columns>=actions.shape[1])).any())
            or bool((weights<=0).any())):
        raise ValueError("FACTORY_INDEXED_CSR_ADDRESS_OR_SUPPORT")
    rows=torch.repeat_interleave(torch.arange(len(vertices),device=vertices.device),
                                 counts,output_size=len(columns))
    if bool(((rows[1:]==rows[:-1]) & (columns[1:]<=columns[:-1])).any()):
        raise ValueError("FACTORY_INDEXED_CSR_COLUMN_ORDER")
    mass=torch.zeros(len(vertices),dtype=torch.double,device=vertices.device)
    mass.index_add_(0,rows,weights.double())
    if bool(((mass[support]-1).abs()>1e-5).any()):
        raise ValueError("FACTORY_INDEXED_CSR_SIMPLEX")
    h=torch.cat((vertices.double(),torch.ones_like(vertices[:,:1],dtype=torch.double)),dim=-1)
    error=0.
    # One posed V*3 result at a time; bounded nonzero blocks. Original
    # unsupported rows are never interpreted as zero-position supervision.
    for action,target in zip(actions,observed):
        result=torch.zeros_like(h[:,:3])
        action=action.double()
        for start in range(0,len(columns),65536):
            end=min(start+65536,len(columns))
            r=rows[start:end]
            a=action[columns[start:end],:3,:]
            xyz=torch.bmm(a,h[r,:,None]).squeeze(-1)
            result.index_add_(0,r,xyz*weights[start:end,None].double())
        delta=(result[support]-target[support].double()).abs()
        if not bool(torch.isfinite(delta).all()):
            raise ValueError("FACTORY_INDEXED_CSR_NONFINITE_REPLAY")
        error=max(error,float(delta.max()))
    return dict(schema="BUSTED.FactoryIndexedCSRSourceActionReplay.v1",
        authority="SAME_ADDRESS_NUMERIC_REPLAY_ONLY",
        max_abs_error=error,tolerance=float(max_abs_error),
        numeric_replay_compatible=error<=max_abs_error,
        supported_vertices=int(support.sum()),unknown_vertices=int((~support).sum()),
        full_vertex_support=bool(support.all()),nonzero_weights=len(columns),
        source_modified=False,teacher_admission=False)
