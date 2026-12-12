"""Exact native material-point relation primitive, no contact authority.

The existing rigid canonical solver is not an affine native TRS solver.
This differentiable residual is a bridge for explicitly requested
diagnostic goals. Native bind, skin, topology and graph stay unchanged.
"""
import torch
from torch import Tensor
from .animation_ready_mesh import posed_lbs_from_joint_matrices


def native_material_pair_points_v1(bind_xyz:Tensor,skin:Tensor,worlds:Tensor,
        inverse_bind:Tensor,faces:Tensor,face_pairs:Tensor,barycentric:Tensor,
        output_origin_offset:Tensor):
    """LBS each exact triangle corner BEFORE barycentric interpolation.

    worlds [S,J,4,4], face_pairs [A,2], barycentric [A,2,3].
    Only addressed vertices enter LBS; no nearest-surface remap.
    """
    n=len(bind_xyz);j=skin.shape[-1];s=len(worlds);a=len(face_pairs)
    dtype=bind_xyz.dtype;dev=bind_xyz.device
    numeric=(bind_xyz,skin,worlds,inverse_bind,barycentric,output_origin_offset)
    if (dtype not in (torch.float32,torch.float64) or bind_xyz.shape!=(n,3)
            or skin.shape!=(n,j) or not 1<=j<=4096
            or worlds.shape!=(s,j,4,4) or not 1<=s<=4096
            or inverse_bind.shape!=(j,4,4) or output_origin_offset.shape!=(3,)
            or faces.ndim!=2 or faces.shape[-1]!=3 or faces.dtype!=torch.long
            or face_pairs.shape!=(a,2) or face_pairs.dtype!=torch.long
            or not 1<=a<=4096 or barycentric.shape!=(a,2,3)
            or any(t.device!=dev for t in (*numeric,faces,face_pairs))
            or any(t.dtype!=dtype or not bool(torch.isfinite(t).all()) for t in numeric)
            or bool((face_pairs[:,0]==face_pairs[:,1]).any())
            or bool(((faces<0)|(faces>=n)).any())
            or bool(((face_pairs<0)|(face_pairs>=len(faces))).any())
            or bool((barycentric<0).any())
            or bool(((barycentric.sum(-1)-1).abs()>1e-6).any())):
        raise ValueError("NATIVE_MATERIAL_PAIR_DOMAIN")
    bottom=worlds.new_tensor([0,0,0,1])
    if (not torch.equal(worlds[...,3,:],bottom.expand_as(worlds[...,3,:]))
            or not torch.equal(inverse_bind[:,3,:],bottom.expand_as(inverse_bind[:,3,:]))
            or bool((torch.linalg.det(inverse_bind[:,:3,:3].double())<=0).any())):
        raise ValueError("NATIVE_MATERIAL_PAIR_AFFINE_DOMAIN")
    tri=faces[face_pairs]
    ids,ix=torch.unique(tri.flatten(),sorted=True,return_inverse=True)
    if s*len(ids)>2_000_000 or len(ids)*j>8_000_000:
        raise ValueError("NATIVE_MATERIAL_PAIR_BUDGET_HOLD")
    with torch.autocast(device_type=dev.type,enabled=False):
        matrices=worlds@inverse_bind
        posed=posed_lbs_from_joint_matrices(bind_xyz[None,ids],skin[None,ids],matrices[None])[0]
        points=(posed[:,ix.reshape(a,2,3)]*barycentric[None,...,None]).sum(-2)+output_origin_offset
    if not bool(torch.isfinite(points).all()):
        raise ValueError("NATIVE_MATERIAL_PAIR_NUMERIC_HOLD")
    return points


def native_material_pair_gap_v1(points:Tensor,worlds:Tensor,anchor_actions:Tensor):
    """Directed held-minus-holder gap, expressed in an EXPLICIT action chart.

    This is not a contact test, source socket or discovered constraint.
    A general positive affine parent is retained, not projected to SO(3).
    """
    s=len(points);a=points.shape[1] if points.ndim==4 else 0
    if (points.shape!=(s,a,2,3) or not s or not a
            or worlds.ndim!=4 or worlds.shape[0]!=s or worlds.shape[-2:]!=(4,4)
            or anchor_actions.shape!=(a,) or anchor_actions.dtype!=torch.long
            or anchor_actions.device!=worlds.device or points.device!=worlds.device
            or points.dtype!=worlds.dtype or points.dtype not in (torch.float32,torch.float64)
            or bool(((anchor_actions<0)|(anchor_actions>=worlds.shape[1])).any())
            or not bool(torch.isfinite(points).all() and torch.isfinite(worlds).all())):
        raise ValueError("NATIVE_MATERIAL_PAIR_GAP_DOMAIN")
    A=worlds[:,anchor_actions,:3,:3]
    if (bool((torch.linalg.det(A.double())<=0).any())
            or bool((torch.linalg.cond(A.double())>1e8).any())):
        raise ValueError("NATIVE_MATERIAL_PAIR_GAP_AFFINE_HOLD")
    with torch.autocast(device_type=points.device.type,enabled=False):
        g=points[:,:,0]-points[:,:,1]
        local=torch.linalg.solve(A,g[...,None]).squeeze(-1)
    return dict(chart_gap=g,anchor_local_gap=local,anchor_linear=A)


def native_material_pair_goal_residual_v1(points:Tensor,worlds:Tensor,anchor_actions:Tensor,
        *,target_local_gap:Tensor,reviewed_goal_mask:Tensor):
    """Evaluate only explicitly selected goals; no generated permissions.

    Target gap is caller-specified and may be nonzero. Use chart-unit
    residual g-A*g_target, not an arbitrary scale-dependent local norm.
    No solver or global feasibility claim is issued by this function.
    """
    r=native_material_pair_gap_v1(points,worlds,anchor_actions)
    a=points.shape[1]
    if (target_local_gap.shape!=(a,3) or target_local_gap.dtype!=points.dtype
            or target_local_gap.device!=points.device or not bool(torch.isfinite(target_local_gap).all())
            or reviewed_goal_mask.shape!=(a,) or reviewed_goal_mask.dtype!=torch.bool
            or reviewed_goal_mask.device!=points.device or not bool(reviewed_goal_mask.any())):
        raise ValueError("NATIVE_MATERIAL_PAIR_GOAL_REVIEW_HOLD")
    with torch.autocast(device_type=points.device.type,enabled=False):
        residual=r["chart_gap"][:,reviewed_goal_mask]-(r["anchor_linear"][:,reviewed_goal_mask]@
            target_local_gap[reviewed_goal_mask][None,...,None]).squeeze(-1)
    if not bool(torch.isfinite(residual).all()):
        raise ValueError("NATIVE_MATERIAL_PAIR_GOAL_NUMERIC_HOLD")
    return dict(residual=residual,goal_indices=torch.where(reviewed_goal_mask)[0],
        authority="EXPLICIT_NATIVE_MATERIAL_GOAL_DIAGNOSTIC_ONLY",
        contact_qualified=False,physical_constraint_qualified=False,teacher_admission=False)
