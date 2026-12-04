from __future__ import annotations

"""Canonical mechanical socket pose consumer shared by proof and Studio.

AXIS already chose each anchor's parent and local transform. The Compiler
MUST NOT infer a sword/hand relation, synthesize sockets, or repair parents.
This operator transports only explicitly decoded canonical anchors with the
EXACT same world joint/control transforms used for skinned geometry.
"""

from typing import Sequence

import numpy as np

from .canonical_rig_ir_v2 import CanonicalRigIRV2
from .mechanics_control_solver_v1 import (
    ControlTransformIRV1, MechanicsPoseIRV1, control_world_transforms_v1,
)
from .types import QualificationError


def resolve_attachment_socket_parent_transforms_v1(
    rig: CanonicalRigIRV2,
    pose: MechanicsPoseIRV1,
    state: Sequence[ControlTransformIRV1] | None = None,
) -> dict[str, tuple[np.ndarray,np.ndarray,np.ndarray]]:
    """World parent position, proper rotation and scale, in solver convention.

    Control-parent evaluation requires the explicitly supplied control state.
    An omitted state must never masquerade as a measured posed control.
    """
    if (
        type(rig) is not CanonicalRigIRV2
        or type(pose) is not MechanicsPoseIRV1
        or pose.rig_lineage_hash != rig.rig_lineage_hash
        or pose.control_program_hash != rig.control_program_hash
    ):
        raise QualificationError("MECHANICS_SOCKET_POSE_PARENT_DRIFT")
    joint_pose = {row.canonical_joint_id: row for row in pose.joints}
    expected_joint_ids = {joint.canonical_joint_id for joint in rig.joints}
    if len(joint_pose) != len(pose.joints) or set(joint_pose) != expected_joint_ids:
        raise QualificationError("MECHANICS_SOCKET_JOINT_COVERAGE_DRIFT")
    control_poses = (control_world_transforms_v1(rig, tuple(state))
                     if state is not None else {})
    out: dict[str, tuple[np.ndarray,np.ndarray,np.ndarray]] = {}
    for anchor in rig.attachment_anchors:
        if anchor.canonical_anchor_id in out:
            raise QualificationError("MECHANICS_SOCKET_ID_DUPLICATE")
        local = np.asarray(anchor.local_P, dtype=np.float64)
        if local.shape != (3,) or not np.isfinite(local).all():
            raise QualificationError("MECHANICS_SOCKET_LOCAL_INVALID")
        joint_parent = anchor.parent_canonical_joint_id
        control_parent = anchor.parent_canonical_control_id
        if (joint_parent is None) == (control_parent is None):
            raise QualificationError("MECHANICS_SOCKET_PARENT_AMBIGUOUS")
        if joint_parent is not None:
            joint = joint_pose.get(joint_parent)
            if joint is None:
                raise QualificationError("MECHANICS_SOCKET_JOINT_PARENT_UNKNOWN")
            position = np.asarray(joint.solved_P, dtype=np.float64)
            rotation = np.asarray(joint.rotation_basis, dtype=np.float64)
            scale = np.asarray(joint.scale, dtype=np.float64)
        else:
            if state is None:
                raise QualificationError("ATTACHMENT_CONTROL_PARENT_NOT_EXECUTABLE_V1:CONTROL_STATE_REQUIRED")
            row = control_poses.get(control_parent)
            if row is None:
                raise QualificationError("MECHANICS_SOCKET_CONTROL_PARENT_UNKNOWN")
            position, rotation, scale = row
        if (
            position.shape != (3,) or rotation.shape != (3, 3)
            or scale.shape != (3,) or not np.isfinite(position).all()
            or not np.isfinite(rotation).all() or not np.isfinite(scale).all()
            or np.any(scale <= 0)
            or not np.allclose(rotation.T@rotation,np.eye(3),atol=1.e-6,rtol=0)
            or abs(float(np.linalg.det(rotation))-1.)>1.e-6
        ):
            raise QualificationError("MECHANICS_SOCKET_PARENT_TRANSFORM_INVALID")
        out[anchor.canonical_anchor_id]=(position,rotation,scale)
    return out


def solve_attachment_socket_world_v1(
    rig: CanonicalRigIRV2,
    pose: MechanicsPoseIRV1,
    state: Sequence[ControlTransformIRV1] = (),
) -> dict[str, tuple[float, float, float]]:
    parents=resolve_attachment_socket_parent_transforms_v1(rig,pose,state)
    out={}
    for anchor in rig.attachment_anchors:
        position,rotation,scale=parents[anchor.canonical_anchor_id]
        local=np.asarray(anchor.local_P,dtype=np.float64)
        world=position+rotation@(scale*local)
        if not np.isfinite(world).all():
            raise QualificationError("MECHANICS_SOCKET_WORLD_NONFINITE")
        out[anchor.canonical_anchor_id]=tuple(float(x) for x in world)
    return out



def verify_attachment_host_transport_v1(
    rig: CanonicalRigIRV2, pose: MechanicsPoseIRV1, *, anchor_id: str,
    host_joint_id: str, control_state: Sequence[ControlTransformIRV1] | None,
    length_tolerance: float,
) -> np.ndarray:
    """Return the bind-world socket point after verifying common SE(3).

    The two parent origins may differ. Compare complete bind-to-pose
    transforms, not world origins or just one point. This is a frame-local
    consequence, NOT a proof that a control always follows a joint.
    No anchor is reparented; constraints may cause later frames to fail.
    """
    if (pose.rig_lineage_hash!=rig.rig_lineage_hash
        or pose.control_program_hash!=rig.control_program_hash
        or not np.isfinite(length_tolerance) or length_tolerance<=0):
        raise QualificationError("ATTACHMENT_HOST_TRANSPORT_DOMAIN")
    anchors=[a for a in rig.attachment_anchors if a.canonical_anchor_id==anchor_id]
    hosts=[j for j in rig.joints if j.canonical_joint_id==host_joint_id]
    posed=[j for j in pose.joints if j.canonical_joint_id==host_joint_id]
    if len(anchors)!=1 or len(hosts)!=1 or len(posed)!=1:
        raise QualificationError("ATTACHMENT_HOST_TRANSPORT_ADDRESS")
    a,j,q=anchors[0],hosts[0],posed[0]
    jp=np.asarray(j.P,dtype=np.float64)
    qp=np.asarray(q.solved_P,dtype=np.float64)
    qr=np.asarray(q.rotation_basis,dtype=np.float64)
    qs=np.asarray(q.scale,dtype=np.float64)
    local=np.asarray(a.local_P,dtype=np.float64)
    if (any(x.shape!=(3,) or not np.isfinite(x).all() for x in (jp,qp,qs,local))
        or qr.shape!=(3,3) or not np.isfinite(qr).all()
        or not np.allclose(qr.T@qr,np.eye(3),atol=1.e-6,rtol=0)
        or abs(np.linalg.det(qr)-1.)>1.e-6
        or not np.allclose(qs,1.,atol=1.e-8,rtol=0)):
        raise QualificationError("ATTACHMENT_HOST_TRANSPORT_NONRIGID")
    if a.parent_canonical_joint_id==host_joint_id and a.parent_canonical_control_id is None:
        return jp+local
    if a.parent_canonical_joint_id is not None or a.parent_canonical_control_id is None:
        raise QualificationError("ATTACHMENT_HOST_TRANSPORT_PARENT")
    if control_state is None:
        raise QualificationError("ATTACHMENT_HOST_TRANSPORT_CONTROL_STATE_REQUIRED")
    controls=[c for c in rig.controls if c.canonical_control_id==a.parent_canonical_control_id]
    if len(controls)!=1:
        raise QualificationError("ATTACHMENT_HOST_TRANSPORT_CONTROL_ADDRESS")
    c=controls[0]
    cp=np.asarray(c.rest_P,dtype=np.float64)
    wp,wr,ws=control_world_transforms_v1(rig,tuple(control_state))[c.canonical_control_id]
    # Compare affine translation at the *host rest pivot* rather than
    # subtracting two world-origin translations far from the character.
    if (cp.shape!=(3,) or not np.isfinite(cp).all()
        or not np.allclose(ws,1.,atol=1.e-8,rtol=0)
        or not np.allclose(wr,qr,atol=1.e-6,rtol=0)
        or np.linalg.norm(wp+wr@(jp-cp)-qp)>length_tolerance):
        raise QualificationError("ATTACHMENT_HOST_TRANSPORT_CONTROL_JOINT_DRIFT")
    return cp+local



def transport_reference_host_local_anchor_v1(*, bind_origin, bind_basis,
        reference_origin, reference_basis, host_local_P, host_local_basis=None):
    """Convert physical host coordinates to existing Compiler rest-world ABI.

    The model bases have physical axes in COLUMNS. Mechanics LBS consumes
    rest-world offsets and the relative rotation R_ref @ R_bind.T, not an
    absolute joint frame. Local orientation is optional, never invented.
    Returns a numerical consequence, not a qualified contact or host.
    """
    def vector(value):
        a=np.asarray(value,dtype=np.float64)
        if a.shape!=(3,) or not np.isfinite(a).all():
            raise QualificationError("REFERENCE_HOST_VECTOR_DOMAIN")
        return a
    def rotation(value):
        a=np.asarray(value,dtype=np.float64)
        if (a.shape!=(3,3) or not np.isfinite(a).all()
                or not np.allclose(a.T@a,np.eye(3),atol=1e-6,rtol=0)
                or abs(np.linalg.det(a)-1.)>1e-6):
            raise QualificationError("REFERENCE_HOST_BASIS_DOMAIN")
        return a
    b,a,l=map(vector,(bind_origin,reference_origin,host_local_P))
    B,A=map(rotation,(bind_basis,reference_basis))
    R=A@B.T
    rest_offset=B@l
    rest_point=b+rest_offset
    reference_point=a+A@l
    replay=a+R@rest_offset
    result=dict(bind_rest_world_offset=rest_offset,bind_world_point=rest_point,
        reference_world_point=reference_point,relative_rotation=R,
        position_replay_residual=float(np.linalg.norm(replay-reference_point)),
        bind_rest_world_basis=None,reference_world_basis=None,orientation_replay_residual=None,
        authority="HOST_FRAME_COORDINATE_REPLAY_NOT_ATTACHMENT_AUTHORITY")
    if host_local_basis is not None:
        L=rotation(host_local_basis)
        result.update(bind_rest_world_basis=B@L,reference_world_basis=A@L,
            orientation_replay_residual=float(np.linalg.norm(R@(B@L)-A@L)))
    return result


__all__ = ["solve_attachment_socket_world_v1","resolve_attachment_socket_parent_transforms_v1",
           "verify_attachment_host_transport_v1","transport_reference_host_local_anchor_v1"]
