from __future__ import annotations

"""Reuse the existing pose bridge on original-image conditioned actor rows.

A generated source-pose hypothesis is distinct from canonical A-pose.
This readout is not a calibrated camera, independent source truth, or
executed control program. Training/qualification of this path is separate.
"""
from dataclasses import dataclass
import torch
from torch import Tensor
from .native_face_layer_truth_v1 import tensor_sha256_v1
from .attachment_face_correspondence_v1 import axis_sequence_digest_v1
from .material_record_pose_v1 import bind_to_canonical_v1


@dataclass(frozen=True)
class MaterialObservationPoseV1:
    matrices: Tensor
    xyz: Tensor
    face_sha256: str
    bind_xyz_sha256: str
    bind_joint_sha256: str
    axis_sequence_sha256: str
    conditioning_sha256: str
    authority: str="PREDICTED_OBSERVATION_POSE_HYPOTHESIS"


def predict_v8_observation_pose_v1(model,outcome,*,condition_memory):
    """Explicit opt-in, same pose bridge, current emitted articulation order.

    condition_memory must come from the same observation flow, not a native
    rig or target pose. Retains gradients for future observation objectives.
    """
    if (model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or outcome.get("authority") not in (
                "UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP",
                "UNQUALIFIED_CANONICAL_RECORD_EDIT_MECHANICAL_REEVALUATION")):
        raise ValueError("MATERIAL_OBSERVATION_POSE_DOMAIN")
    memory=outcome.get("condition_memory")
    if memory is None or not torch.equal(memory,condition_memory):
        raise ValueError("MATERIAL_OBSERVATION_POSE_CONDITION_PARENT_DRIFT")
    b=outcome["bind_relation"]; m=outcome["mechanics"]
    faces=outcome.get("faces",outcome.get("bind_faces"))
    bridge=model.tessa.material_domain.record_pose_bridge
    matrices=bridge.matrices(m["emitted_articulation"],condition_memory,b.joint_xyz,tuple(m["parents"]))
    xyz=bind_to_canonical_v1(b.xyz,m["hard"][0],matrices)
    return MaterialObservationPoseV1(matrices,xyz,tensor_sha256_v1(faces),
        tensor_sha256_v1(b.xyz),tensor_sha256_v1(b.joint_xyz),
        axis_sequence_digest_v1(m["seq"]),tensor_sha256_v1(condition_memory))


def replay_v8_observation_pose_v1(outcome,pose,skin):
    if type(pose) is not MaterialObservationPoseV1 or pose.authority!="PREDICTED_OBSERVATION_POSE_HYPOTHESIS":
        raise ValueError("MATERIAL_OBSERVATION_POSE_REQUIRED")
    b=outcome["bind_relation"]; m=outcome["mechanics"]
    f=outcome.get("faces",outcome.get("bind_faces"))
    if (pose.face_sha256!=tensor_sha256_v1(f)
            or pose.bind_xyz_sha256!=tensor_sha256_v1(b.xyz)
            or pose.bind_joint_sha256!=tensor_sha256_v1(b.joint_xyz)
            or pose.axis_sequence_sha256!=axis_sequence_digest_v1(m["seq"])
            or pose.conditioning_sha256!=tensor_sha256_v1(outcome["condition_memory"])):
        raise ValueError("MATERIAL_OBSERVATION_POSE_PARENT_DRIFT")
    if (pose.matrices.shape!=(len(b.joint_xyz),4,4)
            or pose.matrices.device!=b.xyz.device or not pose.matrices.is_floating_point()
            or not bool(torch.isfinite(pose.matrices).all())):
        raise ValueError("MATERIAL_OBSERVATION_POSE_MATRIX_DOMAIN")
    r=pose.matrices[:,:3,:3].double()
    eye=torch.eye(3,device=r.device,dtype=r.dtype).expand_as(r)
    if (not torch.allclose(r.transpose(-1,-2)@r,eye,atol=1e-5,rtol=0)
            or bool((torch.linalg.det(r)<=0).any())):
        raise ValueError("MATERIAL_OBSERVATION_POSE_RIGID_HOLD")
    # The same rigid joint forest must preserve every nonroot pivot offset.
    p=b.joint_xyz.double()
    actual=(r@p[...,None]).squeeze(-1)+pose.matrices[:,:3,3].double()
    for i,parent in enumerate(m["parents"]):
        if parent>=0 and not torch.allclose(actual[i],
                r[parent]@p[i]+pose.matrices[parent,:3,3].double(),atol=1e-5,rtol=1e-6):
            raise ValueError("MATERIAL_OBSERVATION_POSE_FK_HOLD")
    claimed=bind_to_canonical_v1(b.xyz,m["hard"][0],pose.matrices)
    if not torch.equal(claimed,pose.xyz):
        raise ValueError("MATERIAL_OBSERVATION_POSE_REPLAY_DRIFT")
    return bind_to_canonical_v1(b.xyz,skin.to(b.xyz),pose.matrices)
