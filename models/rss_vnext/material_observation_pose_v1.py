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
    return _indexed_observation_pose_v1(model.tessa.material_domain.record_pose_bridge,
        b,m["emitted_articulation"],condition_memory,tuple(m["parents"]),
        m["hard"][0],faces,m["seq"])


def _indexed_observation_pose_v1(bridge,bind,articulation,memory,parents,skin,faces,sequence):
    """Same matrix and LBS operator in native warmup and generated prediction."""
    matrices=bridge.matrices(articulation,memory,bind.joint_xyz,parents)
    xyz=bind_to_canonical_v1(bind.xyz,skin,matrices)
    return MaterialObservationPoseV1(matrices,xyz,tensor_sha256_v1(faces),
        tensor_sha256_v1(bind.xyz),tensor_sha256_v1(bind.joint_xyz),
        axis_sequence_digest_v1(sequence),tensor_sha256_v1(memory))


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


@dataclass(frozen=True)
class NativeObservationPoseTargetsV1:
    """Measured source pose of the SINGLE original rendered observation.

    All indices refer to the independently admitted native actor. Masks are
    reviewed evidence, not model visibility or unlabelled negative targets.
    Source matrices are world-space skin actions, not local TRS.
    """
    source_skin_matrices: Tensor       # [J,4,4], original source units
    source_posed_xyz: Tensor           # [V,3], independent source evaluation
    vertex_mask: Tensor                # [V], comparable posed rows
    joint_rotation_mask: Tensor        # [J], independently observable/qualified local rotations
    root_translation_mask: Tensor      # [J], only independently qualified roots

    def binding_fields(self):
        return {name+"_sha256":tensor_sha256_v1(getattr(self,name)) for name in (
            "source_skin_matrices","source_posed_xyz","vertex_mask",
            "joint_rotation_mask","root_translation_mask")}


def _local_rotations(r,parents):
    return torch.stack([r[i] if p<0 else r[p].transpose(-1,-2)@r[i]
                        for i,p in enumerate(parents)])


def _require_rigid_pose(m,pivots,parents,*,tolerance=2e-5):
    from .material_record_pose_v1 import _parents
    _parents(parents,len(pivots))
    if (m.shape!=(len(pivots),4,4) or pivots.shape!=(len(pivots),3)
            or m.device!=pivots.device or not m.is_floating_point()
            or not bool(torch.isfinite(m).all() and torch.isfinite(pivots).all())
            or not torch.equal(m[:,3],m.new_tensor([0,0,0,1]).expand(len(m),4))):
        raise ValueError("MATERIAL_OBSERVATION_SOURCE_MATRIX_DOMAIN")
    r=m[:,:3,:3].double()
    if (not torch.allclose(r.transpose(-1,-2)@r,
            torch.eye(3,device=r.device,dtype=r.dtype).expand_as(r),atol=1e-5,rtol=0)
            or bool((torch.linalg.det(r)<=0).any())):
        raise ValueError("MATERIAL_OBSERVATION_SOURCE_NONRIGID_HOLD")
    x=pivots.double()
    posed=(r@x[...,None]).squeeze(-1)+m[:,:3,3].double()
    children=[i for i,p in enumerate(parents) if p>=0]
    if children:
        par=[parents[i] for i in children]
        expected=(r[par]@x[children,:,None]).squeeze(-1)+m[par,:3,3].double()
        if not bool(((posed[children]-expected).norm(dim=-1)<=tolerance).all()):
            raise ValueError("MATERIAL_OBSERVATION_SOURCE_FK_HOLD")
    return r,posed-x


def native_observation_pose_terms_v1(*,prediction,student_bind,targets,witness,
        native_skin,canonical,native_bind_joints,parents):
    """Source-qualified caller only. Compare same native addresses, never M*.

    The pose head sees no source observation matrices, target mask or posed
    vertex data. Source FK and independent LBS replay must agree BEFORE loss.
    Translation and rotation use distinct reviewed masks; unknown stays absent.
    """
    from .skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
    if type(targets) is not NativeObservationPoseTargetsV1 or type(prediction) is not MaterialObservationPoseV1:
        raise ValueError("MATERIAL_OBSERVATION_TARGET_TYPE")
    n,j=len(witness.vertices),native_skin.shape[-1]
    t=targets
    for x,shape in ((t.source_skin_matrices,(j,4,4)),(t.source_posed_xyz,(n,3))):
        if (x.shape!=shape or x.device!=native_skin.device or not x.is_floating_point()
                or x.requires_grad or not bool(torch.isfinite(x).all())):
            raise ValueError("MATERIAL_OBSERVATION_SOURCE_TARGET_DOMAIN")
    for x,shape in ((t.vertex_mask,(n,)),(t.joint_rotation_mask,(j,)),(t.root_translation_mask,(j,))):
        if x.shape!=shape or x.device!=native_skin.device or x.dtype!=torch.bool:
            raise ValueError("MATERIAL_OBSERVATION_SOURCE_MASK_DOMAIN")
    roots=torch.tensor([p<0 for p in parents],device=native_skin.device,dtype=torch.bool)
    if (not bool(t.vertex_mask.any() and t.joint_rotation_mask.any())
            or bool((t.root_translation_mask&~roots).any())):
        raise ValueError("MATERIAL_OBSERVATION_SOURCE_SUPPORT_HOLD")
    with torch.no_grad():
        frame=canonical.frame
        source_m=frame.source_skin_to_anatomical(t.source_skin_matrices)
        source_bind=frame.to_anatomical(witness.vertices)
        source_y=frame.to_anatomical(t.source_posed_xyz)
        source_r,source_delta=_require_rigid_pose(source_m,native_bind_joints,parents)
        replay=bind_to_canonical_v1(source_bind,native_skin.double(),source_m)
        if not bool(((replay-source_y).norm(dim=-1)[t.vertex_mask]<=2e-5).all()):
            raise ValueError("MATERIAL_OBSERVATION_SOURCE_INDEPENDENT_REPLAY_HOLD")
        mass=tessa_vertex_surface_mass_v1(source_bind[None],witness.faces)[0].double()
        mass=mass*t.vertex_mask
        if not bool(mass.sum()>0):
            raise ValueError("MATERIAL_OBSERVATION_SOURCE_AREA_HOLD")
        mass=mass/mass.sum()
        local_target=_local_rotations(source_r,parents)
    if prediction.xyz.shape!=(n,3) or student_bind.joint_xyz.shape!=(j,3):
        raise ValueError("MATERIAL_OBSERVATION_STUDENT_ADDRESS_DRIFT")
    pred_r,pred_delta=_require_rigid_pose(prediction.matrices,student_bind.joint_xyz,parents)
    # P1 vertex-lumped native surface measure, anatomical length units.
    terms=dict(observation_position=(mass*(prediction.xyz.double()-source_y).square().sum(-1)).sum(),
        observation_local_rotation=(_local_rotations(pred_r,parents)[t.joint_rotation_mask]
                                    -local_target[t.joint_rotation_mask]).square().mean())
    if bool(t.root_translation_mask.any()):
        terms["observation_root_translation"]=(pred_delta[t.root_translation_mask]-
            source_delta[t.root_translation_mask]).square().mean()
    if any(not bool(torch.isfinite(v)) for v in terms.values()):
        raise ValueError("MATERIAL_OBSERVATION_POSE_LOSS_NONFINITE")
    return terms


def frozen_observation_pose_parent_sha256_v1(model):
    """Full frozen graph INCLUDING flow, excluding only read/pose parameters."""
    from .native_material_training_v1 import OBSERVATION_POSE_OWNERS
    from .training_engine import content_fields_sha256,source_surface_tensor_sha256
    return content_fields_sha256({n:source_surface_tensor_sha256(t)
        for n,t in model.state_dict().items() if not n.startswith(OBSERVATION_POSE_OWNERS)})


def material_observation_pose_fields_v1(model,teacher,state,manifest,*,sequence,canonical,
        canonical_axis,observation_grid_target,proposal,targets,registry):
    from .native_material_training_v1 import material_flow_fields_v1,record_proposal_binding_fields_v1
    from .contracts import RSSvNextSceneState
    from .training_engine import content_fields_sha256
    from collections.abc import Mapping
    if (model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or not isinstance(state,RSSvNextSceneState) or state.observed_rgba.ndim!=5
            or state.observed_rgba.shape[:3]!=(1,1,4) or state.camera_features is not None
            or type(targets) is not NativeObservationPoseTargetsV1):
        raise ValueError("MATERIAL_OBSERVATION_SINGLE_SOURCE_REQUIRED")
    fields=material_flow_fields_v1(model,teacher,state,manifest,proposal=proposal,
        sequence=sequence,canonical=canonical,canonical_axis=canonical_axis,
        observation_grid_target=observation_grid_target,registry=registry)
    key=teacher.source_qualification_key
    row=registry.get(key+":material_flow")
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in fields.items()):
        raise ValueError("MATERIAL_OBSERVATION_FLOW_PARENT_HOLD")
    pf=record_proposal_binding_fields_v1(state,proposal)
    upstream=registry.get(key+":record_proposal")
    if (not isinstance(upstream,Mapping) or upstream.get("upstream_execution_qualified") is not True
            or upstream.get("dataset_manifest_sha256")!=manifest
            or upstream.get("source_qualification_key")!=key
            or any(upstream.get(k)!=v for k,v in pf.items())):
        raise ValueError("MATERIAL_OBSERVATION_PROPOSAL_PARENT_HOLD")
    return dict(schema="RSSvNext.NativeObservationPoseTeacher.v1",
        dataset_manifest_sha256=manifest,source_qualification_key=key,
        source_asset_sha256=teacher.source_face_witness.source_asset_sha256,
        source_face_witness_sha256=teacher.source_face_witness.receipt_sha256(),
        native_joint_order_sha256=teacher.native_skin_joint_order_sha256,
        material_flow_receipt_sha256=content_fields_sha256(fields),
        frozen_observation_pose_parent_sha256=frozen_observation_pose_parent_sha256_v1(model),
        original_observed_rgba_sha256=fields["observed_rgba_sha256"],
        anatomical_frame_sha256=canonical.frame.sha256(),**targets.binding_fields(),
        original_render_pose_same_actor_independently_qualified=True,
        source_rigid_fk_and_independent_indexed_pose_qualified=True,
        rotation_and_translation_masks_independently_qualified=True,
        native_pose_target_loss_only=True,
        frozen_native_codec_stationary_fsq_and_flow_qualified=True,
        rights_source_qualified=True)


def material_observation_pose_objective_v1(model,*,teacher,state,sequence,manifest,registry,
        canonical,canonical_axis,observation_grid_target,proposal,targets,weights=None):
    """Native-address pose warmup after stationary codec and flow training.

    Does NOT establish free-generated pose quality. The exact same pose bridge
    is used in inference, with its emitted articulation instead of native rows.
    No optimizer is touched here; NativeMaterialTrainer owns the stage step.
    """
    from collections.abc import Mapping
    from math import isfinite
    from .native_material_training_v1 import OBSERVATION_POSE_OWNERS,_stationary_material_replay_v1
    if (model.training or model.tessa.material_domain.training
            or model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or any(p.requires_grad!=n.startswith(OBSERVATION_POSE_OWNERS)
                   for n,p in model.named_parameters())):
        raise ValueError("MATERIAL_OBSERVATION_POSE_STAGE_NOT_CONFIGURED")
    expected=material_observation_pose_fields_v1(model,teacher,state,manifest,
        sequence=sequence,canonical=canonical,canonical_axis=canonical_axis,
        observation_grid_target=observation_grid_target,proposal=proposal,targets=targets,
        registry=registry)
    row=registry.get(teacher.source_qualification_key+":native_observation_pose")
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("MATERIAL_OBSERVATION_POSE_RECEIPT_HOLD")
    with torch.no_grad():
        replay=_stationary_material_replay_v1(model,teacher=teacher,sequence=sequence,
            manifest=manifest,registry=registry,canonical=canonical,canonical_axis=canonical_axis)
        memory=model.tessa.material_domain.record_flow_memory_v1(state,proposal)
        _,native_joints,_=canonical.bind_evaluation(teacher.source_face_witness,teacher.native_skin,
            manifest=manifest,source_key=teacher.source_qualification_key,registry=registry)
    w=teacher.source_face_witness
    pred=_indexed_observation_pose_v1(model.tessa.material_domain.record_pose_bridge,
        replay["bind"],replay["out"].articulation_h,memory,replay["parents"],
        replay["hard"][0],w.faces,replay["sequence"])
    terms=native_observation_pose_terms_v1(prediction=pred,student_bind=replay["bind"],
        targets=targets,witness=w,native_skin=teacher.native_skin,canonical=canonical,
        native_bind_joints=native_joints,parents=replay["parents"])
    if weights is None:
        weights={k:1. for k in terms}  # diagnostic baseline, not tuned
    if (not isinstance(weights,Mapping) or set(weights)!=set(terms)
            or any(type(v) not in (int,float) or not isfinite(v) or v<=0 for v in weights.values())):
        raise ValueError("MATERIAL_OBSERVATION_POSE_WEIGHTS")
    weighted={k:(v,float(weights[k])) for k,v in terms.items()}
    return dict(loss=sum(v*w for v,w in weighted.values()),terms=terms,weighted_terms=weighted,
        observation_pose=pred,native_free_record_topology_verified=True,
        authority="NATIVE_ADDRESSED_OBSERVATION_POSE_WARMUP_NOT_FREE_GENERATED_POSE",
        source_fsq_payload_teacher_forced=True,training_admission=False)
