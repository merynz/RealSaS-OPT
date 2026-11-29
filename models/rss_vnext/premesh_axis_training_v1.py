"""AXIS skeleton/program supervision before M0/M*, using the existing decoder.

Only independently reviewed source rig/program targets are accepted. Teacher
sequence is used solely in the existing causal grammar loss. Geometry context
is computed before the loss, from predicted scene/role tokens, never from the
teacher sequence. No attachment-to-mesh authority is granted here.
"""
from dataclasses import dataclass
from collections.abc import Mapping
import torch
from torch import Tensor
from models.axis.rig_program_model_v6 import (
    AXISSequenceV6, AXIS_V6_PRODUCT_ARCHITECTURE_ID,
    RigTokenKindV6, qualified_axis_rig_skin_sequence_loss_v6,
)
from compiler.realsas_compiler_core.rig_constraint_schema_v1 import RIG_CONSTRAINT_OPERATOR_IDS_V1
from .humanoid_body_template_alignment_v1 import qualified_body_alignment_losses_v1
from .native_source_skin_field_v1 import SourceNativeR3SkinFieldTeacherV1,native_r3_mira_skin_loss_v1

SCHEMA="RealSaS.RSSvNext.PreMeshAxisTeacher.v1"


@dataclass(frozen=True)
class PreMeshAxisTeacherV1:
    sequence: AXISSequenceV6
    admission_key: str
    body_xyz: Tensor | None=None
    body_mask: Tensor | None=None


def premesh_axis_objective_v1(*,model,state,memory,alignment,teacher,registry,
        manifest_sha256,source_asset_sha256,source_qualification_key,
        source_binding_sha256,generation_checkpoint_sha256,tensor_digest):
    from .training_engine import axis_teacher_sequence_sha256_v6,frozen_mira_codec_state_sha256_v6
    if (not isinstance(teacher,PreMeshAxisTeacherV1)
        or not isinstance(teacher.sequence,AXISSequenceV6)
        or not teacher.admission_key or not model.cfg.hybrid_scoped_fields_v3
        or not model.training or not torch.is_grad_enabled()
        or state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
        or state.generating_checkpoint_sha256!=generation_checkpoint_sha256
        or any(p.requires_grad for p in model.mira.codec.parameters())):
        raise ValueError("PREMESH_AXIS_STATE_OR_CODEC")
    seq=teacher.sequence
    if (seq.kind_ids.ndim!=2 or seq.kind_ids.shape[0]!=1
        or seq.kind_ids.device!=memory.device
        or bool((seq.kind_ids==int(RigTokenKindV6.ANCHOR)).any())):
        raise ValueError("PREMESH_AXIS_PROGRAM_REQUIRES_MESH_OR_INVALID")
    expected=dict(schema=SCHEMA,
        admission_status="QUALIFIED_NATIVE_PREMESH_RIG_PROGRAM",
        dataset_manifest_sha256=manifest_sha256,source_asset_sha256=source_asset_sha256,
        source_qualification_key=source_qualification_key,
        source_binding_sha256=source_binding_sha256,
        generation_checkpoint_sha256=generation_checkpoint_sha256,
        observed_rgba_sha256=tensor_digest(state.observed_rgba),
        architecture_id=AXIS_V6_PRODUCT_ARCHITECTURE_ID,
        teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(seq),
        mira_codec_state_sha256=frozen_mira_codec_state_sha256_v6(model),
        coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",
        source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,
        native_rig_program_independently_verified=True,
        source_teacher_is_loss_only=True,
        student_mesh_required=False)
    row=registry.get(teacher.admission_key)
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("PREMESH_AXIS_RECEIPT_DRIFT")
    body_requested=teacher.body_xyz is not None or teacher.body_mask is not None
    dynamic=model.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
    if model.cfg.axis_body_role_policy=="LOCKED_PREFIX_V1" and alignment is not None:
        raise ValueError("PREMESH_AXIS_LOCKED_BODY_NOT_SUPPORTED")
    body_qualified=False
    if dynamic:
        if alignment is None:
            raise ValueError("PREMESH_AXIS_ROLE_ALIGNMENT_REQUIRED")
        joint_pos=seq.kind_ids[0]==int(RigTokenKindV6.JOINT)
        roles=seq.pointer_b[0,joint_pos]
        if (row.get("template_sha256")!=model.cfg.humanoid_body_template_sha256
            or row.get("source_joint_role_address_sha256")!=tensor_digest(roles)
            or row.get("joint_role_bindings_source_reviewed") is not True
            or row.get("nonrole_joint_addresses_reviewed") is not True):
            raise ValueError("PREMESH_AXIS_ROLE_AUTHORITY")
        from .axis_dynamic_body_role_grammar_v2 import source_body_path_mask_v2
        source_body_path_mask_v2(joint_parents=seq.pointer_a[0,joint_pos],
            joint_roles=roles,role_parents=model.cfg.humanoid_body_template_parents)
        body_qualified=True
    if body_requested:
        xyz,mask=teacher.body_xyz,teacher.body_mask
        if (alignment is None or not isinstance(xyz,Tensor) or not isinstance(mask,Tensor)
            or xyz.requires_grad or mask.dtype!=torch.bool
            or xyz.shape!=alignment.aligned_joint_xyz.shape or mask.shape!=xyz.shape[:2]
            or xyz.device!=memory.device or mask.device!=memory.device or not mask.any()
            or not torch.isfinite(xyz).all() or (xyz.abs()>1.0001).any()
            or row.get("source_body_joint_xyz_sha256")!=tensor_digest(xyz)
            or row.get("source_body_joint_mask_sha256")!=tensor_digest(mask)
            or row.get("body_teacher_source")!="INDEPENDENT_REVIEWED_NATIVE_JOINTS"
            or row.get("template_sha256")!=alignment.template_sha256):
            raise ValueError("PREMESH_AXIS_BODY_RECEIPT_DRIFT")
        if dynamic and not torch.isin(torch.nonzero(mask[0],as_tuple=False).flatten(),roles[roles>=0]).all():
            raise ValueError("PREMESH_AXIS_BODY_ROLE_BINDING")
    # Chain/control qualifications are independent source claims. A rig does
    # not prove absent controls, DOF or authored constraints. The existing
    # grammar loss remains the authority for legal tokens.
    intervention=(row.get("intervention_qualification_status")=="QUALIFIED_SOURCE_CONTROL_CONSEQUENCE"
                  and isinstance(row.get("source_intervention_sha256"),str)
                  and len(row["source_intervention_sha256"])==64)
    loss,parts=qualified_axis_rig_skin_sequence_loss_v6(
        model.axis,memory,seq,tokens_per_joint=model.cfg.skin_tokens_per_joint,
        executable_constraint_operators=RIG_CONSTRAINT_OPERATOR_IDS_V1,
        control_intervention_qualified=intervention,
        structural_chains_qualified=row.get("native_structural_chains_independently_verified") is True,
        mechanical_part_graph_qualified=False,
        dense_joint_structure_boost=model.cfg.axis_dense_joint_structure_boost,
        dense_joint_threshold=model.cfg.axis_dense_joint_threshold,
        source_body_roles_qualified=body_qualified,
        source_body_role_count=len(model.cfg.humanoid_body_template_joint_names) if body_qualified else 0,
        control_absence_qualified=row.get("source_authored_control_graph_status")=="VERIFIED_NO_AUTHORED_CONTROLS",
        chain_absence_qualified=row.get("source_auxiliary_chain_status")=="VERIFIED_NO_AUXILIARY_CHAINS",
        frame_dof_qualified=row.get("source_joint_dof_qualification_status")=="QUALIFIED_SOURCE_JOINT_DOF_LIMITS")
    out={"premesh_axis_program":loss}
    if body_requested:
        body=qualified_body_alignment_losses_v1(alignment,source_body_joint_xyz=xyz,
            source_joint_mask=mask,template=model.humanoid_body_aligner.template)
        out["premesh_body_alignment"]=body["total"]
    if not all(torch.isfinite(v) for v in out.values()):
        raise ValueError("PREMESH_AXIS_LOSS_NONFINITE")
    return out


def premesh_native_mira_objective_v1(*,model,state,memory,axis_teacher,skin_teacher,
        registry,manifest_sha256,source_asset_sha256,source_qualification_key,
        native_probe_seed,generated_sequence=None):
    """Same MIRA/geodesic decoder, independently admitted native query domain.

    The rig program is qualified by premesh_axis_objective_v1 before calling
    this function. Teacher forcing is causal; no teacher rig, native mesh or
    skin is used to build AXIS memory. Native topology is an evaluation domain
    for the existing indexed/geodesic decoder, not a student product mesh.
    Optional generated rig rollout uses existing joint correspondence court;
    it does not require a generated vertex correspondence.
    """
    from .training_engine import axis_teacher_sequence_sha256_v6
    if (not isinstance(skin_teacher,SourceNativeR3SkinFieldTeacherV1)
        or not isinstance(axis_teacher,PreMeshAxisTeacherV1)
        or skin_teacher.source_face_witness.source_asset_sha256!=source_asset_sha256
        or skin_teacher.source_qualification_key!=source_qualification_key
        or not model.cfg.hybrid_scoped_fields_v3 or not model.training
        or not torch.is_grad_enabled()):
        raise ValueError("PREMESH_MIRA_NATIVE_SOURCE_DRIFT")
    seq=axis_teacher.sequence
    digest=axis_teacher_sequence_sha256_v6(seq)
    if digest!=skin_teacher.axis_teacher_sequence_sha256:
        raise ValueError("PREMESH_MIRA_AXIS_SEQUENCE_DRIFT")
    controls=model.axis(memory,seq)
    rollout=None
    matched=0
    if generated_sequence is not None:
        if getattr(model.mira,"hierarchical_skin",None) is None:
            raise ValueError("PREMESH_MIRA_GENERATED_RIG_REQUIRES_INDEXED_HIERARCHY")
        from .axis_rollout_skin_correspondence_v1 import match_rollout_sequences_v1
        from .humanoid_skin_capacity_v1 import MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS
        court=match_rollout_sequences_v1(seq,generated_sequence,model.axis.config)
        matched=court.matched_joint_count
        if matched:
            if len(skin_teacher.source_face_witness.vertices)*court.student_joint_count>MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS:
                raise ValueError("PREMESH_MIRA_GENERATED_RIG_RESOURCE_HOLD")
            predicted=model.axis(memory,generated_sequence)
            rollout=(generated_sequence,court,predicted["hidden"],
                     predicted["skin_code_logits"],predicted["coord_logits"])
    loss,parts=native_r3_mira_skin_loss_v1(
        model=model,state=state,axis_hidden=controls["hidden"],
        axis_skin_code_logits=controls["skin_code_logits"],
        axis_teacher_sequence=seq,teacher=skin_teacher,registry=registry,
        dataset_manifest_sha256=manifest_sha256,axis_sequence_sha256=digest,
        native_probe_seed=native_probe_seed,native_probe_sequence=seq,
        native_authored_pose_weight=1. if skin_teacher.native_authored_pose is not None else 0.,
        student_rollout=rollout,student_rollout_weight=.25 if rollout is not None else 0.)
    return loss,dict(qualified_point_count=int(parts["qualified_point_count"]),
        generated_rig_attempted=generated_sequence is not None,
        generated_rig_matched_joints=matched,
        generated_rig_skin_supervised="native_rollout_skin" in parts,
        authored_pose_supervised="native_authored_pose" in parts,
        student_mesh_required=False)
