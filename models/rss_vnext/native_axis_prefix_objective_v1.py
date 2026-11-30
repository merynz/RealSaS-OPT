from __future__ import annotations

"""Independent source-native AXIS prefix objective on the existing main model.

This is a loss operator, not a new trainer, encoder, architecture or admission
issuer. Caller must first validate the generated conditioning receipt. Use
exactly the same mesh-optional memory as native D; never insert source rig or
source geometry into that memory. Full program/FSQ and mesh-aware losses remain
separate consumers of their existing contracts.
"""
from collections.abc import Mapping
import torch
from models.axis.rig_program_model_v6 import (
    AXISSequenceV6, AXIS_V6_PRODUCT_ARCHITECTURE_ID, RigTokenKindV6 as K,
    qualified_axis_rig_skin_sequence_loss_v6,
)
from compiler.realsas_compiler_core.rig_constraint_schema_v1 import RIG_CONSTRAINT_OPERATOR_IDS_V1

SCHEMA = "RealSaS.RSSvNext.NativeAxisPrefixTeacher.v1"
ADMISSION = "QUALIFIED_NATIVE_AXIS_SKELETON_PREFIX"
PARTIAL_SCHEMA = "RealSaS.RSSvNext.NativeAxisPartialFramePrefixTeacher.v1"
PARTIAL_ADMISSION = "QUALIFIED_NATIVE_AXIS_PREFIX_WITH_MASKED_FRAME_PAYLOADS"

def native_prefix_frame_mask_v1(sequence,row):
    if row.get("schema")!=PARTIAL_SCHEMA:
        return None
    from .training_engine import source_surface_tensor_sha256 as digest
    frames=(sequence.kind_ids==int(K.FRAME))&sequence.attention_mask.bool()
    known=frames&(sequence.frame_6d!=0).any(-1)
    if (not bool((frames&~known).any())
        or row.get("source_frame_known_event_mask_sha256")!=digest(known)
        or row.get("unknown_frame_payload_policy")!="ZERO_SENTINEL_NOT_A_ROTATION_TARGET_V1"
        or row.get("source_joint_frame_prefix_independently_verified") is not False
        or row.get("source_joint_graph_independently_verified") is not True
        or row.get("source_known_rotation_rows_independently_verified") is not True
        or row.get("source_joint_dof_qualification_status")=="QUALIFIED_SOURCE_JOINT_DOF_LIMITS"
        or bool((sequence.dof_masks[frames&~known]!=0).any())):
        raise ValueError("NATIVE_AXIS_PREFIX_PARTIAL_FRAME_RECEIPT")
    return known
MEMORY_ABI = "EXISTING_STRUCTURAL_CONTROL_MEMORY_WITHOUT_MESH_V1"


def validate_native_axis_prefix_teacher_v1(
    *, model, state, sequence: AXISSequenceV6, admission_key: str,
    registry: Mapping, manifest_sha256: str, source_asset_sha256: str,
    source_qualification_key: str, source_binding_sha256: str,
    generation_checkpoint_sha256: str,
):
    from .training_engine import (
        architecture_digest, axis_teacher_sequence_sha256_v6,
        source_surface_tensor_sha256 as digest,
    )
    pins = (manifest_sha256, source_asset_sha256, source_binding_sha256,
            generation_checkpoint_sha256)
    if (not all(type(h) is str and len(h)==64 and
                all(c in "0123456789abcdef" for c in h) for h in pins)
        or not source_qualification_key or not admission_key
        or not isinstance(sequence, AXISSequenceV6)
        or model.training != torch.is_grad_enabled()
        or state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
        or state.source_camera_authority!="UNKNOWN_NO_ORIGINAL_CAMERA_PROJECTION"
        or state.camera_features is not None or state.generated_view_count!=6
        or state.generating_checkpoint_sha256!=generation_checkpoint_sha256):
        raise ValueError("NATIVE_AXIS_PREFIX_SOURCE_STATE")
    seq=sequence
    seq.validate(model.axis.config)
    if seq.kind_ids.ndim!=2 or seq.kind_ids.shape[0]!=1:
        raise ValueError("NATIVE_AXIS_PREFIX_BATCH")
    kinds=seq.kind_ids[0]
    # No non-prefix authored controls/chains/anchors are consumed here.
    # A complete legal scaffold is still required by the existing grammar.
    allowed=torch.tensor([int(x) for x in (
        K.BOS,K.JOINT,K.FRAMES_START,K.FRAME,K.CONTROLS_START,
        K.CHAINS_START,K.CONSTRAINTS_START,K.ANCHORS_START,K.SKIN_START,
        K.SKIN_CODE,K.EOS)],device=kinds.device)
    if not torch.isin(kinds,allowed).all():
        raise ValueError("NATIVE_AXIS_PREFIX_NONPREFIX_EVENT")
    joint=kinds==int(K.JOINT)
    roles=seq.pointer_b[0,joint]
    parents=seq.pointer_a[0,joint]
    if (not joint.any() or int(parents[0])!=-1
        or (model.axis.config.root_policy!="NATIVE_FOREST_V1" and bool((parents[1:]<0).any()))
        or any(int(p)<-1 or int(p)>=i for i,p in enumerate(parents))
        or bool((seq.skin_code_ids[0,kinds==int(K.SKIN_CODE)]!=0).any())):
        raise ValueError("NATIVE_AXIS_PREFIX_SCAFFOLD")
    expected=dict(
        schema=SCHEMA,admission_status=ADMISSION,
        dataset_manifest_sha256=manifest_sha256,
        source_asset_sha256=source_asset_sha256,
        source_qualification_key=source_qualification_key,
        source_binding_sha256=source_binding_sha256,
        combined_generation_checkpoint_sha256=generation_checkpoint_sha256,
        observed_rgba_sha256=digest(state.observed_rgba),
        architecture_id=AXIS_V6_PRODUCT_ARCHITECTURE_ID,
        architecture_sha256=architecture_digest(model.cfg),
        teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(seq),
        memory_abi=MEMORY_ABI,
        coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",
        source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,
        source_joint_frame_prefix_independently_verified=True,
        source_teacher_is_loss_only=True,
        skin_codes_are_unqualified_placeholders=True,
        student_mesh_required=False)
    row=registry.get(admission_key)
    if isinstance(row,Mapping) and row.get("schema")==PARTIAL_SCHEMA:
        expected.update(schema=PARTIAL_SCHEMA,admission_status=PARTIAL_ADMISSION,
                        source_joint_frame_prefix_independently_verified=False)
        native_prefix_frame_mask_v1(seq,row)
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("NATIVE_AXIS_PREFIX_RECEIPT_DRIFT")
    roles_qualified=(row.get("joint_role_bindings_source_reviewed") is True
                     and row.get("nonrole_joint_addresses_reviewed") is True)
    if roles_qualified:
        if (model.cfg.axis_body_role_policy!="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
            or row.get("template_sha256")!=model.cfg.humanoid_body_template_sha256
            or row.get("source_joint_role_address_sha256")!=digest(roles)):
            raise ValueError("NATIVE_AXIS_PREFIX_ROLE_RECEIPT")
        from .axis_dynamic_body_role_grammar_v2 import source_body_path_mask_v2
        source_body_path_mask_v2(joint_parents=parents,joint_roles=roles,
            role_parents=model.cfg.humanoid_body_template_parents,
            allow_forest=model.axis.config.root_policy=="NATIVE_FOREST_V1")
    elif bool((roles>=0).any()):
        raise ValueError("NATIVE_AXIS_PREFIX_UNQUALIFIED_ROLES")
    return row, roles_qualified


def native_axis_prefix_objective_v1(
    *, model, state, sequence: AXISSequenceV6, admission_key: str,
    registry: Mapping, manifest_sha256: str, source_asset_sha256: str,
    source_qualification_key: str, source_binding_sha256: str,
    generation_checkpoint_sha256: str,
):
    row, roles_qualified = validate_native_axis_prefix_teacher_v1(
        model=model, state=state, sequence=sequence, admission_key=admission_key,
        registry=registry, manifest_sha256=manifest_sha256,
        source_asset_sha256=source_asset_sha256,
        source_qualification_key=source_qualification_key,
        source_binding_sha256=source_binding_sha256,
        generation_checkpoint_sha256=generation_checkpoint_sha256)
    seq=sequence
    # No source mesh, source rig, new attention bridge or hybrid flag.
    memory=model._control_memory(state,model._structural_memory(state,None),None)
    return qualified_axis_rig_skin_sequence_loss_v6(
        model.axis,memory,seq,tokens_per_joint=model.cfg.skin_tokens_per_joint,
        executable_constraint_operators=RIG_CONSTRAINT_OPERATOR_IDS_V1,
        control_intervention_qualified=False,structural_chains_qualified=False,
        control_absence_qualified=False,chain_absence_qualified=False,
        frame_dof_qualified=(row.get("source_joint_dof_qualification_status")==
                            "QUALIFIED_SOURCE_JOINT_DOF_LIMITS"),
        dense_joint_structure_boost=model.cfg.axis_dense_joint_structure_boost,
        dense_joint_threshold=model.cfg.axis_dense_joint_threshold,
        source_body_roles_qualified=roles_qualified,
        source_body_role_count=len(model.cfg.humanoid_body_template_joint_names)
            if roles_qualified else 0,
        skeleton_prefix_only=True,source_frame_known_mask=native_prefix_frame_mask_v1(seq,row))
