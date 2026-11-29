from __future__ import annotations

"""Independent native AXIS/MIRA loss on the existing product carrier.

Use the reviewed source skeleton prefix plus D's fixed FSQ suffix, not an
invented product mesh or a nearest-vertex transport. This operator does not
grant product admission or excuse missing mesh-dependent objectives.
"""
from collections.abc import Mapping
from dataclasses import replace
import torch

from models.axis.rig_program_model_v6 import RigTokenKindV6
from .native_axis_prefix_objective_v1 import validate_native_axis_prefix_teacher_v1
from .native_source_skin_field_v1 import (
    SourceNativeR3SkinFieldTeacherV1, native_r3_mira_skin_loss_v1,
)
from .stationary_d_fsq_teacher_export_v1 import SCHEMA as D_SCHEMA
from .mira_embedded_codec_source_training_v1 import NATIVE_DOMAIN

MEMORY_ABI = "EXISTING_STRUCTURAL_CONTROL_MEMORY_WITHOUT_MESH_V1"


def native_mira_independent_objective_v1(
    *, model, state, prefix_sequence, prefix_admission_key,
    final_sequence, stationary_receipt, teacher, axis_prefix_registry,
    native_skin_registry, dataset_manifest_sha256, source_binding_sha256,
    generation_checkpoint_sha256, native_probe_seed=0,
    native_authored_pose_weight=0.,
):
    """Train native skin/chain/deformation on one H with no extracted M*.

    The trusted stationary receipt must be retained from D's completed
    export (not generated from this objective). It is derived evidence;
    independent native prefix and R3 receipts remain mandatory. The caller
    validates generated conditioning before entering this operator.
    """
    from .training_engine import (
        axis_teacher_sequence_sha256_v6 as seq_digest,
        frozen_mira_codec_state_sha256_v6 as codec_digest,
        source_surface_tensor_sha256 as digest,
    )
    if (not isinstance(teacher,SourceNativeR3SkinFieldTeacherV1)
        or getattr(model.mira,"hierarchical_skin",None) is None
        or any(p.requires_grad for p in model.mira.codec.parameters())
        or (model.cfg.axis_body_role_policy=="LOCKED_PREFIX_V1"
            and bool(model.cfg.humanoid_body_template_joint_names))
        or type(native_probe_seed) is not int or native_probe_seed<0):
        raise ValueError("NATIVE_MIRA_INDEPENDENT_DOMAIN")
    w=teacher.source_face_witness
    # This path binds a FULL stationary D export. Partial native R3 evidence
    # must not impersonate full D coverage or qualified FSQ labels.
    if teacher.native_vertex_skin_mask is not None and not bool(teacher.native_vertex_skin_mask.all()):
        raise ValueError("NATIVE_MIRA_INDEPENDENT_PARTIAL_REQUIRES_SEPARATE_CODE_POLICY")
    validate_native_axis_prefix_teacher_v1(
        model=model,state=state,sequence=prefix_sequence,
        admission_key=prefix_admission_key,registry=axis_prefix_registry,
        manifest_sha256=dataset_manifest_sha256,source_asset_sha256=w.source_asset_sha256,
        source_qualification_key=teacher.source_qualification_key,
        source_binding_sha256=source_binding_sha256,
        generation_checkpoint_sha256=generation_checkpoint_sha256)
    final_sequence.validate(model.axis.config)
    # Only stationary D skin labels may differ from the reviewed scaffold.
    # Unknown controls/parts must not become fabricated absence targets.
    before=seq_digest(prefix_sequence)
    final=seq_digest(final_sequence)
    if seq_digest(replace(final_sequence,skin_code_ids=prefix_sequence.skin_code_ids))!=before:
        raise ValueError("NATIVE_MIRA_INDEPENDENT_PREFIX_DRIFT")
    kinds=final_sequence.kind_ids[0]
    valid=final_sequence.attention_mask[0].bool()
    joints=valid & (kinds==int(RigTokenKindV6.JOINT))
    codes=valid & (kinds==int(RigTokenKindV6.SKIN_CODE))
    if (int(joints.sum())<2 or int(codes.sum())!=int(joints.sum())*model.cfg.skin_tokens_per_joint
        or teacher.native_skin.shape!=(len(w.vertices),int(joints.sum()))):
        raise ValueError("NATIVE_MIRA_INDEPENDENT_CAUSAL_DOMAIN")
    expected=dict(schema=D_SCHEMA,domain=NATIVE_DOMAIN,
        dataset_manifest_sha256=dataset_manifest_sha256,
        source_asset_sha256=w.source_asset_sha256,
        source_qualification_key=teacher.source_qualification_key,
        source_binding_sha256=source_binding_sha256,
        combined_generation_checkpoint_sha256=generation_checkpoint_sha256,
        input_rig_sequence_sha256=before,teacher_sequence_sha256=final,
        mira_codec_state_sha256=codec_digest(model),
        d_mesh_address_sha256=w.receipt_sha256(),
        source_dense_weights_sha256=digest(teacher.native_skin[None]),
        product_skin_qualified=False)
    def sha64(x):
        return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)
    if (not isinstance(stationary_receipt,Mapping)
        or any(stationary_receipt.get(k)!=v for k,v in expected.items())
        or type(stationary_receipt.get("d_step")) is not int
        or stationary_receipt["d_step"]<1
        or not all(sha64(stationary_receipt.get(k)) for k in (
            "d_handoff_sha256","d_frozen_upstream_state_sha256"))
        or teacher.axis_teacher_sequence_sha256!=final):
        raise ValueError("NATIVE_MIRA_INDEPENDENT_STATIONARY_RECEIPT")
    # Independently verify the R3 receipt before AXIS runs.
    indices=torch.where(teacher.sample_mask)[0][:1]
    teacher.replay(trusted_registry=native_skin_registry,
        dataset_manifest_sha256=dataset_manifest_sha256,
        expected_axis_sequence_sha256=final,sample_indices=indices,
        require_layer_partition=False)
    memory=model._control_memory(state,model._structural_memory(state,None),None)
    controls=model.axis(memory,final_sequence)
    # This is causal teacher-forced native supervision; no claim that a
    # free-running student rig or product M* has been reconstructed.
    return native_r3_mira_skin_loss_v1(
        model=model,state=state,axis_hidden=controls["hidden"],
        axis_skin_code_logits=controls["skin_code_logits"],
        axis_teacher_sequence=final_sequence,teacher=teacher,
        registry=native_skin_registry,dataset_manifest_sha256=dataset_manifest_sha256,
        axis_sequence_sha256=final,native_probe_seed=native_probe_seed,
        native_probe_sequence=final_sequence,
        native_authored_pose_weight=native_authored_pose_weight)
