from __future__ import annotations

"""Independent native AXIS/MIRA loss on the existing product carrier.

Use the reviewed source skeleton prefix plus D's fixed FSQ suffix, not an
invented product mesh or a nearest-vertex transport. This operator does not
grant product admission or excuse missing mesh-dependent objectives.
"""
from collections.abc import Mapping
from dataclasses import replace
import torch

from models.axis.rig_program_model_v6 import RigTokenKindV6, RigProgramEventV6
from .native_axis_prefix_objective_v1 import validate_native_axis_prefix_teacher_v1, PARTIAL_SCHEMA as PARTIAL_AXIS_SCHEMA
from .native_source_skin_field_v1 import (
    SourceNativeR3SkinFieldTeacherV1, native_r3_mira_skin_loss_v1,
)
from .stationary_d_fsq_teacher_export_v1 import SCHEMA as D_SCHEMA
from .mira_embedded_codec_source_training_v1 import NATIVE_DOMAIN

MEMORY_ABI = "EXISTING_STRUCTURAL_CONTROL_MEMORY_WITHOUT_MESH_V1"
PARTIAL_SCHEMA = "RSSvNext.NativePartialMiraCodePolicy.v1"
PARTIAL_CODE_POLICY = "CAUSAL_STUDENT_FSQ_SUFFIX_STE_NO_LABEL_CE_V1"


@torch.no_grad()
def generate_native_skin_suffix_v1(axis, memory, scaffold):
    """Replay the reviewed rig prefix, then generate ONLY the skin suffix.

    No GT skin token enters KV memory. The existing streaming decoder is
    used, so the cost is quadratic rather than cubic in sequence length.
    This is teacher-forced rig conditioning, NOT free-running rig inference.
    """
    from .axis_causal_kv_cache_v1 import AXISV6CausalKVCacheV1
    scaffold.validate(axis.config)
    if scaffold.kind_ids.shape[0]!=1 or not bool(scaffold.attention_mask.all()):
        raise ValueError("NATIVE_MIRA_SUFFIX_UNPADDED_BATCH_ONE")
    slots=torch.where(scaffold.kind_ids[0]==int(RigTokenKindV6.SKIN_CODE))[0]
    if (not len(slots) or int(slots[0])==0
        or not bool((scaffold.skin_code_ids[0,slots]==0).all())
        or not torch.equal(slots,torch.arange(int(slots[0]),int(slots[-1])+1,device=slots.device))
        or int(slots[-1])+2!=scaffold.kind_ids.shape[1]
        or int(scaffold.kind_ids[0,-1])!=int(RigTokenKindV6.EOS)):
        raise ValueError("NATIVE_MIRA_SUFFIX_SCAFFOLD")
    # A single host copy avoids a per-attribute GPU sync. Restore every
    # module's original training flag even if KV replay rejects the input.
    rows={k:v[0].detach().cpu().tolist() for k,v in vars(scaffold).items()}
    modes=[(mod,mod.training) for mod in axis.modules()]
    codes=scaffold.skin_code_ids.clone()
    start,end=int(slots[0]),int(slots[-1])
    try:
        axis.eval()
        cache=AXISV6CausalKVCacheV1(axis,memory.detach())
        out=None
        for i in range(end+1):
            code=rows["skin_code_ids"][i]
            if i>=start:
                logits=out["skin_code_logits"][0,-1]
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("NATIVE_MIRA_SUFFIX_NONFINITE")
                code=int(logits.argmax())
                codes[0,i]=code
            event=RigProgramEventV6(
                kind=RigTokenKindV6(rows["kind_ids"][i]),
                coord_indices=tuple(rows["coord_indices"][i]),
                pointer_a=rows["pointer_a"][i],pointer_b=rows["pointer_b"][i],
                pointer_c=rows["pointer_c"][i],aux_type_id=rows["aux_type_ids"][i],
                dof_mask=tuple(rows["dof_masks"][i]),frame_6d=tuple(rows["frame_6d"][i]),
                scalar_params=tuple(rows["scalar_params"][i]),skin_code_id=code,
                anchor_parent_kind=rows["anchor_parent_kind"][i])
            if i<end:
                out=cache.consume(event)
    finally:
        for mod,training in modes:
            mod.training=training
    return replace(scaffold,skin_code_ids=codes)


def native_mira_independent_objective_v1(
    *, model, state, prefix_sequence, prefix_admission_key,
    final_sequence, stationary_receipt, teacher, axis_prefix_registry,
    native_skin_registry, dataset_manifest_sha256, source_binding_sha256,
    generation_checkpoint_sha256, native_probe_seed=0,
    native_authored_pose_weight=0.,
    partial_code_receipt=None,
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
    partial=(teacher.native_vertex_skin_mask is not None
             and not bool(teacher.native_vertex_skin_mask.all()))
    if partial!=(partial_code_receipt is not None) or (partial and (
        final_sequence is not None or stationary_receipt is not None)):
        raise ValueError("NATIVE_MIRA_INDEPENDENT_PARTIAL_REQUIRES_SEPARATE_CODE_POLICY")
    prefix_row,_=validate_native_axis_prefix_teacher_v1(
        model=model,state=state,sequence=prefix_sequence,
        admission_key=prefix_admission_key,registry=axis_prefix_registry,
        manifest_sha256=dataset_manifest_sha256,source_asset_sha256=w.source_asset_sha256,
        source_qualification_key=teacher.source_qualification_key,
        source_binding_sha256=source_binding_sha256,
        generation_checkpoint_sha256=generation_checkpoint_sha256)
    if prefix_row.get("schema")==PARTIAL_AXIS_SCHEMA:
        # Missing frame payloads are loss-only sentinels, not admitted
        # conditioning for stationary codec D or MIRA suffix replay.
        raise ValueError("NATIVE_MIRA_PARTIAL_FRAME_PREFIX_REQUIRES_CONDITIONING_BINDING")
    if partial:
        final_sequence=prefix_sequence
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
        product_skin_qualified=False)
    if not partial:
        from .native_csr_skin_rows_v1 import native_skin_stationary_dense_digest_v1
        expected["source_dense_weights_sha256"]=native_skin_stationary_dense_digest_v1(teacher.native_skin)
    def sha64(x):
        return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)
    if partial:
        # D was fitted on other complete sources. This receipt binds its
        # frozen codec, the qualified rig and masked R3 target, NOT labels.
        partial_expected=dict(schema=PARTIAL_SCHEMA,code_policy=PARTIAL_CODE_POLICY,
            dataset_manifest_sha256=dataset_manifest_sha256,
            source_asset_sha256=w.source_asset_sha256,
            source_qualification_key=teacher.source_qualification_key,
            source_binding_sha256=source_binding_sha256,
            combined_generation_checkpoint_sha256=generation_checkpoint_sha256,
            input_rig_sequence_sha256=before,mira_codec_state_sha256=codec_digest(model),
            native_r3_teacher_receipt_sha256=teacher.receipt_sha256(),
            stationary_source_codes_qualified=False,product_skin_qualified=False)
        if (not isinstance(partial_code_receipt,Mapping)
            or any(partial_code_receipt.get(k)!=v for k,v in partial_expected.items())
            or not sha64(partial_code_receipt.get("d_handoff_sha256"))
            or type(partial_code_receipt.get("d_step")) is not int
            or partial_code_receipt["d_step"]<1
            or teacher.axis_teacher_sequence_sha256!=before):
            raise ValueError("NATIVE_MIRA_INDEPENDENT_PARTIAL_RECEIPT")
    elif (not isinstance(stationary_receipt,Mapping)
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
    replay_sequence=(generate_native_skin_suffix_v1(model.axis,memory,prefix_sequence)
                     if partial else final_sequence)
    controls=model.axis(memory,replay_sequence)
    # This is causal teacher-forced native supervision; no claim that a
    # free-running student rig or product M* has been reconstructed.
    return native_r3_mira_skin_loss_v1(
        model=model,state=state,axis_hidden=controls["hidden"],
        axis_skin_code_logits=controls["skin_code_logits"],
        axis_teacher_sequence=replay_sequence,teacher=teacher,
        registry=native_skin_registry,dataset_manifest_sha256=dataset_manifest_sha256,
        axis_sequence_sha256=final,native_probe_seed=native_probe_seed,
        native_probe_sequence=final_sequence,
        native_authored_pose_weight=native_authored_pose_weight,
        native_predicted_code_replay=partial)
