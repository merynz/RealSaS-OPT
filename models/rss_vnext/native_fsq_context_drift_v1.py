from __future__ import annotations

"""Read-only D -> E native FSQ context diagnostic; never a label issuer.

Use a retained, admitted native D batch and its stationary export, then
recompute the same *base* codec on a live E checkpoint in eval mode.
A changed code is evidence of context sensitivity, not an instruction to
replace stationary labels. No product/hierarchical skin claim is made.
"""
from collections.abc import Mapping
from dataclasses import replace
import torch

from models.axis.rig_program_model_v6 import RigTokenKindV6
from .animation_ready_mesh import _normals_indexed
from .humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
from .mira_embedded_codec_source_training_v1 import NATIVE_DOMAIN, NATIVE_TEACHER
from .skin_surface_mass_v1 import POOLING_ABI, tessa_vertex_surface_mass_v1
from .skin_surface_measure_loss_v1 import surface_skin_smooth_l1_v1
from .stationary_d_fsq_teacher_export_v1 import SCHEMA as D_SCHEMA
from .training_engine import (
    axis_teacher_sequence_sha256_v6, frozen_mira_codec_state_sha256_v6,
    source_surface_tensor_sha256 as digest,
)

SCHEMA = "RSSvNext.NativeFSQContextDrift.v1"


def token_context_delta_v1(fixed_ids, live_ids, *, tokens_per_joint: int):
    """Exact token and joint change counts; do not average per-asset ratios."""
    if (type(tokens_per_joint) is not int or tokens_per_joint < 1
        or fixed_ids.dtype != torch.long or live_ids.dtype != torch.long
        or fixed_ids.shape != live_ids.shape or fixed_ids.device != live_ids.device
        or fixed_ids.numel() == 0 or fixed_ids.numel() % tokens_per_joint
        or bool((fixed_ids < 0).any()) or bool((live_ids < 0).any())):
        raise ValueError("NATIVE_FSQ_DRIFT_TOKEN_DOMAIN")
    changed = (fixed_ids != live_ids).reshape(-1, tokens_per_joint)
    return dict(token_count=changed.numel(), changed_token_count=int(changed.sum()),
                joint_count=len(changed), changed_joint_count=int(changed.any(-1).sum()))


@torch.no_grad()
def audit_native_fsq_context_drift_v1(
    *, model, live_state, d_batch, final_sequence, stationary_receipt,
    trusted_d_registry, dataset_manifest_sha256,
):
    """Evaluate fixed and live re-encoded IDs on the identical live E context.

    Caller must generate live_state with the current E checkpoint and the
    identical pinned two-view/generated-view input. This is an explicit
    offline diagnostic, not a live E loss or an admission decision.
    """
    if (any(m.training for m in model.modules())
        or any(p.requires_grad for p in model.mira.codec.parameters())
        or model.cfg.skin_decoder_mode != "POINT_QUERY_CROSS_ATTENTION"
        or d_batch.topology_teacher_tokens is not None
        or d_batch.native_face_witness is None):
        raise ValueError("NATIVE_FSQ_DRIFT_EVAL_OR_DOMAIN")
    w = d_batch.native_face_witness
    seq = d_batch.axis_teacher_sequence
    seq.validate(model.axis.config)
    final_sequence.validate(model.axis.config)
    weights = d_batch.source_dense_weights.detach()
    codec_sha = frozen_mira_codec_state_sha256_v6(model)
    d_state = d_batch.scene
    for state in (d_state, live_state):
        if (state.scene_conditioning_authority != "GENERATED_SIX_VIEW_SHARED_SCENE"
            or state.source_camera_authority != "UNKNOWN_NO_ORIGINAL_CAMERA_PROJECTION"
            or state.camera_features is not None or state.generated_view_count != 6
            or state.generating_checkpoint_sha256 != d_state.generating_checkpoint_sha256
            or digest(state.observed_rgba) != digest(d_state.observed_rgba)):
            raise ValueError("NATIVE_FSQ_DRIFT_SCENE_BINDING")
    expected = dict(schema=D_SCHEMA, domain=NATIVE_DOMAIN,
        dataset_manifest_sha256=dataset_manifest_sha256,
        source_qualification_key=d_batch.source_qualification_key,
        source_asset_sha256=w.source_asset_sha256,
        source_binding_sha256=d_batch.source_binding_sha256,
        d_admission_key=d_batch.admission_key, mira_codec_state_sha256=codec_sha,
        input_rig_sequence_sha256=axis_teacher_sequence_sha256_v6(seq),
        teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(final_sequence),
        source_dense_weights_sha256=digest(weights),
        d_mesh_address_sha256=w.receipt_sha256(),
        scene_triplanes_sha256=digest(d_state.scene_triplanes),
        structural_memory_sha256=digest(d_batch.structural_memory),
        combined_generation_checkpoint_sha256=d_state.generating_checkpoint_sha256,
        product_skin_qualified=False)
    row = stationary_receipt
    if not isinstance(row, Mapping) or any(row.get(k) != v for k,v in expected.items()):
        raise ValueError("NATIVE_FSQ_DRIFT_STATIONARY_RECEIPT")
    source = trusted_d_registry.get(d_batch.admission_key)
    source_expected = dict(
        admission_status=NATIVE_TEACHER, source_codec_domain=NATIVE_DOMAIN,
        dataset_manifest_sha256=dataset_manifest_sha256,
        source_asset_sha256=w.source_asset_sha256,
        source_qualification_key=d_batch.source_qualification_key,
        source_binding_sha256=d_batch.source_binding_sha256,
        scene_generator_binding_sha256=d_state.generating_checkpoint_sha256,
        native_face_witness_sha256=w.receipt_sha256(),
        axis_teacher_sequence_sha256=expected["input_rig_sequence_sha256"],
        source_dense_weights_sha256=expected["source_dense_weights_sha256"],
        scene_triplanes_sha256=expected["scene_triplanes_sha256"],
        structural_memory_sha256=expected["structural_memory_sha256"],
        source_rig_joint_reindex_proven=True, full_source_weight_coverage=True,
        source_rights_independently_verified=True, codec_source_encoder_pooling_abi=POOLING_ABI)
    if not isinstance(source, Mapping) or any(source.get(k) != v for k,v in source_expected.items()):
        raise ValueError("NATIVE_FSQ_DRIFT_D_SOURCE_RECEIPT")
    w.replay(require_layer_partition=False)
    kinds = seq.kind_ids[0]
    valid = seq.attention_mask[0].bool()
    joints = torch.where(valid & (kinds == int(RigTokenKindV6.JOINT)))[0]
    skins = torch.where(valid & (kinds == int(RigTokenKindV6.SKIN_CODE)))[0]
    j = len(joints)
    t = model.cfg.skin_tokens_per_joint
    if j < 2 or bool((joints == 0).any()) or len(skins) != j*t or int(skins.min()) <= int(joints.max()):
        raise ValueError("NATIVE_FSQ_DRIFT_CAUSAL_DOMAIN")
    # Stationary export may change exactly the skin labels, not the rig.
    if axis_teacher_sequence_sha256_v6(replace(final_sequence, skin_code_ids=seq.skin_code_ids)) != expected["input_rig_sequence_sha256"]:
        raise ValueError("NATIVE_FSQ_DRIFT_RIG_CHANGED")
    rest = w.vertices.detach()[None]
    faces = w.faces.detach()
    qualify_humanoid_skin_capacity_v1(vertex_count=rest.shape[1],joint_count=j)
    if (weights.shape != (1,rest.shape[1],j) or weights.device != rest.device
        or rest.device != live_state.scene_triplanes.device
        or rest.dtype != live_state.scene_triplanes.dtype
        or not torch.is_floating_point(weights) or not bool(torch.isfinite(weights).all())
        or bool((weights < 0).any()) or bool((weights > 1).any())
        or not torch.allclose(weights.sum(-1),torch.ones_like(weights[...,0]),atol=1e-6,rtol=0)):
        raise ValueError("NATIVE_FSQ_DRIFT_WEIGHT_DOMAIN")
    # Same native D query and causal pre-JOINT features. Source weights enter
    # only the diagnostic encoder and target loss; never the scene or AXIS.
    h = model.iris.query(live_state.scene_triplanes,rest)["H"]
    normals = _normals_indexed(rest,faces).to(h.dtype)
    component = torch.empty(len(w.vertices),dtype=torch.long,device=faces.device)
    component.scatter_(0,faces.reshape(-1),w.face_component_ids.repeat_interleave(3))
    local = model.surface_mechanics_context.forward_indexed(
        h=h,xyz=rest,faces=faces,normals=normals,
        roles=model.presentation_role_head(h),regions=model.semantic(h),
        afford=model.affordance(h),vertex_component_ids=component,
        face_component_ids=w.face_component_ids)
    memory = model._control_memory(live_state,model._structural_memory(live_state,None),None)
    hidden = model.axis(memory,seq)["hidden"][:,joints-1]
    features = torch.cat((local,rest),dim=-1)
    mass = tessa_vertex_surface_mass_v1(rest,faces)
    codec = model.mira.codec
    live_ids,_,_ = codec.source_ste_tokens_with_quantization_loss_v1(
        weights,features,hidden,surface_vertex_mass=mass)
    fixed_ids = final_sequence.skin_code_ids[0,skins].reshape(live_ids.shape)
    counts = token_context_delta_v1(fixed_ids,live_ids,tokens_per_joint=t)
    mask = torch.ones((1,j),dtype=torch.bool,device=hidden.device)
    def base_error(ids):
        codes = codec.quantizer.token_ids_to_codes(ids).to(dtype=hidden.dtype)
        pred = model.mira.spatial_decoder(local,rest,hidden,codes,mask,vertex_normals=normals).weights
        loss = surface_skin_smooth_l1_v1(pred,weights,mass)
        if not bool(torch.isfinite(loss)):
            raise ValueError("NATIVE_FSQ_DRIFT_NONFINITE_REPLAY")
        return float(loss)
    fixed_error, live_error = base_error(fixed_ids), base_error(live_ids)
    return dict(schema=SCHEMA, **counts, source_asset_sha256=w.source_asset_sha256,
        source_qualification_key=d_batch.source_qualification_key,
        d_scene_sha256=expected["scene_triplanes_sha256"],
        live_scene_sha256=digest(live_state.scene_triplanes),
        mira_codec_state_sha256=codec_sha,
        fixed_label_live_base_loss=fixed_error, reencoded_live_base_loss=live_error,
        base_loss_delta=fixed_error-live_error,
        product_skin_qualified=False, stationary_labels_replaced=False)
