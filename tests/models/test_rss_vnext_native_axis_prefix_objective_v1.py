"""Actual main model CPU regression; synthetic receipts, not corpus admission."""
from dataclasses import replace
import pytest
import torch
from models.rss_vnext import (
    RSSvNextConfig, RSSvNextUnifiedCharacterModel, RSSvNextPatchEncoderForTests,
)
from models.axis.rig_program_model_v6 import (
    AXISSequenceV6, AXIS_V6_PRODUCT_ARCHITECTURE_ID,
    RigProgramEventV6 as E, RigTokenKindV6 as K,
)
from models.rss_vnext.native_axis_prefix_objective_v1 import (
    SCHEMA, ADMISSION, MEMORY_ABI, native_axis_prefix_objective_v1,
)
from models.rss_vnext.training_engine import (
    architecture_digest, axis_teacher_sequence_sha256_v6,
    source_surface_tensor_sha256 as digest,
)
from models.rss_vnext.realsas_virtual_camera_policy_v1 import target_canonical_and_six_cameras_v1


def test_native_prefix_reuses_main_memory_without_mesh_or_fsq_authority():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    cfg=replace(RSSvNextConfig.tiny_for_test(),component_signed_field_enabled=True)
    model=RSSvNextUnifiedCharacterModel(
        cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim),
    ).train()
    rgba=torch.rand(1,2,4,16,16)
    generated=torch.rand(1,6,4,16,16)
    _,cam=target_canonical_and_six_cameras_v1(1,device="cpu",dtype=rgba.dtype)
    manifest,asset,source,gen=("a"*64,"b"*64,"c"*64,"d"*64)
    state=model.encode_generated_multiview(
        rgba,None,generated_rgba=generated,generated_cameras=cam,
        generated_normals=torch.zeros(1,6,3,16,16),
        generation_checkpoint_sha256=gen,source_binding_sha256=source)
    seq=AXISSequenceV6.from_events([
        E(K.BOS),E(K.JOINT,pointer_a=-1,coord_indices=(1,2,3)),
        E(K.JOINT,pointer_a=0,coord_indices=(4,5,6)),
        E(K.FRAMES_START),
        E(K.FRAME,pointer_a=0,frame_6d=(1.,0.,0.,0.,1.,0.)),
        E(K.FRAME,pointer_a=1,frame_6d=(1.,0.,0.,0.,1.,0.)),
        E(K.CONTROLS_START),E(K.CHAINS_START),E(K.CONSTRAINTS_START),
        E(K.ANCHORS_START),E(K.SKIN_START),
        *[E(K.SKIN_CODE,skin_code_id=0) for _ in range(2*cfg.skin_tokens_per_joint)],
        E(K.EOS)],device=rgba.device)
    row=dict(schema=SCHEMA,admission_status=ADMISSION,
        dataset_manifest_sha256=manifest,source_asset_sha256=asset,
        source_qualification_key="qualified",source_binding_sha256=source,
        combined_generation_checkpoint_sha256=gen,observed_rgba_sha256=digest(rgba),
        architecture_id=AXIS_V6_PRODUCT_ARCHITECTURE_ID,
        architecture_sha256=architecture_digest(cfg),
        teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(seq),
        memory_abi=MEMORY_ABI,coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",
        source_rights_independently_verified=True,canonical_frame_independently_verified=True,
        source_joint_frame_prefix_independently_verified=True,source_teacher_is_loss_only=True,
        skin_codes_are_unqualified_placeholders=True,student_mesh_required=False)
    kwargs=dict(model=model,state=state,sequence=seq,admission_key="prefix",
        registry={"prefix":row},manifest_sha256=manifest,source_asset_sha256=asset,
        source_qualification_key="qualified",source_binding_sha256=source,
        generation_checkpoint_sha256=gen)
    with pytest.raises(ValueError,match="RECEIPT_DRIFT"):
        native_axis_prefix_objective_v1(**{**kwargs,"registry":{}})
    with pytest.raises(ValueError,match="RECEIPT_DRIFT"):
        native_axis_prefix_objective_v1(**{**kwargs,"registry":{"prefix":{
            **row,"architecture_sha256":"f"*64}}})
    loss,parts=native_axis_prefix_objective_v1(**kwargs)
    assert set(parts)=={"token_kind","coordinate","pointer_a_logits","frame"}
    assert loss.isfinite()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0
               for p in model.axis.parameters())
    assert model.control_cross.in_proj_weight.grad is not None
    assert model.control_cross.in_proj_weight.grad.abs().sum()>0
    assert model.iris.scene.scene_queries.grad is not None
    assert model.iris.scene.scene_queries.grad.abs().sum()>0
    assert all(p.grad is None for p in model.mira.codec.parameters())
    # No code/constraint/termination target is authorized by the scaffold.
    assert "skin_code_logits" not in parts and "dof" not in parts

    # Partial-frame authority is a different receipt. Keep FRAME kind and
    # owner addresses, but the zero sentinel never becomes a rotation target.
    from models.rss_vnext.native_axis_prefix_objective_v1 import (
        PARTIAL_SCHEMA,PARTIAL_ADMISSION,
    )
    frames=seq.kind_ids==int(K.FRAME)
    known=frames.clone()
    known[0,5]=False
    payload=seq.frame_6d.clone()
    payload[0,5]=0
    partial=replace(seq,frame_6d=payload)
    partial_row=dict(row,schema=PARTIAL_SCHEMA,admission_status=PARTIAL_ADMISSION,
        teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(partial),
        source_joint_frame_prefix_independently_verified=False,
        source_joint_graph_independently_verified=True,
        source_known_rotation_rows_independently_verified=True,
        source_frame_known_event_mask_sha256=digest(known),
        unknown_frame_payload_policy="ZERO_SENTINEL_NOT_A_ROTATION_TARGET_V1")
    pkw={**kwargs,"sequence":partial,"registry":{"prefix":partial_row}}
    with pytest.raises(ValueError,match="PARTIAL_FRAME_RECEIPT"):
        native_axis_prefix_objective_v1(**{**pkw,"registry":{"prefix":{
            **partial_row,"source_frame_known_event_mask_sha256":"f"*64}}})
    # Independent forward on detached source images, avoiding reuse of the
    # first backward's graph. Inspect exact gradient of the FRAME head.
    fresh=model.encode_generated_multiview(
        rgba,None,generated_rgba=generated,generated_cameras=cam,
        generated_normals=torch.zeros(1,6,3,16,16),
        generation_checkpoint_sha256=gen,source_binding_sha256=source)
    pkw["state"]=fresh
    model.zero_grad(set_to_none=True)
    loss,parts=native_axis_prefix_objective_v1(**pkw)
    assert set(parts)=={"token_kind","coordinate","pointer_a_logits","frame"}
    with torch.no_grad():
        memory=model._control_memory(fresh,model._structural_memory(fresh,None),None)
        prediction=model.axis(memory,partial)["frame_6d"][0,3]
        expected=torch.nn.functional.smooth_l1_loss(prediction,partial.frame_6d[0,4])
        torch.testing.assert_close(parts["frame"],expected)
    loss.backward()
    assert model.axis.frame_6d_head.weight.grad.abs().sum()>0
    assert model.axis.coord_head.weight.grad.abs().sum()>0

