from dataclasses import replace
import pytest
import torch

from models.axis.rig_program_model_v6 import RigTokenKindV6, AXIS_V6_PRODUCT_ARCHITECTURE_ID
from models.rss_vnext import RSSvNextConfig,RSSvNextPatchEncoderForTests,RSSvNextUnifiedCharacterModel
from models.rss_vnext.native_axis_prefix_objective_v1 import SCHEMA,ADMISSION,MEMORY_ABI
from models.rss_vnext.native_mira_independent_objective_v1 import native_mira_independent_objective_v1
from models.rss_vnext.mira_embedded_codec_source_training_v1 import NATIVE_DOMAIN
from models.rss_vnext.stationary_d_fsq_teacher_export_v1 import SCHEMA as D_SCHEMA
from models.rss_vnext.realsas_virtual_camera_policy_v1 import target_canonical_and_six_cameras_v1
from models.rss_vnext.training_engine import (
    architecture_digest,axis_teacher_sequence_sha256_v6 as seq_digest,
    frozen_mira_codec_state_sha256_v6 as codec_digest,source_surface_tensor_sha256 as digest,
)
from tests.models.test_rss_vnext_native_r3_skin_field_v1 import _source
from tests.models.test_rss_vnext_mira_embedded_codec_source_training_v1 import two_joints


@pytest.mark.parametrize("partial",[False,True])
def test_native_mira_independent_live_optimizer_no_extraction(monkeypatch,partial):
    torch.manual_seed(712)
    torch.set_num_threads(1)
    cfg=replace(RSSvNextConfig.tiny_for_test(),
        skin_group_mixture_policy="HUMANOID_TAILORRIG_RECIPROCAL_GEODESIC_V1",
        skin_max_influences=2)
    net=RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim)).train()
    for p in net.mira.codec.parameters():
        p.requires_grad_(False)
    net.mira.codec.eval()
    def forbidden(*args,**kwargs):
        raise AssertionError("M* extraction invoked by native MIRA")
    monkeypatch.setattr(net,"build_seeded_mechanics_candidate_v1",forbidden)
    monkeypatch.setattr(net,"build_mesh_candidate",forbidden)
    _,cams=target_canonical_and_six_cameras_v1(batch_size=1)
    state=net.encode_generated_multiview(torch.rand(1,2,4,16,16),None,
        generated_rgba=torch.rand(1,6,4,16,16),generated_cameras=cams,
        generated_normals=torch.rand(1,6,3,16,16)*2-1,
        generation_checkpoint_sha256="a"*64,source_binding_sha256="b"*64)
    seq=two_joints(cfg)
    slots=torch.where(seq.kind_ids[0]==int(RigTokenKindV6.JOINT))[0]
    coords=seq.coord_indices.clone()
    coords[0,slots]=torch.tensor([[128,120,128],[150,160,128]])
    seq=replace(seq,coord_indices=coords)
    codes=seq.skin_code_ids.clone()
    codes[seq.kind_ids==int(RigTokenKindV6.SKIN_CODE)]=0
    prefix=replace(seq,skin_code_ids=codes)
    teacher,registry=_source()
    w=teacher.source_face_witness
    teacher=replace(teacher,axis_teacher_sequence_sha256=seq_digest(seq))
    registry={"qualified":dict(registry["qualified"],
        teacher_receipt_sha256=teacher.receipt_sha256(),
        axis_teacher_sequence_sha256=seq_digest(seq))}
    common=dict(dataset_manifest_sha256="e"*64,source_asset_sha256=w.source_asset_sha256,
        source_qualification_key="qualified",source_binding_sha256="b"*64,
        combined_generation_checkpoint_sha256="a"*64)
    prefix_row=dict(common,schema=SCHEMA,admission_status=ADMISSION,
        observed_rgba_sha256=digest(state.observed_rgba),
        architecture_id=AXIS_V6_PRODUCT_ARCHITECTURE_ID,architecture_sha256=architecture_digest(cfg),
        teacher_sequence_sha256=seq_digest(prefix),memory_abi=MEMORY_ABI,
        coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,source_joint_frame_prefix_independently_verified=True,
        source_teacher_is_loss_only=True,skin_codes_are_unqualified_placeholders=True,
        student_mesh_required=False)
    fixed=dict(common,schema=D_SCHEMA,domain=NATIVE_DOMAIN,d_step=1,
        input_rig_sequence_sha256=seq_digest(prefix),teacher_sequence_sha256=seq_digest(seq),
        mira_codec_state_sha256=codec_digest(net),d_mesh_address_sha256=w.receipt_sha256(),
        source_dense_weights_sha256=digest(teacher.native_skin[None]),
        d_handoff_sha256="1"*64,d_frozen_upstream_state_sha256="2"*64,product_skin_qualified=False)
    args=dict(model=net,state=state,prefix_sequence=prefix,prefix_admission_key="prefix",
        final_sequence=seq,stationary_receipt=fixed,teacher=teacher,
        axis_prefix_registry={"prefix":prefix_row},native_skin_registry=registry,
        dataset_manifest_sha256="e"*64,source_binding_sha256="b"*64,
        generation_checkpoint_sha256="a"*64)
    if partial:
        from models.rss_vnext.native_mira_independent_objective_v1 import PARTIAL_SCHEMA,PARTIAL_CODE_POLICY
        from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
        v=teacher.native_skin.clone()
        v[4]=0.
        support=torch.tensor([True,True,True,True,False,True])
        teacher=replace(teacher,native_skin=v,native_vertex_skin_mask=support,
            sample_mask=torch.tensor([True,False]),axis_teacher_sequence_sha256=seq_digest(prefix))
        registry={"qualified":dict(registry["qualified"],
            teacher_receipt_sha256=teacher.receipt_sha256(),
            native_skin_sha256=tensor_sha256_v1(v),
            axis_teacher_sequence_sha256=seq_digest(prefix),
            native_vertex_skin_mask_sha256=tensor_sha256_v1(support),
            native_skin_coverage_policy="QUALIFIED_VERTEX_AND_TRIANGLE_MASK_V1")}
        policy=dict(common,schema=PARTIAL_SCHEMA,code_policy=PARTIAL_CODE_POLICY,
            input_rig_sequence_sha256=seq_digest(prefix),mira_codec_state_sha256=codec_digest(net),
            native_r3_teacher_receipt_sha256=teacher.receipt_sha256(),
            d_step=1,d_handoff_sha256="1"*64,stationary_source_codes_qualified=False,
            product_skin_qualified=False)
        args.update(teacher=teacher,native_skin_registry=registry,
                    final_sequence=None,stationary_receipt=None,partial_code_receipt=policy)
        with pytest.raises(ValueError,match="PARTIAL_RECEIPT"):
            native_mira_independent_objective_v1(**{**args,"partial_code_receipt":dict(policy,mira_codec_state_sha256="0"*64)})
    else:
        with pytest.raises(ValueError,match="STATIONARY_RECEIPT"):
            native_mira_independent_objective_v1(**{**args,"stationary_receipt":dict(fixed,mira_codec_state_sha256="0"*64)})
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        native_mira_independent_objective_v1(**{**args,"native_skin_registry":{}})
    opt=torch.optim.Adam((p for p in net.parameters() if p.requires_grad),lr=1e-3)
    before=net.mira.hierarchical_skin.bone_scorer.weight.detach().clone()
    loss,parts=native_mira_independent_objective_v1(**args)
    assert parts["qualified_point_count"]==(1 if partial else 2) and torch.isfinite(loss)
    assert net.axis.training
    assert "live_mstar_skin_observation" not in parts
    loss.backward()
    assert net.iris.scene.scene_queries.grad.abs().sum()>0
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in net.axis.parameters())
    assert all(p.grad is None for p in net.mira.codec.parameters())
    opt.step()
    assert not torch.equal(before,net.mira.hierarchical_skin.bone_scorer.weight)
    assert codec_digest(net)==fixed["mira_codec_state_sha256"]
