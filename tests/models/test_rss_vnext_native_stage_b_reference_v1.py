from types import SimpleNamespace
import pytest
import torch

from models.rss_vnext.realsas_native_stage_b_reference_v1 import (
    pack_reference, unpack_reference_levels, validate_native_config,
    native_bank_digest, qualify_native_stage_b_bank_v1, NativeStageBPinV1,
    NATIVE_SHARED_FIELDS, NATIVE_LEVEL_FIELDS, VIEWS, SCHEMA, STAGE,
    stage_b_input_from_canonical_v1,restore_square_view_bank_v1,CANONICAL_INPUT_POLICY,
)
from models.rss_vnext.factory_reference_layer_bank_v1 import (
    SCHEMA as FACTORY_SCHEMA, actor_truth_digest, semantic_policy_digest,
)
from models.rss_vnext.realsas_stageab_source_court_v2 import (
    AUTHORITY, source_tensor_bytes_sha256_v2,
)


def test_reference_pack_is_modality_major_and_subject_safe():
    x = torch.stack([torch.full((3, 8, 8), .25), torch.full((3, 8, 8), .75)])
    n = torch.arange(6.).reshape(6, 1, 1).expand(6, 2, 1024)
    c = n + 10
    images, prompts = pack_reference(x, n, c)
    assert images.shape == (24, 3, 8, 8)
    assert images[:, 0, 0, 0].tolist() == [-.5]*6 + [.5]*6 + [-.5]*6 + [.5]*6
    assert prompts[:, 0, 0].tolist() == list(range(6))*2 + list(range(10, 16))*2
    out = torch.arange(24.).reshape(24, 1, 1, 1).expand(24, 3, 8, 8)/24
    bank = unpack_reference_levels([SimpleNamespace(images=out)]*3,
                                   batch_size=2, height=8, width=8)
    for color, normal in bank:
        torch.testing.assert_close(normal[1, :, 0, 0, 0], torch.arange(6., 12.)/24)
        torch.testing.assert_close(color[0, :, 0, 0, 0], torch.arange(12., 18.)/24)
    with pytest.raises(ValueError, match="LEVEL_COUNT"):
        unpack_reference_levels([], batch_size=2, height=8, width=8)


def test_native_graph_does_not_accept_cleanroom_or_mvadapter():
    cfg = dict(num_views=6, in_channels=8, out_channels=4,
               cross_attention_dim=1024, projection_class_embeddings_input_dim=2048,
               class_embed_type="projection", selfattn_block="self_rowwise",
               multiview_attention=True, sparse_mv_attention=True,
               mvcd_attention=True, cd_attention_last=False, cd_attention_mid=False,
               use_dino=False)
    validate_native_config(cfg)
    for key, value in (("selfattn_block", "custom"), ("num_views", 12),
                       ("projection_class_embeddings_input_dim", 1024)):
        with pytest.raises(ValueError, match="GRAPH_DRIFT"):
            validate_native_config({**cfg, key: value})


def test_snapshot_rights_are_independent_and_fail_closed(tmp_path):
    pin = NativeStageBPinV1("pengHTYX/MacLab-Era3D-512-6view", "revision", {}, "a"*64)
    with pytest.raises(ValueError, match="RIGHTS_HOLD"):
        pin.verify(tmp_path, trusted_rights={})


def fixture_bank():
    policy = dict(schema_id="reference", roles=["hair", "face", "body", "cloth"],
                  keep_roles=[["hair", "face", "body", "cloth"],
                              ["face", "body", "cloth"], ["face", "body"]])
    front=torch.ones(1,3,8,8)
    h,w=512,288
    tensors = dict(canonical_front_rgb=front,canonical_rgb=stage_b_input_from_canonical_v1(front,resolution=h),
                   rgb=torch.full((1, 6, 3, h, w), .7),
                   normal_encoded_rgb=torch.full((1, 6, 3, h, w), .5),
                   alpha=torch.ones(1, 6, 1, h, w),
                   valid=torch.ones(1, 6, 1, h, w),
                   target_cameras=torch.zeros(1, 6, 13))
    keys = ["all", "no_hair", "body"]
    rows = []
    for level, key in enumerate(keys):
        row = {k: "a"*64 for k in NATIVE_SHARED_FIELDS + NATIVE_LEVEL_FIELDS}
        row.update(schema=SCHEMA, stage=STAGE, admission_status=AUTHORITY, split="TRAIN",
                   factory_render_contract_schema=FACTORY_SCHEMA,
                   factory_semantic_policy=policy,
                   semantic_policy_sha256=semantic_policy_digest(policy),
                   factory_keep_roles=policy["keep_roles"][level],
                   factory_role_presence={k: "PRESENT_IN_SOURCE" for k in policy["roles"]},
                   semantic_level=level, source_render_qualification_key=key,
                   factory_layer_bank_member_keys=keys, canonical_reference_count=1,
                   canonical_reference_is_full_front=True, view_order=VIEWS,
                   canonical_input_policy=CANONICAL_INPUT_POLICY,canonical_crop_hw=[h,w],
                   canonical_pose_kind="A_POSE",canonical_pose_independently_replayed=True,
                   reference_profile_not_product_slr=True,
                   source_geometry_inventory_independently_reviewed=True,
                   source_face_role_assignment_independently_reviewed=True,
                   source_layer_selection_independently_audited=True,
                   source_appearance_independently_reviewed=True,
                   source_missing_geometry_synthesized_as_truth=False,
                   generated_model_prediction_as_teacher=False,
                   source_3d_renders_independently_audited=True,
                   factory_full_valid_rgb_normal_alpha=True,
                   factory_source_face_roles_complete=True)
        row.update({k+"_sha256": source_tensor_bytes_sha256_v2(v) for k, v in tensors.items()})
        row["factory_actor_truth_sha256"] = actor_truth_digest(row)
        rows.append(row)
    digest = native_bank_digest(rows)
    for row in rows:
        row["factory_layer_bank_sha256"] = digest
    return dict(zip(keys, rows)), tensors


def test_factory_native_bank_does_not_require_sdxl_controls_and_rejects_changed_bytes():
    registry, tensors = fixture_bank()
    result = qualify_native_stage_b_bank_v1(registry=registry, key="all", **tensors)
    assert result == registry["all"]["factory_layer_bank_sha256"]
    assert "plucker_controls_sha256" not in registry["all"]
    assert "time_ids_sha256" not in registry["all"]
    with pytest.raises(ValueError, match="TENSOR_DRIFT"):
        qualify_native_stage_b_bank_v1(registry=registry, key="all",
                                      **{**tensors, "rgb": tensors["rgb"]*.9})
    registry["body"]["view_order"] = VIEWS[::-1]
    with pytest.raises(ValueError, match="AUTHORITY_DRIFT"):
        qualify_native_stage_b_bank_v1(registry=registry, key="all", **tensors)


def test_reference_layer_bank_rejects_mixed_train_validation_even_if_resealed():
    registry,tensors=fixture_bank()
    registry["body"]["split"]="VAL"
    members=list(registry.values())
    digest=native_bank_digest(members)
    for row in members:
        row["factory_layer_bank_sha256"]=digest
    with pytest.raises(ValueError,match="BANK_AUTHORITY_DRIFT"):
        qualify_native_stage_b_bank_v1(registry=registry,key="all",**tensors)


def test_native_stage_b_canonical_crop_and_square_restore_are_explicit():
    from models.rss_vnext.realsas_native_stage_b_reference_v1 import stage_b_reference_hw_v1
    assert [stage_b_reference_hw_v1(r) for r in (512,768,1024)]==[(512,288),(768,432),(1024,576)]
    x=torch.zeros(1,3,16,4)
    cropped=stage_b_input_from_canonical_v1(x)
    assert cropped.shape==(1,3,1024,576)
    assert torch.all(cropped[...,0]==1)
    assert torch.all(cropped[...,288]==0)
    bank=restore_square_view_bank_v1(torch.zeros(1,6,3,16,8))
    assert bank.shape==(1,6,3,1024,1024)
    assert torch.all(bank[...,0]==1) and torch.all(bank[...,512]==0)
    with pytest.raises(ValueError,match="CANONICAL_FRONT_DOMAIN"):
        stage_b_input_from_canonical_v1(x+2)


def test_native_stage_b_source_crop_rejects_self_consistent_changed_crop():
    registry,tensors=fixture_bank()
    wrong=tensors["canonical_rgb"]*.9
    for row in registry.values():
        row["canonical_rgb_sha256"]=source_tensor_bytes_sha256_v2(wrong)
    digest=native_bank_digest(list(registry.values()))
    for row in registry.values():row["factory_layer_bank_sha256"]=digest
    with pytest.raises(ValueError,match="CANONICAL_CROP_REPLAY_DRIFT"):
        qualify_native_stage_b_bank_v1(registry=registry,key="all",**{**tensors,"canonical_rgb":wrong})


@pytest.mark.parametrize("kind,weights",[
    ("epsilon",[1.,1.,.05/.95*5,0.]),
    ("v_prediction",[0.,.5,.25,0.]),
])
def test_native_b_min_snr_matches_prediction_target_and_terminal_limits(kind,weights):
    from models.rss_vnext.realsas_native_stage_b_trainer_v1 import stage_b_min_snr_loss_v1
    pred=torch.ones(4,1,requires_grad=True)
    alpha=torch.tensor([0.,.5,.95,1.])
    result=stage_b_min_snr_loss_v1(pred,torch.zeros_like(pred),torch.arange(4),alpha,prediction_type=kind)
    expected=torch.tensor(weights)
    torch.testing.assert_close(result,expected.mean())
    result.backward()
    torch.testing.assert_close(pred.grad[:,0],expected/2)


def test_native_face_bank_decouples_anatomy_and_layer_membership():
    from models.rss_vnext.factory_reference_layer_bank_v1 import (
        native_face_policy_v1, build_native_face_selection_v1,
        verify_native_face_selection_v1,
    )
    faces = [(0,1,2),(3,4,5),(6,7,8)]
    # Body and natural wing can share anatomy role, but not render membership.
    membership = [2,0,1]
    selected, receipt = build_native_face_selection_v1(
        faces=faces,max_level=membership,level_reviewed=[True]*3)
    assert selected == ((0,1,2),(0,2),(0,))
    assert verify_native_face_selection_v1(receipt,faces=faces,max_level=membership,
        level_reviewed=[True]*3) == selected
    with pytest.raises(ValueError,match="REPLAY_DRIFT"):
        verify_native_face_selection_v1(receipt,faces=faces[::-1],max_level=membership,
            level_reviewed=[True]*3)
    registry,tensors=fixture_bank()
    policy=native_face_policy_v1()
    for row in registry.values():
        row.update(factory_semantic_policy=policy,semantic_policy_sha256=semantic_policy_digest(policy),
            factory_native_face_selection=receipt,
            source_native_face_membership_independently_reviewed=True,
            factory_role_presence={r:"UNKNOWN" for r in policy["roles"]},
            factory_source_face_roles_complete=False,
            source_selected_faces_sha256=receipt["selected_sha256"][row["semantic_level"]])
        row.pop("factory_keep_roles")
        row["factory_actor_truth_sha256"]=actor_truth_digest(row)
    digest=native_bank_digest(list(registry.values()))
    for row in registry.values(): row["factory_layer_bank_sha256"]=digest
    assert qualify_native_stage_b_bank_v1(registry=registry,key="all",**tensors)==digest
    registry["body"]["source_selected_faces_sha256"]="b"*64
    with pytest.raises(ValueError,match="NATIVE_FACE_LAYER_SELECTION_HOLD"):
        qualify_native_stage_b_bank_v1(registry=registry,key="all",**tensors)


def test_native_face_membership_equal_levels_unknown_and_missing_core():
    from models.rss_vnext.factory_reference_layer_bank_v1 import (
        build_native_face_selection_v1,native_face_selection_digest_v1,
    )
    faces=[(0,1,2),(3,4,5)]
    _, equal=build_native_face_selection_v1(faces=faces,max_level=[2,2],level_reviewed=[True]*3)
    assert equal["level_valid"]==[True]*3
    assert len(set(equal["selected_sha256"]))==1
    native_face_selection_digest_v1(equal)
    _, unknown=build_native_face_selection_v1(faces=faces,max_level=[2,-1],level_reviewed=[True]*3)
    assert unknown["level_valid"]==[True,False,False]
    native_face_selection_digest_v1(unknown)
    _, missing=build_native_face_selection_v1(faces=faces,max_level=[2,1],level_reviewed=[True,True,False])
    assert missing["level_valid"]==[True,True,False]
    native_face_selection_digest_v1(missing)
    with pytest.raises(ValueError,match="RECEIPT_LEVELS"):
        native_face_selection_digest_v1({**missing,"level_valid":[True]*3})


def test_native_stage_b_valid_full_render_survives_withheld_core():
    from models.rss_vnext.factory_reference_layer_bank_v1 import (
        native_face_policy_v1, build_native_face_selection_v1,
    )
    from models.rss_vnext.realsas_native_stage_b_reference_v1 import WITHHELD_NATIVE_FACE_LEVEL
    _,receipt=build_native_face_selection_v1(
        faces=[(0,1,2),(3,4,5)],max_level=[1,-1],level_reviewed=[True,True,False])
    registry,tensors=fixture_bank()
    policy=native_face_policy_v1()
    for row in registry.values():
        level=row["semantic_level"]
        row.update(factory_semantic_policy=policy,semantic_policy_sha256=semantic_policy_digest(policy),
            factory_native_face_selection=receipt,
            source_native_face_membership_independently_reviewed=True,
            factory_role_presence={r:"UNKNOWN" for r in policy["roles"]},
            factory_source_face_roles_complete=False)
        row.pop("factory_keep_roles")
        if receipt["level_valid"][level]:
            row["source_selected_faces_sha256"]=receipt["selected_sha256"][level]
        else:
            for k in NATIVE_LEVEL_FIELDS: row.pop(k)
            row.pop("source_render_qualification_key")
            row.update(admission_status=WITHHELD_NATIVE_FACE_LEVEL,
                       factory_full_valid_rgb_normal_alpha=False,
                       source_3d_renders_independently_audited=False)
        row["factory_actor_truth_sha256"]=actor_truth_digest(row)
    def seal():
        d=native_bank_digest(list(registry.values()))
        for row in registry.values(): row["factory_layer_bank_sha256"]=d
        return d
    digest=seal()
    assert qualify_native_stage_b_bank_v1(registry=registry,key="all",**tensors)==digest
    with pytest.raises(ValueError,match="WITHHELD_SLOT_NOT_TRAINABLE"):
        qualify_native_stage_b_bank_v1(registry=registry,key="body",**tensors)
    registry["body"]["rgb_sha256"]="b"*64
    seal()
    with pytest.raises(ValueError,match="WITHHELD_SLOT_AUTHORITY_DRIFT"):
        qualify_native_stage_b_bank_v1(registry=registry,key="all",**tensors)



def test_native_bounds_receipt_and_stage_b_independent_level_authority():
    from models.rss_vnext.factory_reference_layer_bank_v1 import (
        build_native_face_selection_bounds_v2, verify_native_face_selection_bounds_v2,
        native_face_selection_digest_v1, native_face_policy_v1,
    )
    from models.rss_vnext.realsas_native_stage_b_reference_v1 import WITHHELD_NATIVE_FACE_LEVEL
    faces=[(0,1,2),(3,4,5),(6,7,8)]
    bounds=[[2,2],[0,0],[1,2]]
    selected,receipt=build_native_face_selection_bounds_v2(
        faces=faces,membership_bounds=bounds,level_reviewed=[True]*3)
    assert selected==((0,1,2),(0,2),(0,))
    assert receipt["level_valid"]==[True,True,False]
    assert receipt["level_unknown_counts"]==[0,0,1]
    assert verify_native_face_selection_bounds_v2(receipt,faces=faces,
        membership_bounds=bounds,level_reviewed=[True]*3)==selected
    native_face_selection_digest_v1(receipt)
    with pytest.raises(ValueError,match="REPLAY_DRIFT"):
        verify_native_face_selection_bounds_v2(receipt,faces=faces[::-1],
            membership_bounds=bounds,level_reviewed=[True]*3)
    with pytest.raises(ValueError,match="RECEIPT_LEVELS"):
        native_face_selection_digest_v1({**receipt,"level_valid":[True]*3})
    registry,tensors=fixture_bank();policy=native_face_policy_v1()
    for row in registry.values():
        level=row["semantic_level"]
        row.update(factory_semantic_policy=policy,semantic_policy_sha256=semantic_policy_digest(policy),
            factory_native_face_selection=receipt,
            source_native_face_membership_independently_reviewed=True,
            factory_role_presence={r:"UNKNOWN" for r in policy["roles"]},
            factory_source_face_roles_complete=False)
        row.pop("factory_keep_roles")
        if receipt["level_valid"][level]:
            row["source_selected_faces_sha256"]=receipt["selected_sha256"][level]
        else:
            for k in NATIVE_LEVEL_FIELDS: row.pop(k)
            row.pop("source_render_qualification_key")
            row.update(admission_status=WITHHELD_NATIVE_FACE_LEVEL,
                       factory_full_valid_rgb_normal_alpha=False,
                       source_3d_renders_independently_audited=False)
        row["factory_actor_truth_sha256"]=actor_truth_digest(row)
    digest=native_bank_digest(list(registry.values()))
    for row in registry.values(): row["factory_layer_bank_sha256"]=digest
    assert qualify_native_stage_b_bank_v1(registry=registry,key="no_hair",**tensors)==digest
    with pytest.raises(ValueError,match="WITHHELD_SLOT_NOT_TRAINABLE"):
        qualify_native_stage_b_bank_v1(registry=registry,key="body",**tensors)


def test_membership_only_stage_b_does_not_require_physical_role_truth():
    from models.rss_vnext.factory_reference_layer_bank_v1 import (
        native_membership_only_policy_v2,membership_only_role_record_sha256_v2,
        build_native_face_selection_bounds_v2,
    )
    from models.rss_vnext.realsas_native_stage_b_reference_v1 import WITHHELD_NATIVE_FACE_LEVEL
    registry,tensors=fixture_bank();policy=native_membership_only_policy_v2()
    _,receipt=build_native_face_selection_bounds_v2(
        faces=[(0,1,2),(3,4,5),(6,7,8)],membership_bounds=[[2,2],[1,2],[0,0]],
        level_reviewed=[True]*3)
    for row in registry.values():
        level=row["semantic_level"]
        row.update(factory_semantic_policy=policy,semantic_policy_sha256=semantic_policy_digest(policy),
            factory_native_face_selection=receipt,face_role_assignment_sha256=membership_only_role_record_sha256_v2(),
            source_native_face_membership_independently_reviewed=True,
            source_face_role_assignment_independently_reviewed=False,
            factory_role_presence={},factory_source_face_roles_complete=False)
        row.pop("factory_keep_roles")
        if receipt["level_valid"][level]:
            row["source_selected_faces_sha256"]=receipt["selected_sha256"][level]
        else:
            for k in NATIVE_LEVEL_FIELDS:row.pop(k)
            row.pop("source_render_qualification_key")
            row.update(admission_status=WITHHELD_NATIVE_FACE_LEVEL,
                       factory_full_valid_rgb_normal_alpha=False,
                       source_3d_renders_independently_audited=False)
        row["factory_actor_truth_sha256"]=actor_truth_digest(row)
    digest=native_bank_digest(list(registry.values()))
    for row in registry.values():row["factory_layer_bank_sha256"]=digest
    assert qualify_native_stage_b_bank_v1(registry=registry,key="all",**tensors)==digest
    assert qualify_native_stage_b_bank_v1(registry=registry,key="no_hair",**tensors)==digest
    registry["body"]["source_face_role_assignment_independently_reviewed"]=True
    with pytest.raises(ValueError,match="MEMBERSHIP_ONLY_ROLE_AUTHORITY"):
        qualify_native_stage_b_bank_v1(registry=registry,key="all",**tensors)
