import hashlib
import json
import pytest
from models.rss_vnext.reference_pose_policy_v8 import (
    LEGACY_REFERENCE_POLICY, NATIVE_REFERENCE_POLICY, reference_row_policy_v8,
    reference_registry_policy_v8, require_checkpoint_reference_policy_v8)


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def native_fixture():
    asset,manifest,state,program="a"*64,"b"*64,"c"*64,"d"*64
    review=dict(schema="BUSTED.NativeReferenceSelection.v8",source_asset_sha256=asset,
        selection=dict(policy=NATIVE_REFERENCE_POLICY,state_kind="SOURCE_BIND_REST",
                       source_state_evidence_sha256="e"*64),
        reference_state_sha256=state,reference_program_sha256=program,
        anatomical_frame_sha256="f"*64,dataset_manifest_sha256=manifest,
        native_reference_independently_qualified=True,stable_actor_reference_independently_verified=True,
        source_state_kind_independently_verified=True)
    policy=dict(schema="BUSTED.ManifestReferencePosePolicy.v8",dataset_manifest_sha256=manifest,
        reference_pose_policy=NATIVE_REFERENCE_POLICY,neutral_eligibility_policy_sha256="2"*64,
        independent_manifest_reference_policy_review=True)
    eligible=dict(schema="BUSTED.NativeReferenceImageEligibility.v8",source_asset_sha256=asset,
        neutral_eligibility_policy_sha256=policy["neutral_eligibility_policy_sha256"],
        dataset_manifest_sha256=manifest,reference_program_sha256=program,reference_state_sha256=state,
        native_reference_selection_review_sha256=digest(review),
        visibility_independently_qualified=True,anatomy_independently_qualified=True,
        mechanics_independently_qualified=True,surface_quality_independently_qualified=True,
        **{k:"1"*64 for k in ("visibility_evidence_sha256","anatomy_evidence_sha256",
                             "mechanics_evidence_sha256","surface_quality_review_sha256")})
    row=dict(stage="A",split="TRAIN",source_asset_sha256=asset,dataset_manifest_sha256=manifest,
        pose_policy=NATIVE_REFERENCE_POLICY,canonical_pose_kind="SOURCE_BIND_REST",
        canonical_pose_program_sha256=program,canonical_pose_state_sha256=state,
        native_reference_selection_review_sha256=digest(review),
        native_reference_eligibility_review_sha256=digest(eligible))
    return row,{"factory_reference_pose_policy:"+manifest:policy,
                "factory_native_reference_selection:"+asset:review,
                "factory_native_reference_image_eligibility:"+asset:eligible,"source":row}


def test_native_reference_requires_both_independent_reviews():
    row,registry=native_fixture()
    assert reference_row_policy_v8(row,registry)==NATIVE_REFERENCE_POLICY
    with pytest.raises(ValueError,match="SELECTION_HOLD"):reference_row_policy_v8(row,{})
    registry.pop("factory_native_reference_image_eligibility:"+row["source_asset_sha256"])
    with pytest.raises(ValueError,match="ELIGIBILITY_HOLD"):reference_row_policy_v8(row,registry)


@pytest.mark.parametrize("key,value",[("canonical_pose_kind","A_POSE"),
    ("canonical_pose_state_sha256","9"*64),("canonical_pose_program_sha256","9"*64)])
def test_reference_identity_drift(key,value):
    row,registry=native_fixture()
    with pytest.raises(ValueError,match="SELECTION_DRIFT"):reference_row_policy_v8(dict(row,**{key:value}),registry)


def test_legacy_receipts_cannot_be_relabelled():
    assert reference_row_policy_v8({"canonical_pose_kind":"A_POSE"},{})==LEGACY_REFERENCE_POLICY
    row,registry=native_fixture();row["pose_policy"]=LEGACY_REFERENCE_POLICY
    with pytest.raises(ValueError,match="MANIFEST_POLICY_DRIFT"):reference_row_policy_v8(row,registry)
    registry.pop("factory_reference_pose_policy:"+row["dataset_manifest_sha256"])
    with pytest.raises(ValueError,match="LEGACY_DRIFT"):reference_row_policy_v8(row,registry)


def test_registry_rejects_mixed_pose_policies():
    row,registry=native_fixture();manifest=row["dataset_manifest_sha256"]
    assert reference_registry_policy_v8(registry,stage="A",manifest=manifest)==NATIVE_REFERENCE_POLICY
    registry["old"]=dict(stage="A",split="VAL",dataset_manifest_sha256=manifest,canonical_pose_kind="A_POSE")
    with pytest.raises(ValueError,match="MANIFEST_POLICY_DRIFT"):reference_registry_policy_v8(registry,stage="A",manifest=manifest)


def test_task_checkpoint_policy_is_explicit():
    assert require_checkpoint_reference_policy_v8({},LEGACY_REFERENCE_POLICY)==LEGACY_REFERENCE_POLICY
    with pytest.raises(ValueError,match="CHECKPOINT_POLICY_DRIFT"):require_checkpoint_reference_policy_v8({},NATIVE_REFERENCE_POLICY)
    with pytest.raises(ValueError,match="CHECKPOINT_POLICY_DRIFT"):require_checkpoint_reference_policy_v8(
        {"reference_pose_policy":NATIVE_REFERENCE_POLICY},LEGACY_REFERENCE_POLICY)


def test_ab_export_pair_never_mixes_reference_policies():
    from models.rss_vnext.reference_pose_policy_v8 import require_reference_export_pair_v8
    a={"reference_pose_policy":NATIVE_REFERENCE_POLICY}
    assert require_reference_export_pair_v8(a,a)==NATIVE_REFERENCE_POLICY
    with pytest.raises(ValueError,match="EXPORT_PAIR_DRIFT"):require_reference_export_pair_v8(a,{})


def test_generated_condition_identity_changes_with_reference_policy():
    from models.rss_vnext.realsas_scene_conditioning_v1 import native_single_generation_binding_v1
    kw=dict(stage_a_checkpoint_sha256="a"*64,stage_b_checkpoint_sha256="b"*64,
            source_binding_sha256="c"*64,pose_program_sha256="d"*64)
    legacy=native_single_generation_binding_v1(**kw)
    assert legacy==native_single_generation_binding_v1(**kw,reference_pose_policy=LEGACY_REFERENCE_POLICY)
    assert legacy!=native_single_generation_binding_v1(**kw,reference_pose_policy=NATIVE_REFERENCE_POLICY)
    with pytest.raises(ValueError,match="POLICY_DOMAIN"):
        native_single_generation_binding_v1(**kw,reference_pose_policy="A_POSE")


def test_manifest_policy_does_not_default_to_native_or_mix_legacy():
    from models.rss_vnext.reference_pose_policy_v8 import require_manifest_reference_policy_v8
    row,registry=native_fixture();manifest=row["dataset_manifest_sha256"]
    key="factory_reference_pose_policy:"+manifest
    assert require_manifest_reference_policy_v8(registry,manifest)==NATIVE_REFERENCE_POLICY
    with pytest.raises(ValueError,match="MANIFEST_POLICY_DRIFT"):
        reference_row_policy_v8(dict(canonical_pose_kind="A_POSE",dataset_manifest_sha256=manifest),registry)
    registry.pop(key)
    assert require_manifest_reference_policy_v8(registry,manifest)==LEGACY_REFERENCE_POLICY
    with pytest.raises(ValueError,match="MANIFEST_POLICY_DRIFT"):
        reference_row_policy_v8(row,registry)


def test_actor_cannot_choose_individual_image_eligibility_policy():
    row,registry=native_fixture()
    k="factory_native_reference_image_eligibility:"+row["source_asset_sha256"]
    registry[k]["neutral_eligibility_policy_sha256"]="3"*64
    row["native_reference_eligibility_review_sha256"]=digest(registry[k])
    with pytest.raises(ValueError,match="IMAGE_ELIGIBILITY_HOLD"):
        reference_row_policy_v8(row,registry)


def test_strict_square_manifest_requires_actual_visual_review_for_native_bind():
    from models.rss_vnext.reference_framing_policy_v8 import SQUARE_INPUT_POLICY
    row,registry=native_fixture();asset=row["source_asset_sha256"];manifest=row["dataset_manifest_sha256"]
    row["canonical_input_policy"]=SQUARE_INPUT_POLICY
    with pytest.raises(ValueError,match="MANIFEST_FRAMING_DRIFT"):
        reference_row_policy_v8(row,registry)
    registry["factory_reference_pose_policy:"+manifest]["canonical_input_policy"]=SQUARE_INPUT_POLICY
    with pytest.raises(ValueError,match="VISUAL_INSPECTION_HOLD"):
        reference_row_policy_v8(row,registry)
    visual=dict(schema="BUSTED.NativeReferenceVisualReview.v8",dataset_manifest_sha256=manifest,
        source_asset_sha256=asset,reference_program_sha256=row["canonical_pose_program_sha256"],
        reference_state_sha256=row["canonical_pose_state_sha256"],
        native_reference_selection_review_sha256=row["native_reference_selection_review_sha256"],
        original_actor_visually_inspected=True,reference_actor_visually_inspected=True,
        source_import_and_actor_scope_visually_verified=True,original_visual_evidence_sha256="3"*64,
        reference_visual_evidence_sha256="4"*64,inspection_review_sha256="5"*64)
    registry["factory_native_reference_visual:"+asset]=visual
    row["native_reference_visual_review_sha256"]=digest(visual)
    with pytest.raises(ValueError,match="GLOBAL_ORIENTATION_HOLD"):
        reference_row_policy_v8(row,registry)
    from models.rss_vnext.reference_pose_policy_v8 import GLOBAL_ORIENTATION_POLICY_V8
    orientation=dict(schema="BUSTED.NativeReferenceOrientationReview.v8",
        policy=GLOBAL_ORIENTATION_POLICY_V8,dataset_manifest_sha256=manifest,
        source_asset_sha256=asset,reference_program_sha256=row["canonical_pose_program_sha256"],
        reference_state_sha256=row["canonical_pose_state_sha256"],
        native_reference_selection_review_sha256=row["native_reference_selection_review_sha256"],
        native_reference_visual_review_sha256=digest(visual),
        global_orientation_independently_verified=True,source_pose_preserved=True,
        nonroot_local_mechanics_preserved=True,reference_camera_basis_independently_verified=True,
        orientation_transport_evidence_sha256="6"*64,
        reference_geometry_evidence_sha256="7"*64,
        reference_camera_basis_evidence_sha256="8"*64,
        source_up=[0,1,0],source_front=[0,0,1],support_relation="AIRBORNE_OR_UNSUPPORTED")
    registry["factory_native_reference_orientation:"+asset]=orientation
    row["native_reference_orientation_review_sha256"]=digest(orientation)
    assert reference_row_policy_v8(row,registry)==NATIVE_REFERENCE_POLICY
    orientation["source_pose_preserved"]=False
    row["native_reference_orientation_review_sha256"]=digest(orientation)
    with pytest.raises(ValueError,match="GLOBAL_ORIENTATION_HOLD"):
        reference_row_policy_v8(row,registry)
    orientation["source_pose_preserved"]=True
    orientation["source_front"]=[0,1,0]
    row["native_reference_orientation_review_sha256"]=digest(orientation)
    with pytest.raises(ValueError,match="GLOBAL_ORIENTATION_BASIS_HOLD"):
        reference_row_policy_v8(row,registry)
    orientation["source_front"]=[0,0,1]
    row["native_reference_orientation_review_sha256"]=digest(orientation)
    visual["original_actor_visually_inspected"]=False
    with pytest.raises(ValueError,match="VISUAL_INSPECTION_HOLD"):
        reference_row_policy_v8(row,registry)

def test_a_b_checkpoint_exports_cannot_mix_framing():
    from models.rss_vnext.reference_pose_policy_v8 import require_reference_export_pair_v8
    from models.rss_vnext.reference_framing_policy_v8 import SQUARE_INPUT_POLICY
    a=dict(reference_pose_policy=NATIVE_REFERENCE_POLICY,canonical_input_policy=SQUARE_INPUT_POLICY)
    with pytest.raises(ValueError,match="FRAMING_DRIFT"):
        require_reference_export_pair_v8(a,dict(reference_pose_policy=NATIVE_REFERENCE_POLICY))
