import pytest
from models.rss_vnext.reference_image_supervision_v8 import (
    IMAGE_SCOPE,SCOPE_FIELD,REVIEW_SCHEMA,CAMERA_POLICY,RAY_LEVEL_FIELDS,
    image_only_scope_v8,require_image_supervision_review_v8)
from models.rss_vnext.reference_framing_policy_v8 import SQUARE_INPUT_POLICY
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json,verify_factory_layer_row_v1

def test_image_scope_cannot_claim_native_pixel_owner_or_enter_generic_ray_layer():
    r={SCOPE_FIELD:IMAGE_SCOPE,"canonical_input_policy":SQUARE_INPUT_POLICY,
       "pose_policy":"SOURCE_NATIVE_REFERENCE_V1"}
    assert image_only_scope_v8(r)
    with pytest.raises(ValueError,match="IMAGE_ONLY_NOT_RAY_AUTHORITY"):
        verify_factory_layer_row_v1(r)
    for k in RAY_LEVEL_FIELDS:
        with pytest.raises(ValueError,match="IMAGE_SCOPE_DRIFT"):
            image_only_scope_v8(dict(r,**{k:"a"*64}))
    with pytest.raises(ValueError,match="IMAGE_SCOPE_DRIFT"):
        image_only_scope_v8(dict(r,source_pixel_owner_independently_qualified=True))

def test_image_review_binds_exact_external_review_and_tensor_identity():
    fields=("dataset_manifest_sha256","source_asset_sha256","canonical_pose_program_sha256",
        "canonical_pose_state_sha256","factory_base_render_recipe_sha256","factory_render_receipt_sha256",
        "native_rig_binding_sha256","native_source_receipt_sha256","canonical_state_sha256",
        "canonical_front_rgb_sha256","canonical_rgb_sha256","native_image_preprocess_sha256",
        "factory_image_measurement_sha256","target_cameras_sha256","source_layer_render_recipe_sha256",
        "source_selected_faces_sha256","rgb_sha256","normal_encoded_rgb_sha256","alpha_sha256","valid_sha256")
    r={k:"a"*64 for k in fields}
    r.update({SCOPE_FIELD:IMAGE_SCOPE,"canonical_input_policy":SQUARE_INPUT_POLICY,
              "pose_policy":"SOURCE_NATIVE_REFERENCE_V1","factory_physical_camera_policy":CAMERA_POLICY})
    review=dict(schema=REVIEW_SCHEMA,stage="B",scope=IMAGE_SCOPE,**{k:r[k] for k in fields},
        original_or_reference_rgb_independently_reviewed=True,
        pixel_integrated_alpha_independently_reviewed=True,native_ray_address_supervision_claimed=False,
        normal_policy_independently_reviewed=True,physical_camera_independently_reviewed=True,
        physical_camera_policy=CAMERA_POLICY,rgb_evidence_sha256="b"*64,alpha_evidence_sha256="c"*64,
        normal_evidence_sha256="d"*64,camera_evidence_sha256="e"*64)
    pin=digest_json(review);r["factory_image_supervision_review_sha256"]=pin
    with pytest.raises(ValueError,match="INDEPENDENT_REVIEW_HOLD"):
        require_image_supervision_review_v8(r,{},stage="B")
    reg={"factory_ab_image_review:"+pin:review}
    assert require_image_supervision_review_v8(r,reg,stage="B")==pin
    for changed in ("rgb_sha256","normal_encoded_rgb_sha256","target_cameras_sha256","factory_image_measurement_sha256"):
        with pytest.raises(ValueError,match="INDEPENDENT_REVIEW_HOLD"):
            require_image_supervision_review_v8(dict(r,**{changed:"f"*64}),reg,stage="B")
