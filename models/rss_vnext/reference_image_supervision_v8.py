"""Stage A/B image truth is not native ray/address truth.

This scope permits exact reviewed RGB/normal/alpha image targets without
inventing per-pixel depth, semantic class or a single native surface owner.
It is deliberately NOT a Shared H/ray authority. No registry row is minted.
"""
from collections.abc import Mapping
from .factory_reference_layer_bank_v1 import digest_json, LEVEL_FIELDS
from .reference_framing_policy_v8 import SQUARE_INPUT_POLICY

IMAGE_SCOPE = "STAGE_AB_IMAGE_ONLY_V8"
SCOPE_FIELD = "factory_image_supervision_scope"
CAMERA_POLICY = "PHYSICAL_RENDER_ORIGIN_SCREEN_RIGHT_UP_INWARD_HALF_EXTENT_V8"
RAY_LEVEL_FIELDS = ("source_layer_depth_sha256","source_layer_semantic_sha256",
                    "source_layer_pixel_owner_sha256")
IMAGE_LEVEL_FIELDS = tuple(k for k in LEVEL_FIELDS if k not in RAY_LEVEL_FIELDS)
REVIEW_SCHEMA = "BUSTED.NativeReferenceImageSupervisionReview.v8"

def _pin(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)

def image_only_scope_v8(row):
    scope=row.get(SCOPE_FIELD)
    if scope is None:
        return False
    if (scope!=IMAGE_SCOPE or row.get("canonical_input_policy")!=SQUARE_INPUT_POLICY
            or row.get("pose_policy")!="SOURCE_NATIVE_REFERENCE_V1"
            or any(k in row for k in RAY_LEVEL_FIELDS+("factory_render_pass_archive_sha256",
                "factory_render_measurement_sha256"))
            or any(row.get(k,False) is not False for k in (
                "source_pixel_owner_independently_qualified","source_transmittance_qualified",
                "source_depth_independently_qualified"))):
        raise ValueError("FACTORY_AB_IMAGE_SCOPE_DRIFT")
    return True

def require_image_supervision_review_v8(row,registry,*,stage):
    if stage not in ("A","B") or not image_only_scope_v8(row):
        raise ValueError("FACTORY_AB_IMAGE_SCOPE_REQUIRED")
    key=row.get("factory_image_supervision_review_sha256")
    review=registry.get("factory_ab_image_review:"+str(key))
    shared=("dataset_manifest_sha256","source_asset_sha256","canonical_pose_program_sha256",
            "canonical_pose_state_sha256","factory_base_render_recipe_sha256","factory_render_receipt_sha256",
            "native_rig_binding_sha256","native_source_receipt_sha256","canonical_state_sha256")
    expected=dict(schema=REVIEW_SCHEMA,stage=stage,scope=IMAGE_SCOPE,
        **{k:row.get(k) for k in shared},
        original_or_reference_rgb_independently_reviewed=True,
        pixel_integrated_alpha_independently_reviewed=True,
        native_ray_address_supervision_claimed=False)
    evidence=["rgb_evidence_sha256","alpha_evidence_sha256"]
    if stage=="A":
        for k in ("source_pose_state_sha256","source_rgba_file_sha256","source_render_recipe_sha256",
                  "source_valid_file_sha256","canonical_valid_file_sha256","canonical_render_recipe_sha256",
                  "source_rgba_sha256","target_canonical_rgba_sha256","source_valid_sha256","target_valid_sha256"):
            expected[k]=row.get(k)
        expected["source_and_reference_same_actor_independently_reviewed"]=True
        evidence.append("original_source_replay_evidence_sha256")
    else:
        for k in ("factory_image_measurement_sha256","target_cameras_sha256",
                  "source_layer_render_recipe_sha256","source_selected_faces_sha256",
                  "canonical_front_rgb_sha256","canonical_rgb_sha256","native_image_preprocess_sha256",
                  "rgb_sha256","normal_encoded_rgb_sha256","alpha_sha256","valid_sha256"):
            expected[k]=row.get(k)
        expected.update(normal_policy_independently_reviewed=True,physical_camera_independently_reviewed=True,
                        physical_camera_policy=CAMERA_POLICY)
        if row.get("factory_physical_camera_policy")!=CAMERA_POLICY:
            raise ValueError("FACTORY_AB_IMAGE_CAMERA_POLICY")
        evidence.extend(("normal_evidence_sha256","camera_evidence_sha256"))
    if (not _pin(key) or not isinstance(review,Mapping)
            or set(review)!=set(expected)|set(evidence)
            or any(review.get(k)!=v for k,v in expected.items())
            or any(not _pin(v) for k,v in expected.items() if k.endswith("_sha256"))
            or any(not _pin(review.get(k)) for k in evidence)
            or digest_json(dict(review))!=key):
        raise ValueError("FACTORY_AB_IMAGE_INDEPENDENT_REVIEW_HOLD")
    return key
