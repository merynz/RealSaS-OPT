"""Global source UDF supervision on the existing product same-H head.
No source component labels, count, SDF sign, or neural architecture additions.
The receipt is independently supplied; this consumer never mints it.
"""
from collections.abc import Mapping
import torch
from torch.nn import functional as F

def product_global_udf_objective_v2(*,state,batch,teacher,registry,manifest_sha256,tensor_digest):
    target,mask,key=batch.source_udf_target,batch.source_udf_mask,batch.source_field_admission_key
    if target is None or mask is None or not key:
        raise ValueError("PRODUCT_GLOBAL_UDF_TEACHER_REQUIRED")
    pred=state.geometry["unsigned_distance"]
    if (not isinstance(target,torch.Tensor) or not isinstance(mask,torch.Tensor)
        or target.shape!=pred.shape or mask.shape!=pred.shape or not target.is_floating_point()
        or mask.dtype!=torch.bool or target.device!=pred.device or mask.device!=pred.device
        or target.requires_grad or not mask.any() or not torch.isfinite(target).all()
        or (target[mask]<0).any()):
        raise ValueError("PRODUCT_GLOBAL_UDF_TENSOR")
    expected=dict(
        schema="RealSaS.RSSvNext.GlobalNativeUDF.v2",
        admission_status="QUALIFIED_SOURCE_QUERY_DISTANCE_FIELDS",
        dataset_manifest_sha256=manifest_sha256,
        source_qualification_key=batch.source_qualification_key,
        source_asset_sha256=teacher.source_asset_sha256,
        observed_rgba_sha256=tensor_digest(batch.rgba),
        original_camera_sha256=tensor_digest(batch.camera_features),
        source_binding_sha256=batch.product_source_binding_sha256,
        generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
        query_xyz_sha256=tensor_digest(state.query_xyz),
        udf_target_sha256=tensor_digest(target),
        udf_mask_sha256=tensor_digest(mask),
        source_coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",
        teacher_semantics="SOURCE_UDF_AND_OPTIONAL_NEGATIVE_INSIDE_SIGN",
        signed_domain="OPEN_OR_UNKNOWN_UNSIGNED_ONLY",
        complete_selected_face_inventory=True,
        source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,
        exact_triangle_distance_independently_verified=True,
        generated_views_as_geometry_teacher=False,
        source_component_ids_as_model_inputs=False,
        inside_target_sha256=None,inside_mask_sha256=None,
        sdf_target_sha256=None,sdf_mask_sha256=None,
    )
    row=registry.get(key)
    if not isinstance(row,Mapping) or any(k not in row or row[k]!=v for k,v in expected.items()):
        raise ValueError("PRODUCT_GLOBAL_UDF_RECEIPT_DRIFT")
    return F.smooth_l1_loss(pred[mask],target[mask].to(pred.dtype)),int(mask.sum())
