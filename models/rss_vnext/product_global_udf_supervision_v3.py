"""Arbitrary source queries on existing same-H global UDF, no component slots.

Source XYZ selects *loss evaluation* addresses, never scene encoder inputs.
Signed local evidence is not consumed by this global unsigned objective.
"""
from collections.abc import Mapping
import torch
from torch.nn import functional as F

def product_global_udf_objective_v3(*,model,state,batch,teacher,registry,manifest_sha256,tensor_digest):
    q=batch.source_udf_query_xyz
    target,mask,key=batch.source_udf_target,batch.source_udf_mask,batch.source_field_admission_key
    scene=state.scene_triplanes
    if (not isinstance(q,torch.Tensor) or q.ndim!=3 or q.shape[0]!=scene.shape[0]
        or q.shape[0]!=1 or q.shape[1]==0 or q.shape[-1]!=3
        or q.device!=scene.device or q.dtype!=scene.dtype or q.requires_grad
        or not torch.isfinite(q).all() or (q.abs()>1).any()
        or not isinstance(target,torch.Tensor) or not isinstance(mask,torch.Tensor)
        or target.shape!=q.shape[:2] or mask.shape!=target.shape
        or target.dtype!=q.dtype or target.device!=q.device or target.requires_grad
        or mask.dtype!=torch.bool or mask.device!=q.device or not mask.any()
        or not torch.isfinite(target).all() or (target[mask]<0).any() or not key):
        raise ValueError("PRODUCT_NATIVE_UDF_QUERY_DOMAIN_V3")
    if any(getattr(batch,n,None) is not None for n in ("source_signed_sdf_target",
        "source_signed_sdf_mask","source_inside_sign_target","source_inside_sign_mask")):
        raise ValueError("PRODUCT_NATIVE_UDF_LOCAL_SIGN_FORBIDDEN_V3")
    expected=dict(
        schema="RealSaS.RSSvNext.GlobalNativeUDF.v3",
        admission_status="QUALIFIED_SOURCE_QUERY_DISTANCE_FIELDS",
        dataset_manifest_sha256=manifest_sha256,
        source_qualification_key=batch.source_qualification_key,
        source_asset_sha256=teacher.source_asset_sha256,
        observed_rgba_sha256=tensor_digest(batch.rgba),
        original_camera_sha256=tensor_digest(batch.camera_features),
        source_binding_sha256=batch.product_source_binding_sha256,
        generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
        query_xyz_sha256=tensor_digest(q),
        udf_target_sha256=tensor_digest(target),
        udf_mask_sha256=tensor_digest(mask),
        source_coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",
        teacher_semantics="GLOBAL_SELECTED_TRIANGLE_UNION_UDF_ONLY",
        signed_domain="OPEN_OR_UNKNOWN_UNSIGNED_ONLY",
        complete_selected_face_inventory=True,
        source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,
        exact_triangle_distance_independently_verified=True,
        generated_views_as_geometry_teacher=False,
        source_component_ids_as_model_inputs=False,
        source_query_xyz_as_encoder_input=False,
        inside_target_sha256=None,inside_mask_sha256=None,
        sdf_target_sha256=None,sdf_mask_sha256=None,
    )
    row=registry.get(key)
    if not isinstance(row,Mapping) or any(k not in row or row[k]!=v for k,v in expected.items()):
        raise ValueError("PRODUCT_NATIVE_UDF_QUERY_RECEIPT_DRIFT_V3")
    # Evaluate only admitted loss addresses. One unchanged student H(x).
    x=q[mask].reshape(1,-1,3)
    expected_d=target[mask]
    total=scene.new_zeros(())
    for i in range(0,x.shape[1],4096):
        h=model.iris.query(scene,x[:,i:i+4096])["H"]
        pred=F.softplus(model.udf(h)).reshape(-1)
        y=expected_d[i:i+4096]
        if pred.shape!=y.shape or not torch.isfinite(pred).all():
            raise ValueError("PRODUCT_NATIVE_UDF_QUERY_PREDICTION_V3")
        total=total+F.smooth_l1_loss(pred,y,reduction="sum")
    return total/expected_d.numel(),int(expected_d.numel())
