from types import SimpleNamespace
import hashlib
import torch
from torch import nn
import pytest
from models.rss_vnext.product_global_udf_supervision_v3 import product_global_udf_objective_v3


def digest(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def test_loss_uses_exact_native_queries_not_grid_or_component_slots():
    class IRIS(nn.Module):
        def __init__(self):
            super().__init__();self.local=nn.Linear(3,4)
        def query(self,scene,q):
            return {"H":self.local(q)+scene.mean()}
    model=nn.Module();model.iris=IRIS();model.udf=nn.Linear(4,1)
    scene=torch.ones(1,3,2,2,2,requires_grad=True)
    state=SimpleNamespace(scene_triplanes=scene,query_xyz=torch.zeros(1,8,3))
    q=torch.tensor([[[-.2,.1,.3],[.5,.7,-.9],[0.,0.,0.]]])
    target=torch.tensor([[.02,.07,.1]])
    mask=torch.tensor([[True,True,False]])
    b=SimpleNamespace(source_udf_query_xyz=q,source_udf_target=target,source_udf_mask=mask,
        source_field_admission_key="field",source_qualification_key="asset",rgba=torch.zeros(1,2,4,2,2),
        camera_features=torch.zeros(1,2,3),product_source_binding_sha256="binding",
        product_generation_checkpoint_sha256="generation")
    t=SimpleNamespace(source_asset_sha256="source")
    r=dict(schema="RealSaS.RSSvNext.GlobalNativeUDF.v3",
        admission_status="QUALIFIED_SOURCE_QUERY_DISTANCE_FIELDS",dataset_manifest_sha256="manifest",
        source_qualification_key="asset",source_asset_sha256="source",observed_rgba_sha256=digest(b.rgba),
        original_camera_sha256=digest(b.camera_features),source_binding_sha256="binding",
        generation_checkpoint_sha256="generation",query_xyz_sha256=digest(q),
        udf_target_sha256=digest(target),udf_mask_sha256=digest(mask),
        source_coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",
        teacher_semantics="GLOBAL_SELECTED_TRIANGLE_UNION_UDF_ONLY",signed_domain="OPEN_OR_UNKNOWN_UNSIGNED_ONLY",
        complete_selected_face_inventory=True,source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,exact_triangle_distance_independently_verified=True,
        generated_views_as_geometry_teacher=False,source_component_ids_as_model_inputs=False,
        source_query_xyz_as_encoder_input=False,inside_target_sha256=None,inside_mask_sha256=None,
        sdf_target_sha256=None,sdf_mask_sha256=None)
    kw=dict(model=model,state=state,batch=b,teacher=t,registry={"field":r},
            manifest_sha256="manifest",tensor_digest=digest)
    loss,n=product_global_udf_objective_v3(**kw)
    pred=torch.nn.functional.softplus(model.udf(model.iris.query(scene,q)["H"])).squeeze(-1)
    torch.testing.assert_close(loss,torch.nn.functional.smooth_l1_loss(pred[mask],target[mask]))
    assert n==2
    loss.backward()
    assert model.udf.weight.grad is not None and model.iris.local.weight.grad is not None and scene.grad is not None
    b.source_udf_query_xyz=q.flip(1)
    with pytest.raises(ValueError,match="RECEIPT_DRIFT"):
        product_global_udf_objective_v3(**kw)
    b.source_udf_query_xyz=q
    b.source_signed_sdf_target=target
    with pytest.raises(ValueError,match="LOCAL_SIGN_FORBIDDEN"):
        product_global_udf_objective_v3(**kw)
