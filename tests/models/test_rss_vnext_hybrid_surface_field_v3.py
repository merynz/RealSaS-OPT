from dataclasses import replace
from types import SimpleNamespace
import hashlib
import pytest
import torch
from torch import nn
from models.rss_vnext.hybrid_surface_field_v3 import (
    HybridSurfaceFieldHeadsV3,HybridSurfaceTeacherV3,hybrid_field_objective_v3,
)


def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def teacher():
    q=torch.tensor([[[-.3,0.,0.],[.3,0.,0.],[.4,.1,0.]]])
    m=torch.ones(1,3,dtype=torch.bool)
    return HybridSurfaceTeacherV3(q,torch.tensor([[.1,.2,.03]]),m,
        torch.tensor([[-.1,.2,.3]]),m,torch.tensor([[.4,.5,.03]]),m,
        torch.tensor([[1,1]]),True,"field")


def test_hybrid_scope_masks_and_distance_union():
    t=teacher();t.validate()
    with pytest.raises(ValueError,match="UNION_TARGET_CONTRADICTION"):
        replace(t,global_udf=t.global_udf+.1).validate()
    with pytest.raises(ValueError,match="BOTH_SIGNS_REQUIRED"):
        replace(t,closed_sdf=t.closed_sdf.abs()).validate()
    with pytest.raises(ValueError,match="SCOPE_MASK_CONFLICT"):
        replace(t,scope_presence=torch.tensor([[0,1]])).validate()
    # Unknown isn't a negative existence target.
    replace(t,closed_mask=torch.zeros_like(t.closed_mask),
            scope_presence=torch.tensor([[-1,1]]),partition_complete=False).validate()


def test_receipt_bound_field_bootstrap_gradients():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg=SimpleNamespace(hybrid_scoped_fields_v3=True)
            self.local=nn.Linear(3,8)
            self.sdf=nn.Linear(8,1)
            self.udf=nn.Linear(8,1)
            self.hybrid_fields_v3=HybridSurfaceFieldHeadsV3(8)
        def query_hybrid_surface_fields_v3(self,state,q):
            h=self.local(q)+state.scene_triplanes.mean()
            scene_h=self.local(torch.zeros(1,8,3))+state.scene_triplanes.mean()
            return self.hybrid_fields_v3({"H":h,"field":self.sdf(h).squeeze(-1)},self.udf,scene_h)
    model=Model();t=teacher()
    scene=torch.ones(1,3,2,2,2,requires_grad=True)
    rgba=torch.zeros(1,2,4,2,2)
    state=SimpleNamespace(scene_triplanes=scene,scene_conditioning_authority="GENERATED_SIX_VIEW_SHARED_SCENE",
        camera_features=None,generated_view_count=6,generating_checkpoint_sha256="gen",observed_rgba=rgba)
    receipt=dict(schema="RealSaS.RSSvNext.HybridSurfaceTeacher.v3",
        admission_status="QUALIFIED_HYBRID_SCOPED_NATIVE_FIELDS",
        dataset_manifest_sha256="manifest",source_asset_sha256="asset",source_qualification_key="qualification",
        source_binding_sha256="binding",generation_checkpoint_sha256="gen",observed_rgba_sha256=digest(rgba),
        original_camera_sha256=None,coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",
        partition_complete=True,source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,exact_distance_independently_verified=True,
        closed_solid_independently_verified=True,scope_presence_independently_verified=True,
        source_geometry_as_encoder_input=False,native_component_ids_as_model_inputs=False,
        generated_views_as_geometry_teacher=False,tensor_sha256={k:digest(v) for k,v in t.tensor_fields().items()})
    args=dict(model=model,state=state,teacher=t,registry={"field":receipt},
              source_asset_sha256="asset",source_qualification_key="qualification",manifest_sha256="manifest",
              source_binding_sha256="binding",generation_checkpoint_sha256="gen",
              observed_rgba=rgba,camera_features=None,tensor_digest=digest)
    losses=hybrid_field_objective_v3(**args,chunk_size=2)
    expected=hybrid_field_objective_v3(**args,chunk_size=3)
    torch.testing.assert_close(losses["total"],expected["total"])
    losses["total"].backward()
    for module in (model.local,model.sdf,model.udf,model.hybrid_fields_v3.complement,model.hybrid_fields_v3.presence):
        assert module.weight.grad is not None and torch.isfinite(module.weight.grad).all()
    assert scene.grad is not None
    args["teacher"]=replace(t,query_xyz=t.query_xyz.flip(1))
    with pytest.raises(ValueError,match="RECEIPT_DRIFT"):
        hybrid_field_objective_v3(**args)
    args["teacher"]=t
    state.generating_checkpoint_sha256="other"
    with pytest.raises(ValueError,match="BOOTSTRAP_STATE"):
        hybrid_field_objective_v3(**args)

def test_global_only_teacher_does_not_fabricate_closed_or_open_scope():
    t=teacher()
    u=HybridSurfaceTeacherV3.global_only_v4(t.query_xyz,t.global_udf,t.global_mask,admission_key="unknown")
    assert u.scope_presence.tolist()==[[-1,-1]]
    assert not u.closed_mask.any() and not u.complement_mask.any()
    assert not u.partition_complete
    assert torch.equal(u.global_udf,t.global_udf)
