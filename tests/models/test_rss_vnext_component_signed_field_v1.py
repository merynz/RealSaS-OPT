from dataclasses import replace
import pytest
import torch
from models.rss_vnext.component_conditioned_udf_v1 import (
    RSSvNextComponentConditionedUDFV1,source_native_component_udf_objective_v1,
    KIND_CLOSED,TRAIN_SCHEMA,SourceNativeComponentUDFFitV1,
)
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1

def test_component_signed_field_is_independent_and_gradient_live():
    torch.manual_seed(7)
    head=RSSvNextComponentConditionedUDFV1(16,signed_enabled=True)
    h=torch.randn(1,3,16,requires_grad=True)
    slots=torch.randn(1,2,16,requires_grad=True)
    q=torch.tensor([[0.,0.,0.],[.1,0.,0.],[.2,0.,0.]])
    sdf=torch.tensor([[-.1,.1,.2],[.2,-.1,.1]])
    teacher=SourceNativeComponentUDFFitV1(
        "a"*64,"source",q,sdf.abs(),torch.ones_like(sdf,dtype=torch.bool),
        torch.tensor([KIND_CLOSED,KIND_CLOSED]),"b"*64,True,
        source_component_sdf=sdf,source_component_sdf_mask=torch.ones_like(sdf,dtype=torch.bool),
    )
    receipt=dict(schema=TRAIN_SCHEMA,admission_status="QUALIFIED_NATIVE_COMPONENT_UDF_AND_OPENNESS",
        source_asset_sha256=teacher.source_asset_sha256,
        native_component_inventory_sha256=teacher.native_component_inventory_sha256,
        independently_complete_inventory=True,source_rights_independently_verified=True,
        generated_views_as_geometry_teacher=False,student_slot_ids_as_source_truth=False,
        component_signed_distance_scope="INDEPENDENT_CLOSED_COMPONENT_NEGATIVE_INSIDE")
    for k in ("original_query_xyz","source_component_udf","source_component_mask",
              "source_component_open_kind","source_component_sdf","source_component_sdf_mask"):
        receipt[k+"_sha256"]=tensor_sha256_v1(getattr(teacher,k))
    pred=torch.stack([head.query_signed_slot(h,slots,slot_index=i) for i in range(2)],-1)
    result=source_native_component_udf_objective_v1(
        predicted_distances=head.query_all(h,slots),
        predicted_kind_logits=head.topology_kind_logits(slots),
        predicted_signed_distances=pred,teacher=teacher,
        trusted_source_registry={"source":receipt},source_query_xyz=q)
    assert result["signed_field"].isfinite()
    result["total"].backward()
    assert head.signed_distance[-1].weight.grad.abs().sum()>0
    assert h.grad.abs().sum()>0 and slots.grad.abs().sum()>0
    with pytest.raises(ValueError,match="SIGNED_TEACHER_DOMAIN"):
        replace(teacher,source_component_open_kind=torch.tensor([0,1])).validate()
    with pytest.raises(ValueError,match="BOTH_SIGNS_REQUIRED"):
        replace(teacher,source_component_sdf=sdf.abs()).validate()
