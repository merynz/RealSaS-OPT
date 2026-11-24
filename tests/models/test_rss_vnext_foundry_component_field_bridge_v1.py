import pytest
import torch
from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1,tensor_sha256_v1
from models.rss_vnext.foundry_component_field_bridge_v1 import (
    INVENTORY_SCHEMA,measure_foundry_component_field_v1,
)

def test_common_query_closed_and_open_distinct_fields():
    pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    v=torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.],[0.,0.,.5],
                    [-.6,0.,0.],[-.3,0.,0.],[-.6,.3,0.]])
    f=torch.tensor([[0,2,1],[0,1,3],[0,3,2],[1,2,3],[4,5,6]])
    ids=torch.tensor([7,7,7,7,19])
    w=NativeFaceLayerSamplesV1(v,f,torch.zeros(5,dtype=torch.long),ids,
        torch.arange(5),torch.full((5,3),1/3),"a"*64,"b"*64)
    r=dict(schema=INVENTORY_SCHEMA,
        admission_status="QUALIFIED_COMPLETE_NATIVE_INDEXED_COMPONENT_INVENTORY",
        source_asset_sha256=w.source_asset_sha256,
        native_face_witness_sha256=w.receipt_sha256(),
        native_component_ids_sha256=tensor_sha256_v1(ids.unique(sorted=True)),
        independently_complete_inventory=True,source_rights_independently_verified=True,
        canonical_frame="RSS_CANONICAL_NORMALIZED_MINUS_ONE_TO_ONE",
        source_geometry_independently_verified=True)
    a=measure_foundry_component_field_v1(w,trusted_complete_inventory_receipt=r,
                                         source_qualification_key="fixture",seed=11)
    t=a.teacher
    assert t.source_component_native_ids.tolist()==[7,19]
    assert t.source_component_open_kind.tolist()==[0,1]
    assert t.source_component_udf.shape==(2,len(t.original_query_xyz))
    assert not t.source_component_sdf_mask[1].any()
    assert (t.source_component_sdf[0,t.source_component_sdf_mask[0]]<0).any()
    assert (t.source_component_sdf[0,t.source_component_sdf_mask[0]]>0).any()
    with pytest.raises(ValueError,match="INDEPENDENT_INVENTORY_REQUIRED"):
        measure_foundry_component_field_v1(w,trusted_complete_inventory_receipt={**r,
            "independently_complete_inventory":False},source_qualification_key="fixture")


def test_registry_merge_preserves_distinct_rows_and_rejects_collision():
    from models.rss_vnext.foundry_component_field_bridge_v1 import merge_foundry_e_registry_fragments_v1
    a={"trusted_axis_teacher_registry":{"a":{"source_asset_sha256":"a"*64,"nested":{"x":[1,2]}}}}
    b={"trusted_axis_teacher_registry":{"b":{"source_asset_sha256":"b"*64}}}
    result=merge_foundry_e_registry_fragments_v1(a,b,a)
    assert set(result["trusted_axis_teacher_registry"])=={"a","b"}
    a["trusted_axis_teacher_registry"]["a"]["nested"]["x"].append(3)
    assert result["trusted_axis_teacher_registry"]["a"]["nested"]["x"]==[1,2]
    with pytest.raises(ValueError,match="REGISTRY_COLLISION:trusted_axis_teacher_registry:a"):
        merge_foundry_e_registry_fragments_v1(result,a)


def test_typed_device_transfer_keeps_nested_receipt_bytes_and_extractor():
    from models.rss_vnext.foundry_component_field_bridge_v1 import move_foundry_e_batch_to_device_v1
    from models.rss_vnext.training_engine import RSSvNextStructuralTrainingBatch
    from models.rss_vnext.training_seeded_tessa_v1 import SeededTESSASourceTeacherV1
    xyz=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    ids=torch.tensor([7,7,7],dtype=torch.long)
    mask=torch.ones(3,dtype=torch.bool)
    teacher=SeededTESSASourceTeacherV1("a"*64,"source",xyz,xyz,mask,
        torch.ones(3),mask,source_component_ids=ids)
    extractor=object()
    batch=RSSvNextStructuralTrainingBatch(torch.zeros(1,2,4,8,8),torch.zeros(1,2,13),
        seeded_tessa_source_teacher=teacher,flexicubes_extractor=extractor,
        flexicubes_reference_surface_xyz=xyz[None])
    moved=move_foundry_e_batch_to_device_v1(batch,"cpu")
    assert moved.flexicubes_extractor is extractor
    assert moved.seeded_tessa_source_teacher.source_point_mask.dtype==torch.bool
    assert moved.seeded_tessa_source_teacher.source_component_ids.dtype==torch.long
    for name,v in teacher.tensor_fields().items():
        assert tensor_sha256_v1(v)==tensor_sha256_v1(moved.seeded_tessa_source_teacher.tensor_fields()[name])
    batch.rgba.requires_grad_(True)
    with pytest.raises(ValueError,match="BATCH_TENSOR_DOMAIN:rgba"):
        move_foundry_e_batch_to_device_v1(batch,"cpu")
