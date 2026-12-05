from hashlib import sha256
import numpy as np
import pytest
from tools.truth_foundry.native_structural_archive_v8 import (
    replay_structural_packet_v8,read_structural_packet_v8,
)


def fixture():
    x=np.array([[0,0,0],[1,0,0],[0,1,0]],dtype=np.float32)
    return dict(vertices=x,faces=np.array([[0,1,2]]),native_vertex_rows=np.array([11,30,10]),
        native_face_ids=np.array([42]),face_layer_ids=np.array([-1]),face_component_ids=np.array([7]),
        sample_face_ids=np.array([42]),sample_barycentric=np.array([[1.,0.,0.]],np.float32),
        sample_xyz=x[:1].copy(),slr_numeric_known=np.array([False]),sample_local_face_rows=np.array([0]),
        axis_native_nodes=np.array([8,3]),parent_joint_index=np.array([-1,0]),joint_xyz=np.zeros((2,3),np.float32),
        joint_rotation_candidate=np.zeros((2,6),np.float32),joint_rotation_numeric_valid=np.zeros(2,bool),
        indptr=np.array([0,1,2,4]),columns=np.array([0,1,0,1]),weights=np.array([1,1,.25,.75],np.float32),
        support=np.ones(3,bool),native_palette_nodes=np.array([3,8]),
        native_sample_skin_numeric_known=np.ones(1,bool),sample_full_corner_support=np.ones(1,bool))


def test_exact_address_and_palette_replay(tmp_path):
    a=fixture();p=tmp_path/"structural.npz";np.savez_compressed(p,**a)
    pin=sha256(p.read_bytes()).hexdigest()
    _,r,mapping=read_structural_packet_v8(p,expected_sha256=pin)
    assert mapping.tolist()==[1,0] and r["legacy_unknown_layer_faces"]==1
    assert not r["teacher_admission"] and not r["native_bind_qualified"]
    with pytest.raises(ValueError,match="BYTES_DRIFT"):
        read_structural_packet_v8(p,expected_sha256="0"*64)


@pytest.mark.parametrize("key,value,reason",[
    ("sample_face_ids",np.array([0]),"SAMPLE_ADDRESS"),
    ("columns",np.array([0,1,1,1]),"CSR_COLUMN_ORDER"),
    ("weights",np.array([1,1,.25,.5],np.float32),"CSR_SIMPLEX"),
    ("native_palette_nodes",np.array([3,5]),"PALETTE"),
])
def test_bad_packet_holds(key,value,reason):
    a=fixture();a[key]=value
    with pytest.raises(ValueError,match=reason):replay_structural_packet_v8(a)


def test_unsupported_vertex_remains_unknown_without_fill():
    a=fixture()
    a.update(indptr=np.array([0,1,1,3]),columns=np.array([0,0,1]),
        weights=np.array([1,.25,.75],np.float32),support=np.array([True,False,True]),
        sample_full_corner_support=np.array([False]))
    r,_=replay_structural_packet_v8(a)
    assert r["unsupported_vertices"]==1 and r["full_corner_support_samples"]==0
    assert r["teacher_admission"] is False


def test_raw_bind_teacher_is_not_historical_bbox_and_weights_use_axis_address():
    import torch
    from tools.truth_foundry.native_structural_archive_v8 import bind_source_native_teacher_candidate_v8
    a=fixture()
    bind=a["vertices"]+np.array([5,6,7],np.float32)
    kw=dict(arrays=a,source_asset_sha256="a"*64,source_key="candidate",
        bind_vertices=bind,bind_native_vertex_rows=a["native_vertex_rows"],
        raw_oriented_faces=a["native_vertex_rows"][a["faces"]],raw_native_face_ids=a["native_face_ids"],
        carrier_layer_ids=np.array([0]),carrier_layer_namespace_sha256="b"*64,
        carrier_component_ids=np.array([0]),sample_mask=np.ones(1,bool),
        sequence_sha256="c"*64,axis_nodes=a["axis_native_nodes"],source_review_sha256="d"*64)
    candidate=bind_source_native_teacher_candidate_v8(**kw)
    teacher=candidate["teacher"]
    assert torch.equal(teacher.source_face_witness.vertices,torch.from_numpy(bind))
    assert torch.equal(teacher.native_skin,torch.tensor([[0.,1.],[1.,0.],[.75,.25]]))
    assert not candidate["teacher_admission"] and not candidate["physical_slr_admission"]
    with pytest.raises(ValueError,match="SOURCE_RAW_ADDRESS_DRIFT"):
        bind_source_native_teacher_candidate_v8(**{**kw,"raw_oriented_faces":kw["raw_oriented_faces"][:,[0,2,1]]})
    with pytest.raises(ValueError,match="CARRIER_LAYER_HOLD"):
        bind_source_native_teacher_candidate_v8(**{**kw,"carrier_layer_ids":np.array([-1])})
