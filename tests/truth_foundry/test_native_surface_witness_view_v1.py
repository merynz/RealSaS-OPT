import numpy as np
from tools.truth_foundry.native_surface_witness_view_v1 import derive_surface_view_v1

def test_invalid_faces_are_excluded_only_from_derived_view():
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],np.float32)
    f=np.array([[0,0,3],[0,1,2]],np.int64)
    bary=np.array([[.5,.5,0],[.5,.5,0]],np.float32)
    b=dict(vertices=v,faces=f,native_vertex_rows=np.array([20,21,22,23]),
       native_face_ids=np.array([100,101]),face_layer_ids=np.array([0,-1]),
       face_component_ids=np.array([0,0]),sample_face_ids=np.array([0,1]),
       sample_barycentric=bary,sample_xyz=(v[f]*bary[:,:,None]).sum(1),
       slr_numeric_known=np.array([True,False]))
    out,r=derive_surface_view_v1(b)
    assert out["native_face_ids"].tolist()==[101]
    assert out["source_sample_rows"].tolist()==[1]
    assert out["sample_face_ids"].tolist()==[0]
    assert out["native_vertex_rows"].tolist()==[20,21,22]
    assert r["excluded_native_face_ids"]==[100] and r["excluded_samples"]==1
    assert len(b["faces"])==2 and not r["complete_surface_authority"]
