import numpy as np
import pytest
from tools.truth_foundry.native_sparse_skin_truth_v1 import replay_sparse_skin_v1

def test_sparse_duplicate_and_partial_support():
    g={"vertices_reference_yup":np.zeros((4,3))}
    s={"x_joint_native_nodes":np.array([[10,10,20],[20,10,20],[10,20,10],[10,20,10]]),
       "x_weight_normalized":np.array([[.25,.25,.5],[1,0,0],[1,0,0],[0,0,0]])}
    a=[dict(prefix="x",vertex_start=0,vertex_count=4,skin=0)]
    b=dict(native_palette_nodes=np.array([10,20]),native_vertex_rows=np.arange(4),
       faces=np.array([[0,1,2],[0,2,3]]),sample_face_ids=np.array([0,1]),
       sample_barycentric=np.array([[.5,.5,0],[.5,0,.5]],np.float32),
       skin_numeric_known=np.array([True,False]),sample_skin_indptr=np.array([0,2,2]),
       sample_skin_native_node=np.array([10,20]),sample_skin_weight=np.array([.25,.75],np.float32))
    out,r=replay_sparse_skin_v1(g,s,a,b)
    assert out["vertex_skin_indptr"].tolist()==[0,2,3,4,4]
    assert out["vertex_skin_weight"].tolist()==[.5,.5,1.,1.]
    assert r["supported_vertices"]==3 and r["supported_samples"]==1
    b["sample_skin_weight"][0]=.4
    with pytest.raises(ValueError,match="SAMPLE_REPLAY_DRIFT"):replay_sparse_skin_v1(g,s,a,b)
