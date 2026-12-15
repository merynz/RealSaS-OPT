import numpy as np
import pytest
import trimesh
from tools.truth_foundry.native_field_audit_v3 import audit_global, signed_probe_candidate


def test_global_udf_has_no_component_slot_dependency():
    # 513 independently indexed triangles, all retained. Exact known distance.
    tri=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    v=np.concatenate([tri+np.array([2.*i,0.,0.]) for i in range(513)])
    f=np.arange(len(v)).reshape(-1,3)
    ids=np.arange(len(f))+100
    q=np.array([[.25,.25,.2],[1024.25,.25,.3]])
    g=dict(vertices_reference_yup=v,triangles=f,native_face_ids=ids,selected_face_ids=ids)
    s=dict(query_xyz=q,udf=np.array([.2,.3]),nearest_barycentric=np.array([[.5,.25,.25]]*2),
           nearest_native_face=ids[[0,-1]],udf_numeric_valid=np.ones(2,bool),
           signed_sdf_mask=np.zeros(2,bool),trainer_mask=np.zeros(2,bool))
    r=dict(vertices=len(v),faces=len(f),selected_faces=len(f))
    report=audit_global(g,s,r,probes=2)
    assert report["selected_faces"]==513 and report["independent_max_abs"]<1e-10
    assert report["teacher_admission"] is False
    s["udf"][0]=.9
    with pytest.raises(ValueError,match="DISTANCE_DISAGREEMENT"):
        audit_global(g,s,r,probes=2)


def test_closed_surface_both_signs_and_open_surface_rejected():
    m=trimesh.creation.icosphere(subdivisions=1,radius=.01)
    a=signed_probe_candidate(m.vertices,m.faces,max_faces=32,pair_budget=1024)
    assert (a["sdf"]<0).any() and (a["sdf"]>0).any()
    np.testing.assert_allclose(abs(a["sdf"][a["sdf_numeric_candidate"]]),
                               a["udf"][a["sdf_numeric_candidate"]])
    assert not a["trainer_mask"].any()
    with pytest.raises(ValueError,match="CLOSED_VOLUME_REQUIRED"):
        signed_probe_candidate(m.vertices,m.faces[:-1])
