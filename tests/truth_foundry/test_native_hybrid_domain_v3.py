import numpy as np
import pytest
import trimesh
from tools.truth_foundry.native_hybrid_domain_v3 import measure_hybrid_domain_v3


def geometry(overlap=False):
    a=trimesh.creation.box(extents=[1,1,1])
    b=a.copy(); b.apply_translation([.2 if overlap else 3.,0,0])
    c=trimesh.Trimesh(vertices=[[0.,2.,0.],[1.,2.,0.],[0.,2.,1.]],faces=[[0,1,2]],process=False)
    m=trimesh.util.concatenate([a,b,c])
    f=np.asarray(m.faces);v=np.asarray(m.vertices)
    x=np.arange(len(f))
    return v,f,np.ones(len(f),bool),[x<12,(x>=12)&(x<24)]


def test_disjoint_signed_union_and_unsigned_complement():
    v,f,m,groups=geometry()
    q=np.array([[0.,0.,0.],[3.,0.,0.],[1.5,0.,0.],[.2,1.99,.2]])
    a,r=measure_hybrid_domain_v3(v,f,m,groups,q,pair_budget=128)
    np.testing.assert_allclose(a["closed_sdf"][:3],[-.5,-.5,1.])
    np.testing.assert_allclose(a["global_udf"],np.minimum(abs(a["closed_sdf"]),a["unsigned_complement_udf"]))
    assert r["union_max_abs"]<1e-10 and r["closed_faces"]==24
    assert r["unsigned_complement_faces"]==1 and not a["trainer_mask"].any()


def test_unqualified_overlap_not_fabricated_as_signed():
    v,f,m,groups=geometry(overlap=True)
    q=np.array([[0.,0.,0.],[3.,0.,0.]])
    with pytest.raises(ValueError,match="OVERLAP_UNPROVED"):
        measure_hybrid_domain_v3(v,f,m,groups,q)
    a,r=measure_hybrid_domain_v3(v,f,m,[],q)
    assert not a["closed_numeric_candidate"].any()
    np.testing.assert_allclose(a["global_udf"],a["unsigned_complement_udf"])
    assert r["unsigned_complement_faces"]==len(f)
