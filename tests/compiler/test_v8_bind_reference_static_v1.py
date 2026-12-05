import numpy as np
from types import SimpleNamespace
from compiler.rss_vnext.workers import rss_vnext_raw_mesh_admission_v1 as m


def test_static_diagnostic_never_uses_bind_as_reference_or_grants_admission(monkeypatch):
    bind=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    ref=bind+np.array([3.,2.,1.])
    f=np.array([[0,1,2]],dtype=np.int64)
    def measured(source,xyz,faces):
        np.testing.assert_array_equal(xyz,ref)
        return True,[{"accepted":True,"silhouette_edge_p95_px":0.}]
    monkeypatch.setattr(m,"_measure_source_views",measured)
    r=m.measure_bind_reference_static_v1(source=SimpleNamespace(source_binding_sha256="a"*64),
        bind_xyz=bind,reference_xyz=ref,faces=f)
    assert r["bind_quality"]["passed"] and r["reference_quality"]["passed"]
    assert r["reference_fitted_alpha_match"]
    assert not r["source_static_silhouette_qualified"] and not r["static_mesh_admission"]
