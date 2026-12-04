import numpy as np
import pytest
from compiler.rss_vnext.workers.rss_vnext_v8_bind_program_v1 import measure_v8_addressed_surface_pair_v1
from compiler.realsas_compiler_core.types import QualificationError


def test_reference_barycentric_point_preserves_bind_material_address():
    bind=np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],
                   [5.,5.,1.],[6.,5.,1.],[5.,6.,1.]])
    ref=bind.copy()
    ref[3:]-=np.array([4.5,4.5,0.])
    f=np.array([[0,1,2],[3,4,5]],dtype=np.int64)
    r=measure_v8_addressed_surface_pair_v1(bind,ref,f,0,1)
    for side in ("held","holder"):
        s=r[side]; rows=s["raw_vertex_ids"]; w=np.array(s["barycentric"])
        np.testing.assert_allclose(w@bind[rows],s["bind_point"])
        np.testing.assert_allclose(w@ref[rows],s["reference_point"])
    assert r["reference_gap"]==pytest.approx(1.)
    assert r["bind_gap"]>4.
    assert not r["source_contact_qualified"]
    with pytest.raises(QualificationError,match="PAIR_DOMAIN"):
        measure_v8_addressed_surface_pair_v1(bind,ref,f,0,0)
