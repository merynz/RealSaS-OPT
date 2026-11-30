"""Source camera refit is not a canonical-frame migration."""
import numpy as np
import pytest
from tools.truth_foundry.first97_stage_a_posed_candidate_v1 import fit_source_camera_pair, fits
from tools.truth_foundry.first97_stageab_render_batch_v1 import clip_addresses, build_stage_a
from tools.truth_foundry import first97_stageab_render_batch_v1 as batch

def camera_pair():
    return np.array([[0,0,2,-1,0,0,0,1,0,0,0,-1,1],
                     [0,0,-2,1,0,0,0,1,0,0,0,1,1]],np.float64)

def test_pose_refit_uses_shared_extent_and_native_axes():
    cams=camera_pair();saved=cams.copy()
    points=np.array([[5,-2,3],[7,2,-5],[6,0,1]],np.float32)
    assert not all(fits(points,c) for c in cams)
    out,policy=fit_source_camera_pair(points,cams)
    assert policy=="SHARED_ORTHOGRAPHIC_SOURCE_REFIT"
    np.testing.assert_array_equal(cams,saved)
    np.testing.assert_array_equal(out[:,3:12],cams[:,3:12])
    assert out[0,12]==out[1,12]
    assert all(fits(points,c) for c in out)
    inside=np.array([[0.,0.,0.],[.3,.5,-.2]])
    same,policy=fit_source_camera_pair(inside,cams)
    assert policy=="NATIVE_SOURCE_CAMERA"
    np.testing.assert_array_equal(same,cams)

def test_bounded_pose_retry_not_material_bypass(monkeypatch):
    monkeypatch.setattr(batch,"clip_addresses",lambda *a:iter([(0,0,2),(1,0,2)]))
    calls=[]
    def build(*args):
        calls.append(args[-3:])
        if len(calls)==1:raise ValueError("STAGE_B_NATIVE_POSE_IS_REFERENCE")
        return {"ok":1},{"source_numeric_candidate":True}
    monkeypatch.setattr(batch.a,"build",build)
    arrays,rep=build_stage_a(None,None,"test",None,None,None,{})
    assert arrays=={"ok":1} and len(calls)==2 and len(rep["previous_pose_attempts"])==1
    def unsupported(*args):raise ValueError("STAGE_B_NATIVE_POSE_UNSUPPORTED_COLOR")
    monkeypatch.setattr(batch.a,"build",unsupported)
    with pytest.raises(ValueError,match="POSE_UNSUPPORTED_COLOR"):
        build_stage_a(None,None,"test",None,None,None,{})
