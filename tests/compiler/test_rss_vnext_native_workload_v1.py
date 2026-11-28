import hashlib
import json
import numpy as np
import pytest
from tools.demo.audit_rss_vnext_native_workload_v1 import audit,tile_load


def test_tile_bounding_box_count_matches_direct_reference():
    rng=np.random.default_rng(117)
    for resolution in (8,17,64,1024):
        tiles=(resolution+7)//8
        for _ in range(20):
            xy=rng.uniform(-resolution/4,1.25*resolution,(30,2))
            faces=rng.integers(0,30,(25,3))
            expected=np.zeros((tiles,tiles),np.int64)
            for q in xy[faces].astype(np.float32):
                lo=q.min(0);hi=q.max(0)
                if hi[0]<0 or hi[1]<0 or lo[0]>=resolution or lo[1]>=resolution:continue
                l=np.clip(np.floor(lo/8).astype(int),0,tiles-1)
                h=np.clip(np.floor(hi/8).astype(int),0,tiles-1)
                expected[l[1]:h[1]+1,l[0]:h[0]+1]+=1
            assert tile_load(xy,faces,resolution)==(expected.sum(),expected.max())


def test_native_workload_preserves_identity_and_rejects_changed_pose(tmp_path):
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    faces=np.array([[0,1,2],[0,1,3]],np.int64)
    np.savez(tmp_path/"NATIVE_GEOMETRY.npz",vertices_reference_yup=xyz,
             triangles=faces,selected_face_ids=np.array([1]),native_face_ids=np.arange(2))
    np.savez(tmp_path/"TIMES.npz",times_seconds=np.array([0.,1.]))
    np.savez(tmp_path/"000000.npz",times_seconds=np.array([0.,1.]),
             posed_vertices_reference=np.stack((xyz,xyz+.1)))
    keys={"NATIVE_GEOMETRY.npz":"NATIVE_GEOMETRY.npz","clips/0000/TIMES.npz":"TIMES.npz",
          "clips/0000/000000.npz":"000000.npz"}
    receipt={"record_id":"test-only","vertices":4,"faces":2,"selected_faces":1,
             "field_status":{"F00":"HOLD"},
             "files":{k:hashlib.sha256((tmp_path/v).read_bytes()).hexdigest() for k,v in keys.items()}}
    (tmp_path/"RECEIPT.json").write_text(json.dumps(receipt))
    result=audit(tmp_path,resolution=64,samples=2)
    assert result["selected_faces"]==1 and result["selected_referenced_vertices"]==3
    assert result["verified_pose_frames"]==2 and result["sampled_pose_views"]==16
    assert result["packed_texels_32_lower_bound_bytes"]==20480
    assert result["claims"]["product_qualified"] is False
    with (tmp_path/"000000.npz").open("ab") as f:f.write(b"tamper")
    with pytest.raises(ValueError,match="NATIVE_WORKLOAD_HASH_MISMATCH"):
        audit(tmp_path,resolution=64,samples=2)
