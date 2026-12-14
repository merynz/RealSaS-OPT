import numpy as np
import pytest
from tests.models.test_rss_vnext_native_source_scene_v8 import fixture
from tools.truth_foundry.native_source_scene_v8 import read_native_source_scene_v8
from tools.truth_foundry.native_f00_snapshot_v1 import (
    seal_native_f00_snapshot_v1,read_native_f00_snapshot_v1,compare_native_f00_snapshots_v1)
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json


def test_f00_snapshot_keeps_exact_bytes_and_never_authorizes_replacement(tmp_path):
    p,_,_,kw=fixture(tmp_path)
    a=read_native_source_scene_v8(p,**kw)
    target=tmp_path/"snapshot"
    seal_native_f00_snapshot_v1(a,target)
    b=read_native_f00_snapshot_v1(target,expected_candidate_sha256=a["candidate_sha256"])
    result=compare_native_f00_snapshots_v1(a,b)
    assert result["exact_identity_equal"] and not result["replacement_authorized"]
    with pytest.raises(ValueError,match="IDENTITY_DRIFT"):
        read_native_f00_snapshot_v1(target,expected_candidate_sha256="a"*64)
    # Preserve identity semantics; a single ULP changes the sealed byte hash.
    arrays={k:v.copy() for k,v in b["arrays"].items()}
    w=arrays["default_world_raw"]
    w[0,0,0]=np.nextafter(w[0,0,0],np.inf)
    identity={**b["identity"],"arrays":{k:array_digest_v1(v) for k,v in arrays.items()}}
    c={**b,"identity":identity,"arrays":arrays,"candidate_sha256":digest_json(identity)}
    diff=compare_native_f00_snapshots_v1(a,c)
    assert diff["same_source_bytes"] and not diff["exact_identity_equal"]
    assert not diff["arrays"]["default_world_raw"]["byte_equal"]
    assert diff["arrays"]["default_world_raw"]["max_abs_difference"]>0
    assert "arrays.default_world_raw" in diff["identity_fields_changed"]
    assert not diff["replacement_authorized"] and not diff["teacher_admission"]
    np.savez_compressed(target/"ARRAYS.npz",**arrays)
    with pytest.raises(ValueError,match="ARRAY_DRIFT"):
        read_native_f00_snapshot_v1(target,expected_candidate_sha256=a["candidate_sha256"])
