import numpy as np
import pytest
from tools.truth_foundry.native_reference_pose_program_v1 import evaluate_native_reference_pose_v1
from tools.truth_foundry.native_reference_selection_v8 import (
    POLICY,DERIVED_KIND,native_reference_selection_fields_v8,require_native_reference_selection_v8)

def fixture():
    l=np.repeat(np.eye(4)[None],3,axis=0);l[1,0,3]=2;l[2,0,3]=3
    state=l[2].copy();state[0,3]=2.25
    relative=np.eye(4);relative[0,3]=.25
    evidence="a"*64
    e=dict(kind="reviewed_local_state",evidence_sha256=evidence,updates=[
        dict(node=2,mode="REFERENCE_ATTACHMENT_PLACEMENT",local=state.tolist(),
             holder=1,holder_local=relative.tolist(),evidence_sha256=evidence)])
    kw=dict(node_ids=[0,1,2],parent_ids=[-1,0,0],source_local=l,
        independent_default_world=l.copy(),palette_node_ids=[0,1,2],edits=[e],
        source_asset_sha256="b"*64,profile_sha256="c"*64,frame_sha256="d"*64,review_sha256="e"*64)
    return kw,dict(policy=POLICY,state_kind=DERIVED_KIND,source_state_evidence_sha256=evidence)

def test_derived_reference_preserves_graph_and_binds_state():
    kw,s=fixture();before=kw["source_local"].copy()
    r=evaluate_native_reference_pose_v1(**kw)
    np.testing.assert_array_equal(kw["source_local"],before)
    assert tuple(r["program"]["parent_ids"])==(-1,0,0)
    np.testing.assert_allclose(r["world"][2,0,3],2.25)
    f,_=native_reference_selection_fields_v8(s,r["program"],r["palette_global"],np.linalg.inv(before))
    assert not r["teacher_admission"]
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        require_native_reference_selection_v8(f,manifest="f"*64,registry={})
    s["state_kind"]="SOURCE_DECLARED_DEFAULT"
    with pytest.raises(ValueError,match="REPOSING_HOLD"):
        native_reference_selection_fields_v8(s,r["program"],r["palette_global"],np.linalg.inv(before))

def test_attachment_relation_drift_and_metric_change_rejected():
    kw,_=fixture();u=kw["edits"][0]["updates"][0]
    u["holder_local"][0][3]=.5
    with pytest.raises(ValueError,match="ATTACHMENT_RELATION_HOLD"):
        evaluate_native_reference_pose_v1(**kw)
    u["local"][0][0]=2
    with pytest.raises(ValueError,match="METRIC_HOLD"):
        evaluate_native_reference_pose_v1(**kw)


def test_unproven_bind_recovery_label_is_not_a_derived_state_operation():
    kw,_=fixture()
    u=kw["edits"][0]["updates"][0]
    u.pop("holder");u.pop("holder_local");u["mode"]="BIND_RECOVERY"
    with pytest.raises(ValueError,match="DERIVED_UPDATE_DOMAIN"):
        evaluate_native_reference_pose_v1(**kw)
    u["mode"]="REVIEWED_LOCAL_TRS"
    assert not evaluate_native_reference_pose_v1(**kw)["teacher_admission"]
