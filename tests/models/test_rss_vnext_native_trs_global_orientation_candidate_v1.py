import numpy as np
import pytest
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from tools.truth_foundry.native_trs_global_orientation_candidate_v1 import (
    REVIEW_SCHEMA,reviewed_orientation_basis_v1,rotate_native_trs_arrays_v1,
    reframe_native_trs_candidate_v1)
from tools.truth_foundry.native_source_scene_v8 import read_native_source_scene_v8
from tools.truth_foundry.native_trs_supervision_candidate_v1 import bind_native_trs_supervision_candidate_v1
from tools.truth_foundry.native_trs_record_v1 import read_native_trs_record_v1
from tests.models.test_rss_vnext_native_source_scene_v8 import fixture


def test_explicit_basis_no_auto_or_reflection():
    np.testing.assert_array_equal(reviewed_orientation_basis_v1([0,1,0],[0,0,-1]),np.eye(3))
    with pytest.raises(ValueError,match="ORIENTATION_DIRECTIONS"):
        reviewed_orientation_basis_v1([0,1,0],[0,1,0])
    with pytest.raises(ValueError,match="ORIENTATION_DIRECTIONS"):
        reviewed_orientation_basis_v1([0,2,0],[0,0,-1])
    with pytest.raises(ValueError,match="ROTATION"):
        rotate_native_trs_arrays_v1({},np.diag([-1.,1.,1.]),0)


def test_actual_record_global_reframe_preserves_source_and_native_pose(tmp_path):
    p,doc,x,kw=fixture(tmp_path)
    raw=read_native_source_scene_v8(p,**kw)
    world=raw["arrays"]["default_world_raw"].copy()
    motion=np.stack([world,world.copy(),world.copy()])
    motion[1,1,2,3]=3.;motion[1,1,0,0]=1.2
    motion[2,1,2,3]=4.;motion[2,1,1,1]=.8
    observed=np.stack([x+[0,0,.75],x*np.array([1.075,1.,1.])+[0,0,1.125],
        x*np.array([1.,.925,1.])+[0,0,1.5]])
    old=bind_native_trs_supervision_candidate_v1(raw,source_worlds=motion,
        independent_xyz=observed,state_ids=("default","fit","hold"),
        frame_origin=[.2,-.1,.7],frame_rotation=np.eye(3),frame_scale=2.,
        frame_review_sha256="c"*64,independent_evaluator_sha256="d"*64,
        reference_state_id="fit",reference_state_evidence_sha256="e"*64)
    t=.37;u=[np.sin(t),np.cos(t),0.];f=[0.,0.,-1.]
    review=dict(schema=REVIEW_SCHEMA,source_candidate_sha256=raw["candidate_sha256"],
        previous_binder_sha256=old["candidate_sha256"],reference_state_id="fit",
        source_up=u,source_front=f,visual_evidence_sha256="a"*64,
        mechanical_evidence_sha256="b"*64,reason="synthetic explicitly reviewed axes",
        teacher_admission=False)
    kw=dict(expected_binder_sha256=old["candidate_sha256"],review=review,
        expected_review_sha256=digest_json(review))
    out=reframe_native_trs_candidate_v1(raw,old["identity"],old["arrays"],**kw)
    new=out["binder"]
    assert new["candidate_sha256"]!=old["candidate_sha256"]
    assert out["frame_evidence"]["orientation_review_qualified"] is False
    assert out["frame_evidence"]["source_evaluator_reexecuted"] is False
    assert "record_partition" in out["rebuild_channels"] and "attachment_binding" in out["rebuild_channels"]
    assert new["identity"]["reference_state_id"]=="fit"
    for k in ("source_worlds_sha256","independent_xyz_sha256","selected_source_world_sha256",
        "selected_independent_xyz_sha256","source_graph","state_ids","frame_origin","frame_scale"):
        assert old["identity"][k]==new["identity"][k]
    for k in ("faces","weights","columns","bind_vertices","bind_parameters","inverse_bind","logscale"):
        np.testing.assert_array_equal(old["arrays"][k],new["arrays"][k])
    q=reviewed_orientation_basis_v1(u,f)
    np.testing.assert_allclose(new["arrays"]["posed_xyz"],old["arrays"]["posed_xyz"]@q,atol=1e-12)
    assert new["identity"]["max_fp64_error"]<=2e-5 and new["identity"]["max_fp32_error"]<=2e-5
    with pytest.raises(ValueError,match="IDENTITY"):
        read_native_trs_record_v1(new["identity"],new["arrays"],expected_candidate_sha256=old["candidate_sha256"])
    review["source_front"]=[0.,0.,1.]
    with pytest.raises(ValueError,match="REVIEW_PIN"):
        reframe_native_trs_candidate_v1(raw,old["identity"],old["arrays"],**kw)


def test_role_calibration_parent_survives_orientation_without_relabeling(tmp_path):
    from tools.truth_foundry.native_axis_positive_role_candidate_v1 import _role_calibration_parent_v1
    from models.rss_vnext.material_canonical_frame_v1 import CanonicalProfileV1
    import copy
    p,doc,x,kw=fixture(tmp_path)
    raw=read_native_source_scene_v8(p,**kw)
    world=raw["arrays"]["default_world_raw"].copy()
    original=dict(schema="BUSTED.NativeTRSDefaultFrameCandidate.v1",
        profile_sha256=CanonicalProfileV1.provisional_a().sha256(),
        axis_role_nodes=[None]*19,teacher_admission=False)
    old=bind_native_trs_supervision_candidate_v1(raw,source_worlds=world[None],
        independent_xyz=(x+[0,0,.75])[None],state_ids=("default",),
        frame_origin=[.2,-.1,.7],frame_rotation=np.eye(3),frame_scale=2.,
        frame_review_sha256=digest_json(original),independent_evaluator_sha256="d"*64)
    t=.37
    review=dict(schema=REVIEW_SCHEMA,source_candidate_sha256=raw["candidate_sha256"],
        previous_binder_sha256=old["candidate_sha256"],reference_state_id="default",
        source_up=[np.sin(t),np.cos(t),0.],source_front=[0.,0.,-1.],
        visual_evidence_sha256="a"*64,mechanical_evidence_sha256="b"*64,
        reason="synthetic explicit basis",teacher_admission=False)
    out=reframe_native_trs_candidate_v1(raw,old["identity"],old["arrays"],
        expected_binder_sha256=old["candidate_sha256"],review=review,
        expected_review_sha256=digest_json(review))
    bi=out["binder"]["identity"];frame=out["frame_evidence"]
    e=dict(binder_identity=bi,role_nodes=[None]*19,role_subset={},
        frame_evidence=frame,prior_binder_identity=old["identity"],
        prior_frame_evidence=original,orientation_review=review)
    assert _role_calibration_parent_v1(bi,frame,e)==original
    bad=copy.deepcopy(e);bad["prior_frame_evidence"]["axis_role_nodes"][0]=99
    with pytest.raises(ValueError,match="ORIENTATION_PARENT_PIN"):
        _role_calibration_parent_v1(bi,frame,bad)
    bad=copy.deepcopy(bi);bad["arrays"]["weights"]="f"*64
    with pytest.raises(ValueError,match="ORIENTATION_ARRAY_DRIFT"):
        _role_calibration_parent_v1(bad,frame,e)
    bad=copy.deepcopy(bi);bad["frame_scale"]*=2
    with pytest.raises(ValueError,match="ORIENTATION_SOURCE_DRIFT"):
        _role_calibration_parent_v1(bad,frame,e)
