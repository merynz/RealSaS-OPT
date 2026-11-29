"""Numeric geometry/camera regression, not real source admission."""
import numpy as np
import pytest
from tools.truth_foundry.native_scope_frame_review_v1 import (
    display_frame_candidate_v1,scope_working_faces_v1,
)
from tools.truth_foundry.scoped_field_teacher_materialization_v1 import measure_scoped_targets_v1


def test_display_frame_preserves_all_source_projections():
    center=np.array([.2,.4,-.1]);scale=1.4
    angles=np.arange(8)*45;rad=np.deg2rad(angles)
    radial=np.column_stack((np.sin(rad),np.zeros(8),np.cos(rad)))
    right=np.column_stack((-np.cos(rad),np.zeros(8),np.sin(rad)))
    cam=np.column_stack((center+2*radial/scale,right,np.tile([0,1,0],(8,1)),
                         -radial,np.full(8,1/scale)))
    v=center+np.array([[0,0,0],[.2,0,0],[0,.2,0]])
    f=np.array([[0,1,2]])
    cameras=dict(display_center=center.tolist(),display_scale=scale,
        view_angles=angles.tolist(),camera_13=cam.tolist())
    frame=display_frame_candidate_v1(v,f,cameras)
    assert frame["projection_max_abs"]<1e-12
    assert frame["canonical_frame_admission"] is False
    assert frame["observed_candidate_angles"]==[0,180]
    assert frame["virtual_target_angles"]==[270,315,0,45,90,180]
    wrong=cam.copy();wrong[0,12]*=2
    with pytest.raises(ValueError,match="CAMERA_POLICY_DRIFT"):
        display_frame_candidate_v1(v,f,dict(cameras,camera_13=wrong.tolist()))


def test_working_seams_do_not_merge_unrelated_coincident_vertices():
    v=np.array([[0.,0.,0.],[.2,0,0],[0,.2,0],
                [.2,0,0],[0,0,0],[0,-.2,0],
                [0,0,0],[0,.2,0],[.2,0,0]])
    f=np.arange(9).reshape(3,3)
    scope=dict(triangles=f,native_face_ids=np.array([9,12,15]),
        scope_candidate=np.array([0,0,1]),
        seam_candidate=np.array([[9,12,0,1,3,4]]),seam_reason=np.array([0]))
    report=dict(seam_reason_names=["compatible","compatible_unknown_slr","skin_conflict"])
    working,count=scope_working_faces_v1(v,scope,report)
    assert count==1 and working[1].tolist()==[1,0,5]
    assert working[2].tolist()==[6,7,8]
    assert np.array_equal(v[working],v[f])
    assert np.array_equal(f,np.arange(9).reshape(3,3))
    # Unknown domain still provides near and far exact unsigned targets.
    targets,metrics=measure_scoped_targets_v1(v,working,
        np.array([0,0,1]),np.array([0,1]),np.array([-1,-1]),
        local_faces=2,global_probes=8)
    assert metrics["scope_count"]==2 and metrics["teacher_admission"] is False
    assert not targets["sdf_mask"].any()
    assert np.unique(targets["scope_rows"]).tolist()==[0,1]
    assert all(r["local_queries"]>0 for r in metrics["rows"])


def test_closed_embedding_candidates_hold_intersections_not_udf():
    from tools.truth_foundry.closed_scope_embedding_review_v1 import closed_scope_embedding_review_v1
    v=np.array([[0.,0,0],[.2,0,0],[0,.2,0],[0,0,.2]])
    f=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
    good=closed_scope_embedding_review_v1(v,f)
    assert good["numeric_clear"] and not good["exact_embedding_proven"]
    assert not good["teacher_admission"]
    v2=np.concatenate((v,v+.025))
    f2=np.concatenate((f,f+4))
    assert not closed_scope_embedding_review_v1(v2,f2)["numeric_clear"]
    arrays,report=measure_scoped_targets_v1(v2,f2,np.zeros(8,dtype=int),
        np.array([0]),np.array([0]),local_faces=4,global_probes=8)
    assert not arrays["sdf_mask"].any()
    assert len(arrays["udf"])>0
    assert "EMBEDDING_HOLD" in report["rows"][0]["sign_status"]
    assert closed_scope_embedding_review_v1(v,f,max_faces=1)["state"]=="WORK_BUDGET_HOLD"
