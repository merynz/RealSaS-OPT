from tools.truth_foundry.independent_native_rig_surface_replay_v1 import classify_review_readiness_v1

def test_numeric_frame_parity_does_not_admit_teacher():
    numeric=dict(numeric_replay_pass=True,source_asset_sha256="a"*64,native_receipt_sha256="b"*64)
    rig=dict(state="NUMERIC_ABI_CANDIDATE")
    held=classify_review_readiness_v1(numeric_replay=numeric,frame_review={"projection_max_abs":0.},rig_abi=rig)
    assert held["reasons"]==["INDEPENDENT_REFERENCE_FRAME_REVIEW_REQUIRED"]
    frame=dict(reference_coordinate_frame_approved=True,source_asset_sha256="a"*64,
               native_receipt_sha256="b"*64,review_evidence_sha256="c"*64)
    ready=classify_review_readiness_v1(numeric_replay=numeric,frame_review=frame,rig_abi=rig)
    assert ready["state"]=="REVIEW_INPUTS_AVAILABLE"
    assert not ready["teacher_admission"] and not ready["neutral_pose_admission"]
    assert ready["generated_conditioning_receipt_required"]
    frame["source_asset_sha256"]="d"*64
    assert classify_review_readiness_v1(numeric_replay=numeric,frame_review=frame,rig_abi=rig)["state"]=="HOLD"
