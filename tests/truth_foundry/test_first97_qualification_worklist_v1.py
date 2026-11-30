import pytest
from tools.truth_foundry.first97_qualification_worklist_v1 import join_inventory_v1
from tools.truth_foundry.first97_admission_inventory_v1 import SCHEMA

def fixture():
    a=[];b=[]
    for i in range(98):
        source=str(min(i,96))
        a.append(dict(scope=str(i),source_id=source,native_receipt_sha256="a"*64,state="NUMERIC_COMPLETE"))
        b.append(dict(scope=str(i),record_id=source,native_receipt_sha256="a"*64))
    return dict(schema="BUSTED.First97ScopeUnionManifest.v1",teacher_admission=False,model_batch_bound=False,rows=a),dict(schema=SCHEMA,teacher_admission=False,model_batch_bound=False,rows=b)

def test_exact_join_and_drift():
    a,b=fixture()
    assert len(list(join_inventory_v1(a,b)))==98
    b["rows"][-1]["native_receipt_sha256"]="b"*64
    with pytest.raises(ValueError,match="ACTOR_IDENTITY"):
        list(join_inventory_v1(a,b))

def test_no_admission_authority_from_join():
    a,b=fixture()
    a["teacher_admission"]=True
    with pytest.raises(ValueError,match="INPUT_AUTHORITY"):
        list(join_inventory_v1(a,b))


def test_surface_abi_separates_unknown_labels_and_degenerate_samples():
    import numpy as np
    from tools.truth_foundry.first97_qualification_worklist_v1 import surface_abi_preflight_v1
    a=dict(vertices=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],np.float32),
        faces=np.array([[0,1,2],[0,0,3]],np.int64),face_layer_ids=np.array([-1,1],np.int64),
        face_component_ids=np.array([0,0],np.int64),sample_face_ids=np.array([0,1],np.int64),
        sample_barycentric=np.array([[.5,.5,0],[.5,.5,0]],np.float32),
        native_vertex_skin_numeric_known=np.array([True,True,False,True]))
    r=surface_abi_preflight_v1(a)
    assert r["geometry_witness_state"]=="HOLD"
    assert r["repeated_index_faces"]==r["sample_area_holds"]==1
    assert r["positive_area_known_slr_samples"]==r["positive_area_full_corner_skin_samples"]==0
    assert not r["slr_supervision_admitted"]
    a["faces"]=np.array([[0,1,2],[0,1,3]],np.int64)
    r=surface_abi_preflight_v1(a)
    assert r["geometry_witness_state"]=="NUMERIC_ABI_CANDIDATE"
    assert not r["strict_layer_partition_candidate"]
    assert r["positive_area_known_slr_samples"]==r["positive_area_full_corner_skin_samples"]==1


def test_qualification_state_never_hides_replay_or_abi_holds():
    from tools.truth_foundry.first97_qualification_worklist_v1 import qualification_state_v1
    ok=dict(state="NUMERIC_BYTES_AND_FRAME_VERIFIED")
    row=dict(families=dict(frame=ok,rig=dict(state="NOT_APPLICABLE_NO_NATIVE_SKIN_PALETTE"),
        surface=dict(ok,surface_abi=dict(geometry_witness_state="NUMERIC_ABI_CANDIDATE"))),
        independent_native_replay=dict(numeric_replay_pass=False))
    assert qualification_state_v1(row)=="NATIVE_REPLAY_HOLD"
    row["independent_native_replay"]["numeric_replay_pass"]=True
    assert qualification_state_v1(row)=="REVIEW_REQUIRED"
    row["families"]["surface"]["surface_abi"]["geometry_witness_state"]="HOLD"
    assert qualification_state_v1(row)=="SURFACE_ABI_HOLD"
    row["families"]["frame"]=dict(state="HOLD")
    assert qualification_state_v1(row)=="FAMILY_HOLD"
