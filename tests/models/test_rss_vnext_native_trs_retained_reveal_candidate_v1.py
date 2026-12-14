import copy
import hashlib
import numpy as np
import pytest
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json,compile_native_membership_ranges_v8
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from tools.truth_foundry.native_trs_retained_reveal_candidate_v1 import prepare_native_trs_retained_reveal_candidate_v1


def fixture(tmp_path):
    faces=np.arange(12,dtype=np.int64).reshape(4,3)
    source="a"*64;asset="b"*64;old="c"*64
    bi=dict(source_candidate_sha256=source,source_asset_sha256=asset,
        arrays=dict(faces=array_digest_v1(faces)),teacher_admission=False)
    pin=digest_json(bi);facepin=digest_json(faces.tolist())
    scope=dict(schema="BUSTED.NativeActorScopeReviewCandidate.v1",source_candidate_sha256=source,
        ordered_faces_sha256=facepin,atlas_sha256="d"*64,
        ranges=[dict(start=0,end=3,scope="ACTOR",reason="fixture",evidence_sha256="e"*64),
                dict(start=3,end=4,scope="SCENE",reason="fixture",evidence_sha256="f"*64)],
        teacher_admission=False)
    m=dict(source_candidate_sha256=source,source_asset_sha256=asset,binder_sha256=old,
        ordered_faces_sha256=facepin,membership_ranges=[[0,1,0,0,"1"*64],[1,2,1,2,"2"*64],
        [2,3,2,2,"3"*64]],level_review_sha256=[None]*3,teacher_admission=False)
    mm=compile_native_membership_ranges_v8(faces=faces.tolist(),source_asset_sha256=asset,
        ordered_faces_sha256=facepin,membership_ranges=m["membership_ranges"],
        level_review_sha256=m["level_review_sha256"])
    m["candidate_sha256"]=mm["candidate_sha256"]
    t=dict(previous_review_sha256=digest_json(m),old_binder_sha256=old,new_binder_sha256=pin,
        membership_candidate_sha256=m["candidate_sha256"],native_faces_sha256=array_digest_v1(faces),
        teacher_admission=False,render_supervision_qualified=False,reveal_recomputed=False)
    lineage=dict(old_binder_sha256=old,new_binder_sha256=pin,new_structural_sha256="4"*64,
        teacher_admission=False,training_admission=False)
    # Rays: front removed -> uncertain -> known, removed -> known,
    # removed only, empty. Scene face never belongs to this bank.
    ids=np.array([0,1,2,0,2,0],np.int64)
    ray=dict(indptr=np.array([0,3,5,6,6],np.int64),face_ids=ids,
        barycentric=np.tile([.25,.25,.5],(len(ids),1)),
        depth=np.array([1.,2.,3.,1.,2.,1.]),
        depth_tie=np.zeros((2,2),bool),parallel_uncertain=np.zeros((2,2),bool))
    cams=[dict(view=v) for v in ("front","front_right","right","back","left","front_left")]
    views=[]
    for j,c in enumerate(cams):
        p=tmp_path/f"GEOMETRIC_{j}.npz";np.savez(p,**ray)
        views.append(dict(view=c["view"],geometric_stack=dict(file=p.name,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),hits=len(ids))))
    i=dict(schema="BUSTED.NativeTRSRetainedObservationRebindCandidate.v1",
        binder_sha256=pin,source_candidate_sha256=source,transported_source_cameras_sha256=digest_json(cams),
        lineage_sha256=digest_json(lineage),structural_binding_sha256="4"*64,actor_scope_review_sha256=digest_json(scope),
        teacher_admission=False,training_admission=False,pixel_footprint_qualified=False,render_reexecuted=False,
        actor_faces=3,height=2,width=2,views=views)
    return dict(binder_identity=bi,faces=faces,vertex_count=12,observation_identity=i,
        expected_observation_sha256=digest_json(i),cameras=cams,lineage=lineage,
        expected_lineage_sha256=digest_json(lineage),membership_review=m,membership_transport=t,
        scope_review=scope,ray_root=tmp_path)


def test_exact_retained_stack_reveal_and_nested_membership(tmp_path):
    k=fixture(tmp_path);r=prepare_native_trs_retained_reveal_candidate_v1(**k)
    assert r["maps"]["L1_V0_state"].tolist()==[[3,3],[5,0]]
    assert r["maps"]["L2_V0_state"].tolist()==[[4,3],[5,0]]
    assert r["maps"]["L2_V0_revealed_face_id"].tolist()==[[-1,2],[-1,-1]]
    i=r["identity"]
    assert i["levels"]["1"]["distinct_revealed_native_faces"]==2
    assert i["levels"]["2"]["distinct_revealed_native_faces"]==1
    assert i["levels"]["1"]["counts"]["NEW_GUARANTEED_RETAINED_HIT"]==12
    assert not any(i[x] for x in ("ray_cast_reexecuted","render_reexecuted","complete_anatomy_qualified",
        "independent_removal_qualified","pixel_footprint_qualified","teacher_admission","training_admission"))


def test_retained_stack_tampering_and_membership_drift(tmp_path):
    k=fixture(tmp_path)
    bad=copy.deepcopy(k);bad["membership_review"]["membership_ranges"][0][2:4]=[2,2]
    with pytest.raises(ValueError,match="MEMBERSHIP_TRANSPORT_PIN"):
        prepare_native_trs_retained_reveal_candidate_v1(**bad)
    p=tmp_path/"GEOMETRIC_0.npz";p.write_bytes(p.read_bytes()+b"tampered")
    with pytest.raises(ValueError,match="STACK_BYTES"):
        prepare_native_trs_retained_reveal_candidate_v1(**k)
