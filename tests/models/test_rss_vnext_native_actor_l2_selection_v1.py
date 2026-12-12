import numpy as np
import pytest
from tools.truth_foundry.native_reference_render_plan_v1 import reviewed_actor_l2_selection_v1 as fn, digest_json, array_digest_v1

def case():
    f=np.array([[0,1,2],[3,4,5],[6,7,8]],np.int64)
    scope=dict(actor_face_ids=np.array([0,1],np.int64),complete_candidate=True)
    b=np.array([[2,2],[1,1],[0,2]],np.int64)
    p=dict(source_asset_sha256='a'*64,reference_program_sha256='b'*64,membership_candidate_sha256='c'*64,scope_review_sha256='d'*64,anatomy_coverage_review_sha256='e'*64)
    r=dict(schema='BUSTED.NativeActorL2SelectionReviewCandidate.v1',source_asset_sha256=p['source_asset_sha256'],reference_program_sha256=p['reference_program_sha256'],membership_candidate_sha256=p['membership_candidate_sha256'],actor_scope_review_sha256=p['scope_review_sha256'],level=2,retained_face_ids_sha256=array_digest_v1(np.array([0],np.int64)),excluded_face_ids_sha256=array_digest_v1(np.array([1],np.int64)),visual_evidence_sha256='f'*64,anatomy_coverage_review_sha256=p['anatomy_coverage_review_sha256'],selection_kind='REMOVAL_FROM_LAYERED_SOURCE',reason='synthetic review fixture',teacher_admission=False)
    return f,scope,b,r,p

def run(f,s,b,r,p):return fn(f,s,b,r,expected_review_sha256=digest_json(r),**p)

def test_scope_and_independent_review():
    f,s,b,r,p=case();assert run(f,s,b,r,p)==[0]
    p['anatomy_coverage_review_sha256']='1'*64
    with pytest.raises(ValueError,match='REVIEW_PIN'):run(f,s,b,r,p)

def test_unknown_is_not_removal():
    f,s,b,r,p=case();b[1]=[1,2]
    with pytest.raises(ValueError,match='UNRESOLVED'):run(f,s,b,r,p)

def test_shared_native_indices_and_scope():
    f,s,b,r,p=case();f[1,0]=0
    with pytest.raises(ValueError,match='SHARED_INDEX'):run(f,s,b,r,p)
    f,s,b,r,p=case();s['actor_face_ids']=np.array([0,0],np.int64)
    with pytest.raises(ValueError,match='DOMAIN'):run(f,s,b,r,p)

def test_all_anatomy_source_is_allowed_only_explicitly():
    f,s,b,r,p=case();b[1]=[2,2];r['retained_face_ids_sha256']=array_digest_v1(np.array([0,1],np.int64));r['excluded_face_ids_sha256']=array_digest_v1(np.array([],np.int64))
    with pytest.raises(ValueError,match='SELECTION_KIND'):run(f,s,b,r,p)
    r['selection_kind']='ANATOMY_ONLY_SOURCE';assert run(f,s,b,r,p)==[0,1]

def test_rehashed_wrong_address_and_teacher():
    f,s,b,r,p=case();r['retained_face_ids_sha256']='1'*64
    with pytest.raises(ValueError,match='ADDRESS_DRIFT'):run(f,s,b,r,p)
    f,s,b,r,p=case();r['teacher_admission']=True
    with pytest.raises(ValueError,match='REVIEW_PIN'):run(f,s,b,r,p)
