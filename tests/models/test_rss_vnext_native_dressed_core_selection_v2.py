import numpy as np
import pytest
from tools.truth_foundry.native_reference_render_plan_v1 import reviewed_actor_dressed_core_selection_v2 as fn,digest_json,array_digest_v1

def case():
    f=np.array([[0,1,2],[3,4,5],[6,7,8]],np.int64)
    s=dict(actor_face_ids=np.arange(3,dtype=np.int64),complete_candidate=True)
    b=np.array([[2,2],[1,1],[0,0]],np.int64)
    p=dict(source_asset_sha256='a'*64,reference_program_sha256='b'*64,membership_candidate_sha256='c'*64,scope_review_sha256='d'*64,dressed_review_sha256='e'*64)
    r=dict(schema='BUSTED.NativeActorDressedCoreSelectionReviewCandidate.v2',source_asset_sha256=p['source_asset_sha256'],reference_program_sha256=p['reference_program_sha256'],membership_candidate_sha256=p['membership_candidate_sha256'],actor_scope_review_sha256=p['scope_review_sha256'],dressed_review_sha256=p['dressed_review_sha256'],level=1,retained_face_ids_sha256=array_digest_v1(np.array([0,1],np.int64)),excluded_face_ids_sha256=array_digest_v1(np.array([2],np.int64)),visual_evidence_sha256='f'*64,selection_kind='REVIEWED_SUBSET',reason='fixture',teacher_admission=False)
    return f,s,b,r,p

def go(f,s,b,r,p):return fn(f,s,b,r,expected_review_sha256=digest_json(r),**p)

def test_subset_and_unknown():
    f,s,b,r,p=case();assert go(f,s,b,r,p)==[0,1];b[2]=[0,1]
    with pytest.raises(ValueError,match='UNRESOLVED'):go(f,s,b,r,p)

def test_independent_pin_and_teacher():
    f,s,b,r,p=case();p['dressed_review_sha256']='1'*64
    with pytest.raises(ValueError,match='REVIEW_PIN'):go(f,s,b,r,p)
    f,s,b,r,p=case();r['teacher_admission']=True
    with pytest.raises(ValueError,match='REVIEW_PIN'):go(f,s,b,r,p)

def test_explicit_noop():
    f,s,b,r,p=case();b[2]=[1,2];r['retained_face_ids_sha256']=array_digest_v1(np.arange(3,dtype=np.int64));r['excluded_face_ids_sha256']=array_digest_v1(np.empty(0,np.int64))
    with pytest.raises(ValueError,match='SELECTION_KIND'):go(f,s,b,r,p)
    r['selection_kind']='REVIEWED_NO_OP';assert go(f,s,b,r,p)==[0,1,2]

def test_shared_and_wrong_address():
    f,s,b,r,p=case();f[2,0]=0
    with pytest.raises(ValueError,match='SHARED_INDEX'):go(f,s,b,r,p)
    f,s,b,r,p=case();r['retained_face_ids_sha256']='0'*64
    with pytest.raises(ValueError,match='ADDRESS_DRIFT'):go(f,s,b,r,p)
