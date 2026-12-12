import copy
import numpy as np
import pytest
from tools.truth_foundry.native_trs_slr_role_binding_candidate_v1 import refine_native_slr_component_review_v1 as fn
from tools.truth_foundry.native_carrier_review_v1 import raw_face_components_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json as digest
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1

def case():
    f=np.array([[0,1,2],[1,3,2],[4,5,6]],np.int64);c=dict(teacher_admission=False,binder_sha256='a'*64,source_candidate_sha256='b'*64,ordered_faces_sha256=digest(f.tolist()),atlas_sha256='c'*64,ranges=[dict(start=0,end=2,group=None,reason='unknown',evidence_sha256='c'*64),dict(start=2,end=3,group='eye',reason='eye',evidence_sha256='c'*64)])
    r=dict(teacher_admission=False,binder_sha256='a'*64,source_candidate_sha256='b'*64,carrier_review_sha256=digest(c),role_names=['anatomy','garment','hair','accessory'],decisions={'eye':dict(role='anatomy',reason='eye')})
    q=dict(schema='BUSTED.NativeSLRComponentRefinementCandidate.v1',teacher_admission=False,binder_sha256='a'*64,source_candidate_sha256='b'*64,carrier_review_sha256=digest(c),role_review_sha256=digest(r),source_asset_sha256='d'*64,component_sha256=array_digest_v1(raw_face_components_v1(f,7)),atlas_sha256='e'*64,decisions=[dict(group='cloth',role='garment',reason='reviewed',evidence_sha256='e'*64,component_ids=[0])])
    return f,c,r,q

def verify(f,c,r,q):
    return fn(f,7,c,r,q,expected_carrier_sha256=digest(c),expected_role_sha256=digest(r),expected_refinement_sha256=digest(q),expected_source_asset_sha256='d'*64)

def test_positive_only_and_immutable():
    f,c,r,q=case();old=copy.deepcopy((c,r));out=verify(f,c,r,q);assert (c,r)==old and out['refined_face_count']==2
    assert out['carrier_review']['ranges'][0]['end']==2 and out['role_review']['decisions']['eye']==r['decisions']['eye'] and not out['teacher_admission']

def test_known_overwrite_rejected():
    f,c,r,q=case();q['decisions'][0]['component_ids']=[1]
    with pytest.raises(ValueError,match='OVERLAP_OR_KNOWN'):verify(f,c,r,q)

def test_component_and_source_pin():
    f,c,r,q=case();q['component_sha256']='f'*64
    with pytest.raises(ValueError,match='COMPONENT_PIN'):verify(f,c,r,q)
    f,c,r,q=case();q['source_asset_sha256']='f'*64
    with pytest.raises(ValueError,match='EVIDENCE_PIN'):verify(f,c,r,q)

def test_duplicate_component_rejected():
    f,c,r,q=case();q['decisions'].append(dict(q['decisions'][0],group='other'))
    with pytest.raises(ValueError,match='OVERLAP_OR_KNOWN'):verify(f,c,r,q)
