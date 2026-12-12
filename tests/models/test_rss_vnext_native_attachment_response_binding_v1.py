import copy
from types import SimpleNamespace
import numpy as np
import pytest
from tools.truth_foundry.native_attachment_response_candidate_v1 import (
    verify_native_attachment_response_target_v1, SCHEMA)
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json


def fixture():
    z=dict(faces=np.array([[0,1,2],[3,4,5]],np.int64),native_face_ids=np.arange(2),
        posed_xyz=np.array([[[0.,0,0],[1,0,0],[0,1,0],[0,0,1],[1,0,1],[0,1,1]]]),
        indptr=np.arange(7),columns=np.array([0,0,0,1,1,1]),weights=np.ones(6))
    r=SimpleNamespace(candidate_sha256='a'*64,source_candidate_sha256='b'*64,
        reference_state_id='default',state_ids=('default',),parents=(-1,0),arrays=z,
        array_hashes={k:array_digest_v1(v) for k,v in z.items()})
    st=dict(binder_sha256=r.candidate_sha256,source_candidate_sha256=r.source_candidate_sha256,
        scope_review_sha256='c'*64,actor_domain_sha256='d'*64,teacher_admission=False,training_admission=False)
    s=dict(identity=st,binding_sha256=digest_json(st),actor_domain=dict(domain_sha256='d'*64,native_face_ids=np.arange(2)))
    b=np.array([[[1.,0,0],[1.,0,0]]]);a=dict(source_face_pairs=np.array([[0,1]]),barycentric=b,
        points=np.array([[[[0.,0,0],[0,0,1]]]]),held_carrier_action=np.array([0]),
        held_carrier_local_gap=np.array([[[0.,0,-1]]]),trial_points=np.empty((0,1,2,3)))
    i=dict(schema=SCHEMA,binder_sha256=r.candidate_sha256,source_candidate_sha256=r.source_candidate_sha256,
        scope_review_sha256='c'*64,reference_state_id='default',state_ids=['default'],native_graph_and_skin_preserved=True,
        physical_contact_qualified=False,attachment_constraint_qualified=False,legal_dof_qualified=False,
        teacher_admission=False,training_admission=False,pair_count=1,pair_rows=[dict(name='pair',face_ids=[[0,1]][0],
        barycentric=b[0].tolist(),held_carrier_action=0)],status='PASS_CANDIDATE_ONLY',control_trials=[],
        array_sha256={k:array_digest_v1(v) for k,v in a.items()})
    return r,s,i,a


def verify(r,s,i,a):
    return verify_native_attachment_response_target_v1(r,structural=s,identity=i,arrays=a,expected_binding_sha256=digest_json(i))


def test_observation_not_authority_or_source_payload():
    r,s,i,a=fixture();v=verify(r,s,i,a)
    assert v['reviewed_pair_count']==v['carrier_chart_known_count']==1
    assert v['relation_state']=='OBSERVED_CANDIDATE_ONLY' and v['socket_state']=='WITHHELD_NO_PHYSICAL_AUTHORITY'
    assert not v['physical_contact_qualified'] and not v['training_admission']
    assert all(not isinstance(x,np.ndarray) for x in v.values())


def test_empty_is_unknown_not_negative():
    r,s,i,a=fixture();i.update(pair_count=0,pair_rows=[],status='NO_REVIEWED_PAIRS',array_sha256={})
    v=verify(r,s,i,{})
    assert v['relation_state']=='WITHHELD_UNKNOWN' and v['reviewed_pair_count']==0
    assert v['socket_state']=='WITHHELD_NO_PHYSICAL_AUTHORITY'


def test_wrong_scope_and_physical_claim():
    r,s,i,a=fixture();i['scope_review_sha256']='e'*64
    with pytest.raises(ValueError,match='TARGET_SCOPE'):verify(r,s,i,a)
    r,s,i,a=fixture();i['physical_contact_qualified']=True
    with pytest.raises(ValueError,match='TARGET_LINEAGE'):verify(r,s,i,a)


def test_rehashed_false_point_and_carrier_rejected():
    r,s,i,a=fixture();a['points'][0,0,0,0]=.1;i['array_sha256']['points']=array_digest_v1(a['points'])
    with pytest.raises(ValueError,match='TARGET_POINT_REPLAY'):verify(r,s,i,a)
    r,s,i,a=fixture();a['held_carrier_action'][0]=1;i['pair_rows'][0]['held_carrier_action']=1;i['array_sha256']['held_carrier_action']=array_digest_v1(a['held_carrier_action'])
    with pytest.raises(ValueError,match='TARGET_CARRIER'):verify(r,s,i,a)
