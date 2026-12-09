import numpy as np
import pytest
from tools.truth_foundry.native_reference_target_policy_v8 import reference_target_inventory_v8 as audit
from tools.truth_foundry.native_reference_branch_audit_v8 import audit_reference_branch_angles_v8 as branch
P=(-1,0,1,2,3,2,5,6,7,2,9,10,11,0,13,14,0,16,17)
X=np.array([(0,-.17,0),(0,0,0),(0,.23,0),(0,.4,0),(0,.57,0),(-.1,.24,0),(-.25,.2,0),(-.48,.05,0),(-.65,-.09,0),(.1,.24,0),(.25,.2,0),(.48,.05,0),(.65,-.09,0),(-.13,-.2,0),(-.15,-.52,0),(-.15,-.85,0),(.13,-.2,0),(.15,-.52,0),(.15,-.85,0)])
def fixture():
    w=np.repeat(np.eye(4)[None],19,axis=0);w[:,:3,3]=X
    return dict(node_ids=list(range(19)),parent_ids=list(P),independent_default_world=w)
def test_targets_and_morphology_separate():
    r=audit(fixture(),list(range(19)),P,X,np.eye(3));assert r['direct_fk_candidate_count']==8;assert sum(e['purpose']=='NATIVE_MORPHOLOGY_MEASUREMENT' for e in r['edges'])==10;assert not r['canonical_pose_qualified'];assert all(e['direction_error_deg']<1e-12 for e in r['edges'])
def test_detached():
    s=fixture();s['parent_ids'][8]=-1;r=audit(s,list(range(19)),P,X,np.eye(3));assert r['direct_fk_candidate_count']==7;assert not r['edges'][7]['native_ancestry']
def test_anisotropic():
    s=fixture();s['independent_default_world'][5,0,0]=2;r=audit(s,list(range(19)),P,X,np.eye(3));assert not r['edges'][6]['parent_similarity'];assert r['direct_fk_candidate_count']==7
def test_missing():
    n=list(range(19));n[8]=None;r=audit(fixture(),n,P,X,np.eye(3));assert r['edges'][7]['direction_error_deg'] is None;assert r['direct_fk_candidate_count']==7
def test_cycle():
    s=fixture();s['parent_ids'][0]=4
    with pytest.raises(ValueError,match='TARGET_DOMAIN'):audit(s,list(range(19)),P,X,np.eye(3))
def test_reflection():
    with pytest.raises(ValueError,match='TARGET_DOMAIN'):audit(fixture(),list(range(19)),P,X,np.diag([-1.,1.,1.]))

def branch_fixture():
    l=np.repeat(np.eye(4)[None],4,axis=0); l[1,0,3]=1;l[2,1,3]=1
    w=l.copy();w[3]=w[1]@l[3]
    return dict(node_ids=[0,1,2,3],parent_ids=[-1,0,0,1],source_local=l,independent_default_world=w)

def test_fixed_zero_offset_helper():
    s=branch_fixture();r=branch(s,[0,3,2],[-1,0,0],[[0,0,0],[1,0,0],[-1,0,0]])['groups'][0]['pairs'][0]
    assert r['fixed_direct_offsets_under_rotation'] and r['exact_group_rotation_incompatible']
    assert r['single_rotation_max_direction_error_lower_bound_deg']==45

def test_matching_angle():
    r=branch(branch_fixture(),[0,3,2],[-1,0,0],[[0,0,0],[0,1,0],[-1,0,0]])['groups'][0]['pairs'][0]
    assert not r['exact_group_rotation_incompatible']

def test_branch_detached():
    r=branch(branch_fixture(),[1,3,2],[-1,0,0],[[0,0,0],[1,0,0],[0,1,0]])['groups'][0]['pairs'][0]
    assert not r['fixed_direct_offsets_under_rotation'] and r['source_angle_deg'] is None

def test_intermediate_offset():
    s=branch_fixture();s['source_local'][3,1,3]=.5;s['independent_default_world'][3]=s['independent_default_world'][1]@s['source_local'][3]
    r=branch(s,[0,3,2],[-1,0,0],[[0,0,0],[1,0,0],[0,1,0]])['groups'][0]['pairs'][0]
    assert not r['fixed_direct_offsets_under_rotation']

def test_world_drift():
    s=branch_fixture();s['independent_default_world'][1,0,3]+=1
    with pytest.raises(ValueError,match='WORLD_DRIFT'):branch(s,[0,3,2],[-1,0,0],np.eye(3))

def test_branch_cycle():
    s=branch_fixture();s['parent_ids'][0]=3
    with pytest.raises(ValueError,match='CYCLE'):branch(s,[0,3,2],[-1,0,0],np.eye(3))
