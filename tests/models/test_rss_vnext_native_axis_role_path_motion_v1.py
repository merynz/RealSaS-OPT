import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tools.truth_foundry.native_axis_role_path_motion_v1 import native_role_path_motion_v1

def case():
    p=(-1,0,1,0); ids=np.array([0,-1,1,2]); rp=(-1,0,1)
    t=np.zeros((4,4,3));t[:,1:]=[[.2,.3,0],[.1,.5,0],[0,-.2,0]];t[2,1,1]+=.1
    v=np.zeros((4,4,3));v[2,1]=[.2,.3,0];v[2,2]=[.3,0,.1];v[3,1]=[0,1,0]
    r=Rotation.from_rotvec(v.reshape(-1,3)).as_matrix().reshape(4,4,3,3);r=np.concatenate((r[...,0],r[...,1]),axis=-1)
    s=np.zeros_like(t);s[2,1]=[.1,-.1,.2];s[:,0]=[.2,-.4,.1]
    return p,t,r,s,ids,rp,['default','clip:0:t:0','clip:0:t:1','clip:1:t:0']

def test_exact_affine_telescoping():
    q=native_role_path_motion_v1(*case());a,b=q['rows'];assert q['pairs']==[(1,2)]
    assert a['path']==(1,2) and a['intermediate_roles']==(-1,)
    assert a['delta_max_abs']<1e-12 and a['fk_max_abs']<1e-12
    assert np.all(np.linalg.norm(a['channel_delta'][0,0],axis=(1,2))>0)
    assert b['status']=='NOT_ANCESTOR' and not q['physical_dof_qualified']

def test_missing_role():
    args=list(case());args[4]=np.array([0,-1,-1,2]);q=native_role_path_motion_v1(*args);assert all(r['status']=='MISSING_ROLE' for r in q['rows'])

def test_duplicate_roles_and_invalid_graph():
    args=list(case());args[4]=np.array([0,0,1,2]);
    with pytest.raises(ValueError,match='DOMAIN'):native_role_path_motion_v1(*args)
    args=list(case());args[0]=(-1,2,1,0)
    with pytest.raises(ValueError,match='DOMAIN'):native_role_path_motion_v1(*args)

def test_no_consecutive_samples():
    args=list(case());args[-1]=['default','clip:0:t:0','clip:1:t:0','clip:2:t:0'];q=native_role_path_motion_v1(*args);assert q['rows'][0]['channel_delta'].shape==(0,2,3,4,4)
