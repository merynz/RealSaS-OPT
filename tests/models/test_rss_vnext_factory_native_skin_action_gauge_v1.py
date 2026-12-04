import pytest
import torch
from tools.truth_foundry.native_skin_action_gauge_v1 import (
    inspect_common_skin_action_scale_v1, native_indexed_source_action_replay_v1)


def test_common_units_vs_joint_dependent_scale_and_inactive_rows():
    g=torch.eye(4,dtype=torch.double).repeat(2,3,1,1)
    g[:,:,:3,:3]*=2
    g[:,2,:3,:3]*=100
    i=torch.eye(4,dtype=torch.double).repeat(3,1,1)
    active=torch.tensor([True,True,False])
    r=inspect_common_skin_action_scale_v1(g,i,active)
    assert r["common_similarity_compatible"] and r["minimax_common_scale"]==2.
    assert not r["teacher_admission"] and not r["source_modified"]
    g[:,1,:3,:3]*=1.5
    r=inspect_common_skin_action_scale_v1(g,i,active)
    assert not r["common_similarity_compatible"]
    assert r["singular_ratio"]==1.5
    assert r["minimax_relative_singular_error"]==pytest.approx(.2)
    g[:,1,:3,:3]=g[:,0,:3,:3]
    g[1,1,0,0]=-2
    r=inspect_common_skin_action_scale_v1(g,i,active)
    assert not r["orientation_preserving"] and not r["common_similarity_compatible"]


def test_replay_does_not_promote_affine_action_to_rigid_authority():
    v=torch.tensor([[1.,0.,0.],[0.,1.,0.]],dtype=torch.double)
    w=torch.tensor([[.5,.5],[0.,1.]],dtype=torch.double)
    m=torch.eye(4,dtype=torch.double).repeat(1,2,1,1)
    m[0,1,:3,:3]*=3
    y=torch.tensor([[[2.,0.,0.],[0.,3.,0.]]],dtype=torch.double)
    report=native_indexed_source_action_replay_v1(v,w,m,y,max_abs_error=1e-9)
    assert report["numeric_replay_compatible"] and not report["teacher_admission"]
    assert not inspect_common_skin_action_scale_v1(m,torch.eye(4,dtype=torch.double).repeat(2,1,1),
        torch.ones(2,dtype=torch.bool))["common_similarity_compatible"]
    assert not native_indexed_source_action_replay_v1(v,w,m,y+1,max_abs_error=1e-9)["numeric_replay_compatible"]
