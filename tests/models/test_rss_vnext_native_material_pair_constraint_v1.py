import torch
import pytest
from models.rss_vnext.native_local_trs_pose_v1 import native_local_trs_worlds_v1
from models.rss_vnext.native_parent_control_v1 import native_parent_frame_trial_v1
from models.rss_vnext.animation_ready_mesh import posed_lbs_from_joint_matrices
from models.rss_vnext.native_material_pair_constraint_v1 import (
    native_material_pair_points_v1,native_material_pair_gap_v1,native_material_pair_goal_residual_v1)


def test_material_pair_exact_corner_skin_then_interpolate_and_affine_gap():
    d=torch.float64
    parents=(-1,0,0)
    t=torch.tensor([[0.,0.,0.],[0.,1.,0.],[1.,0.,0.]],dtype=d)
    r=torch.tensor([[1.,0.,0.,0.,1.,0.]]*3,dtype=d)
    s=torch.tensor([[2.,1.,.7],[1.,1.,1.],[1.,1.,1.]],dtype=d).log()
    W=native_local_trs_worlds_v1(parents,t,r,s)[None]
    ib=torch.linalg.inv(W[0])
    x=torch.tensor([[0.,1.,0.],[1.,1.,0.],[0.,1.,1.],
        [0.,1.1,0.],[1.,1.1,0.],[0.,1.1,1.]],dtype=d)
    skin=torch.tensor([[0.,1.,0.],[0.,.5,.5],[0.,1.,0.],
        [0.,0.,1.],[0.,1.,0.],[0.,0.,1.]],dtype=d)
    f=torch.arange(6).reshape(2,3);pairs=torch.tensor([[0,1]])
    b=torch.tensor([[[.2,.3,.5],[.5,.25,.25]]],dtype=d)
    off=torch.tensor([.3,.2,-.1],dtype=d)
    p=native_material_pair_points_v1(x,skin,W,ib,f,pairs,b,off)
    anchor=torch.tensor([1]);goal=native_material_pair_gap_v1(p,W,anchor)["anchor_local_gap"][0]
    a=torch.tensor(.3,dtype=d,requires_grad=True)
    basis=torch.tensor([[0.,0.,0.,0.,0.,0.],[0.,0.,1.,1.,0.,0.],
        [0.,0.,0.,0.,0.,0.]],dtype=d)
    trial=native_parent_frame_trial_v1(parents,t,r,s,parent_control_frame_6d=basis,
        reviewed_candidate_mask=torch.tensor([False,True,False]),action=1,radians=a)
    wn=trial["worlds"][None]
    q=native_material_pair_points_v1(x,skin,wn,ib,f,pairs,b,off)
    full=posed_lbs_from_joint_matrices(x[None],skin[None],(wn@ib)[None])[0]+off
    expected=(full[:,f[pairs]]*b[None,...,None]).sum(-2)
    torch.testing.assert_close(q,expected,atol=1e-12,rtol=0)
    # Incorrect averaging of skin and XYZ before LBS is generally wrong.
    xavg=(x[f[pairs]]*b[...,None]).sum(-2).reshape(1,2,3)
    wavg=(skin[f[pairs]]*b[...,None]).sum(-2).reshape(1,2,3)
    wrong=posed_lbs_from_joint_matrices(xavg,wavg,(wn@ib)[None])[0].reshape_as(q)+off
    assert (wrong-q).abs().max()>1e-4
    out=native_material_pair_goal_residual_v1(q,wn,anchor,target_local_gap=goal,
        reviewed_goal_mask=torch.tensor([True]))
    assert out["residual"].norm()>0 and not out["physical_constraint_qualified"]
    out["residual"].square().sum().backward()
    assert torch.isfinite(a.grad) and a.grad.abs()>0
    with pytest.raises(ValueError,match="GOAL_REVIEW_HOLD"):
        native_material_pair_goal_residual_v1(q,wn,anchor,target_local_gap=goal,
            reviewed_goal_mask=torch.tensor([False]))


def test_same_affine_carrier_preserves_nonzero_local_gap():
    d=torch.float64
    A=torch.tensor([[2.,.3,0.],[0.,1.,0.],[0.,0.,.7]],dtype=d)
    W=torch.eye(4,dtype=d).repeat(2,1,1,1)
    W[1,0,:3,:3]=A
    p=torch.tensor([[[[.1,.2,.3],[0.,0.,0.]]]],dtype=d).repeat(2,1,1,1)
    p[1]=p[1]@A.T
    anchor=torch.tensor([0])
    target=native_material_pair_gap_v1(p,W,anchor)["anchor_local_gap"][0]
    result=native_material_pair_goal_residual_v1(p,W,anchor,target_local_gap=target,
        reviewed_goal_mask=torch.tensor([True]))
    torch.testing.assert_close(result["residual"],torch.zeros_like(result["residual"]),atol=1e-12,rtol=0)
    W[1,0,0,0]=0
    with pytest.raises(ValueError,match="AFFINE_HOLD"):
        native_material_pair_gap_v1(p,W,anchor)
