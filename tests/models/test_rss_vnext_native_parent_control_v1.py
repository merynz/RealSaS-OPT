import pytest
import torch
from models.rss_vnext.native_local_trs_pose_v1 import native_local_trs_worlds_v1
from models.rss_vnext.native_parent_control_v1 import (
    native_parent_rotation_control_v1,parent_rotation_delta_v1,parent_delta_in_chart_v1)


def test_native_parent_control_preserves_affine_chain_and_gradient():
    dt=torch.float64
    parents=(-1,0,1,0)
    t=torch.tensor([[0.,0.,0.],[0.,1.,0.],[1.,0.,0.],[0.,0.,1.]],dtype=dt)
    r=torch.tensor([[1.,0.,0.,0.,1.,0.]]*4,dtype=dt)
    s=torch.tensor([[2.,1.,.7],[1.,1.1,1.],[1.,1.,1.],[1.,1.,1.]],dtype=dt).log()
    axis=torch.tensor([0.,0.,1.],dtype=dt)
    angle=torch.tensor(.2,dtype=dt,requires_grad=True)
    old=native_local_trs_worlds_v1(parents,t,r,s)
    result=native_parent_rotation_control_v1(parents,t,r,s,action=1,axis_parent=axis,radians=angle)
    new=result["worlds"]
    C=parent_delta_in_chart_v1(old[0,:3,:3],parent_rotation_delta_v1(axis,angle))
    assert (C.T@C-torch.eye(3,dtype=dt)).abs().max()>.1
    pivot=old[1,:3,3]
    for j in (1,2):
        torch.testing.assert_close(new[j,:3,:3],C@old[j,:3,:3],atol=1e-12,rtol=0)
        torch.testing.assert_close(new[j,:3,3],pivot+C@(old[j,:3,3]-pivot),atol=1e-12,rtol=0)
    assert torch.equal(new[[0,3]],old[[0,3]])
    assert torch.equal(result["rotation6d"][[0,2,3]],r[[0,2,3]])
    new[2,1,3].backward()
    assert angle.grad is not None and angle.grad.abs()>0 and torch.isfinite(angle.grad)
    with pytest.raises(ValueError,match="CONTROL_DOMAIN"):
        native_parent_rotation_control_v1(parents,t,r,s,action=0,axis_parent=axis,radians=angle)
    with pytest.raises(ValueError,match="AXIS_DOMAIN"):
        parent_rotation_delta_v1(axis*2,angle)


def test_conjugation_not_rotation_projection():
    A=torch.diag(torch.tensor([1.,2.,3.],dtype=torch.float64))
    D=parent_rotation_delta_v1(torch.tensor([1.,0.,0.],dtype=A.dtype),torch.tensor(.4,dtype=A.dtype))
    C=parent_delta_in_chart_v1(A,D)
    torch.testing.assert_close(C@A,A@D,atol=1e-12,rtol=0)
    assert not torch.allclose(C.T@C,torch.eye(3,dtype=A.dtype))
    with pytest.raises(ValueError,match="AFFINE_DOMAIN"):
        parent_delta_in_chart_v1(A*0,D)
