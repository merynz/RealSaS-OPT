"""V126 diagnostic contract; no teacher/production admission."""
import numpy as np
import torch
from models.rss_vnext.experts.mira.mechanical_pose_loss_v126 import (
    fit_pose_domain_v126, pose_error_v126, hard_forward_skin_v126, pose_terms_v126,
)
from models.rss_vnext.experts.mira.native_joint_field_v123 import decode_native_joint_field_v123


def test_v126_excludes_reference_and_held_state_even_if_fit_contains_them():
    w=np.tile(np.eye(4),(4,2,1,1))
    w[1,1,0,3]=2.
    w[2,1,0,3]=99.
    z=dict(state_ids=np.array(['ref','fit','held','unused']),
           fit_ids=np.array(['ref','fit','held']),holdout_ids=np.array(['held']),
           reference_index=0,world_source=w,inverse_bind_source=np.tile(np.eye(4),(2,1,1)),
           bind_xyz_source=np.zeros((2,3)))
    m,b,record=fit_pose_domain_v126(z,torch.device('cpu'))
    assert record['fit_ids']==['fit'] and record['excluded_fit_ids']==['ref','held']
    assert m.shape==(1,2,3,4) and m[0,1,0,3]==2.
    t=torch.tensor([[1.,0.],[0.,1.]])
    p=torch.tensor([[0.,1.],[0.,1.]])
    torch.testing.assert_close(pose_error_v126(p,t,m,b),torch.tensor([[4.,0.]]))
    assert pose_error_v126(t,t,m,b).abs().max()==0


def test_v126_hard_forward_pose_loss_has_support_and_magnitude_gradient():
    s=torch.tensor([[-1.,1.]],requires_grad=True)
    w=torch.tensor([[0.1,0.2]],requires_grad=True)
    t=torch.tensor([[1.,0.]])
    m=torch.eye(4).repeat(1,2,1,1)[:,:,:3,:].clone()
    m[0,1,0,3]=2.
    b=torch.tensor([[0.,0.,0.,1.]])
    hard=hard_forward_skin_v126(s,w,decode_native_joint_field_v123)
    expected=decode_native_joint_field_v123(s,w)[0]
    assert torch.equal(hard,expected)
    mean,tail=pose_terms_v126(s,w,t,m,b,decode_native_joint_field_v123)
    torch.testing.assert_close(mean,torch.tensor(4.))
    (mean+tail).backward()
    for x in (s,w):
        assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.norm()>0
