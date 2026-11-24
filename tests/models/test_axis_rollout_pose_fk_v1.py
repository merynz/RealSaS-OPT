import torch
from models.rss_vnext.axis_rollout_pose_fk_v1 import (
    qualified_rotation_pose_mask_v1,replay_rotation_actions_on_student_v1,
)
from models.rss_vnext.animation_ready_mesh import posed_lbs_from_joint_matrices


def _fixture():
    pivots=torch.tensor([[0.,0.,0.],[1.,0.,0.]])
    m=torch.eye(4).repeat(1,2,1,1)
    m[0,1,:3,:3]=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    m[0,1,:3,3]=torch.tensor([1.,-1.,0.])
    return pivots,m


def test_source_rotation_replay_and_student_pivot_gradient():
    source,m=_fixture()
    parents=(-1,0)
    assert qualified_rotation_pose_mask_v1(m,source,parents,tolerance=1.e-5).all()
    torch.testing.assert_close(replay_rotation_actions_on_student_v1(m,source,source,parents),m)
    student=torch.tensor([[0.,0.,0.],[1.2,0.,0.]],requires_grad=True)
    matrices=replay_rotation_actions_on_student_v1(m,source,student,parents)
    xyz=torch.tensor([[[2.,0.,0.]]])
    skin=torch.tensor([[[0.,1.]]],requires_grad=True)
    actual=posed_lbs_from_joint_matrices(xyz,skin,matrices[None])
    target=posed_lbs_from_joint_matrices(xyz,skin.detach(),m[None])
    loss=(actual-target).square().sum()
    assert loss>0
    loss.backward()
    assert student.grad[1].abs().sum()>0
    assert skin.grad.abs().sum()>0


def test_reject_nonrigid_and_unexplained_child_translation():
    source,m=_fixture()
    bad=m.repeat(3,1,1,1)
    bad[1,1,0,0]=2.
    bad[2,1,0,3]+=.1
    assert qualified_rotation_pose_mask_v1(bad,source,(-1,0),tolerance=1.e-5).tolist()==[True,False,False]
