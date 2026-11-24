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


def test_reviewed_role_metric_survives_failed_geometric_root_and_reordering():
    from models.axis.rig_program_model_v6 import (
        AXISRigProgramConfigV6,AXISSequenceV6,RigProgramEventV6,RigTokenKindV6,
    )
    from models.rss_vnext.axis_rollout_skin_correspondence_v1 import match_rollout_sequences_v1
    from models.rss_vnext.axis_rollout_pose_fk_v1 import role_addressed_rollout_pivot_loss_v1
    cfg=AXISRigProgramConfigV6(scene_dim=8)
    def make(rows):
        return AXISSequenceV6.from_events(
            [RigProgramEventV6(RigTokenKindV6.BOS)]+[
                RigProgramEventV6(RigTokenKindV6.JOINT,coord_indices=xyz,
                                  pointer_a=parent,pointer_b=role)
                for xyz,parent,role in rows],device=torch.device("cpu"))
    s=make([((128,128,128),-1,0),((150,128,128),0,1),
            ((100,128,128),0,2),((128,150,128),0,-1)])
    t=make([((210,128,128),-1,0),((90,128,128),0,2),
            ((180,128,128),0,1),((128,170,128),0,-1)])
    assert match_rollout_sequences_v1(s,t,cfg).matched_joint_count==0
    logits=torch.zeros(*t.kind_ids.shape,3,cfg.coord_bins,requires_grad=True)
    loss,report=role_addressed_rollout_pivot_loss_v1(
        s,t,cfg,logits,role_parents=(-1,0,0))
    assert report["rollout_role_matched_count"]==3
    assert report["rollout_role_emitted_pivot_max_error"]>.04
    loss.backward()
    assert bool((logits.grad[0,:3].abs().sum(dim=(-1,-2))>0).all())
    assert not bool(logits.grad[0,3:].any())


def test_role_metric_missing_role_is_coverage_not_negative():
    from models.axis.rig_program_model_v6 import (
        AXISRigProgramConfigV6,AXISSequenceV6,RigProgramEventV6,RigTokenKindV6,
    )
    from models.rss_vnext.axis_rollout_pose_fk_v1 import role_addressed_rollout_pivot_loss_v1
    cfg=AXISRigProgramConfigV6(scene_dim=8)
    def make(role):
        return AXISSequenceV6.from_events([
            RigProgramEventV6(RigTokenKindV6.BOS),
            RigProgramEventV6(RigTokenKindV6.JOINT,coord_indices=(128,128,128),
                              pointer_a=-1,pointer_b=role)
        ],device=torch.device("cpu"))
    source,student=make(0),make(-1)
    logits=torch.zeros(*student.kind_ids.shape,3,cfg.coord_bins,requires_grad=True)
    loss,report=role_addressed_rollout_pivot_loss_v1(
        source,student,cfg,logits,role_parents=(-1,))
    assert loss is None and report["rollout_role_matched_count"]==0
