import pytest
import torch

from models.rss_vnext.axis_rollout_skin_correspondence_v1 import (
    match_rollout_joint_graph_v1,rollout_skin_column_view_v1,
)


def test_rollout_reordered_siblings_keep_skin_column_meaning():
    xyz=torch.tensor([[0.,0.,0.],[.3,0.,0.],[-.3,0.,0.],[.5,0.,0.]])
    order=[0,2,1,3]
    roles=torch.tensor([0,-1,-1,-1])
    court=match_rollout_joint_graph_v1(
        xyz,(-1,0,0,1),roles,xyz[order],(-1,0,0,2),roles[order])
    assert court.source_to_student==(0,2,1,3)
    logits=torch.randn(2,4,requires_grad=True)
    skin=rollout_skin_column_view_v1(logits,court)
    torch.testing.assert_close(skin,logits[:,order])
    skin[:,1].sum().backward()
    assert (logits.grad[:,2]==1).all()
    assert (logits.grad[:,1]==0).all()


@pytest.mark.parametrize("mode",["missing","wrong_parent","ambiguous","wrong_role"])
def test_rollout_abstains_on_unqualified_correspondence(mode):
    xyz=torch.tensor([[0.,0.,0.],[.3,0.,0.],[-.3,0.,0.]])
    roles=torch.tensor([0,-1,-1])
    target=xyz.clone()
    parents=(-1,0,0)
    tr=roles.clone()
    if mode=="missing":
        target=target[:2]; parents=(-1,0); tr=tr[:2]
    elif mode=="wrong_parent":
        parents=(-1,0,1)
    elif mode=="ambiguous":
        xyz[2]=xyz[1]; target[2]=target[1]
    else:
        tr[1]=2
    court=match_rollout_joint_graph_v1(xyz,(-1,0,0),roles,target,parents,tr)
    assert court.source_to_student is None
    with pytest.raises(ValueError,match="UNQUALIFIED"):
        rollout_skin_column_view_v1(torch.zeros(1,len(parents)),court)


def test_partial_rollout_absolute_matched_mass_and_coverage():
    from models.rss_vnext.axis_rollout_skin_correspondence_v1 import partial_rollout_skin_loss_v1
    xyz=torch.tensor([[0.,0.,0.],[.3,0.,0.],[-.3,0.,0.]])
    roles=torch.tensor([0,-1,-1])
    court=match_rollout_joint_graph_v1(
        xyz,(-1,0,0),roles,xyz[:2],(-1,0),roles[:2])
    assert court.source_to_student is None
    assert court.matched_pairs==((0,0),(1,1))
    # Missing joint owns the second sample. First sample has small but
    # nonzero unmatched mass: do not renormalize the two GT columns.
    gt=torch.tensor([[[.5,.48,.02],[0.,0.,1.]]])
    pred=torch.tensor([[[.6,.4],[.7,.3]]],requires_grad=True)
    mass=torch.tensor([.25,.75])
    loss,cov,influence=partial_rollout_skin_loss_v1(
        target=gt,dense=pred,sparse=pred,mass=mass,court=court,
        kl_weight=1.,l1_weight=1.)
    assert loss is not None and loss>0
    torch.testing.assert_close(cov,torch.tensor(.25))
    torch.testing.assert_close(influence,torch.tensor(.245))
    loss.backward()
    assert pred.grad[0,0].abs().sum()>0
    assert pred.grad[0,1].abs().sum()==0
    single,_,_=partial_rollout_skin_loss_v1(
        target=gt[:,:1],dense=pred[:,:1],sparse=pred[:,:1],
        mass=mass[:1],court=court,kl_weight=1.,l1_weight=1.)
    torch.testing.assert_close(loss,.25*single)


def test_partial_rollout_no_covered_samples_abstains():
    from models.rss_vnext.axis_rollout_skin_correspondence_v1 import partial_rollout_skin_loss_v1
    xyz=torch.tensor([[0.,0.,0.],[.3,0.,0.]])
    roles=torch.tensor([0,-1])
    court=match_rollout_joint_graph_v1(
        xyz,(-1,0),roles,xyz[:1],(-1,),roles[:1])
    pred=torch.ones(1,1,1,requires_grad=True)
    loss,cov,influence=partial_rollout_skin_loss_v1(
        target=torch.tensor([[[0.,1.]]]),dense=pred,sparse=pred,
        mass=torch.ones(1),court=court,kl_weight=1.,l1_weight=1.)
    assert loss is None and cov==0 and influence==0


def test_partial_rollout_extra_student_column_has_no_direct_target():
    from models.rss_vnext.axis_rollout_skin_correspondence_v1 import partial_rollout_skin_loss_v1
    xyz=torch.tensor([[0.,0.,0.],[.3,0.,0.],[-.3,0.,0.]])
    roles=torch.tensor([0,-1,-1])
    court=match_rollout_joint_graph_v1(
        xyz[:2],(-1,0),roles[:2],xyz,(-1,0,0),roles)
    assert court.source_to_student is None
    pred=torch.tensor([[[.4,.4,.2]]],requires_grad=True)
    loss,_,_=partial_rollout_skin_loss_v1(
        target=torch.tensor([[[.5,.5]]]),dense=pred,sparse=pred,
        mass=torch.ones(1),court=court,kl_weight=1.,l1_weight=1.)
    loss.backward()
    assert pred.grad[0,0,2]==0
    assert pred.grad[0,0,:2].abs().sum()>0
