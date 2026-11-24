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
