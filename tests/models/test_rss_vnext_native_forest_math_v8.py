import torch
import pytest
from models.rss_vnext.native_indexed_chain_deformation_v1 import native_chain_groups_v1,native_rotation_probes_v1
from tools.truth_foundry.native_mechanical_teacher_binding_v1 import native_mechanical_support_v1,native_joint_translation_response_v1


def test_parent_first_forest_no_cross_root_chain_or_subtree():
    parents=(-1,0,1,-1,3,4)
    device=torch.device("cpu")
    assert native_chain_groups_v1(parents,device).tolist()==[0,1,1,2,3,3]
    assert native_chain_groups_v1((-1,0,1,1),device).tolist()==[0,1,2,3]
    with pytest.raises(ValueError,match="PARENT_DOMAIN"):
        native_chain_groups_v1((-1,2,1),device)
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[10.,0.,0.],[11.,0.,0.],[10.,1.,0.]])
    f=torch.tensor([[0,1,2],[3,4,5]])
    w=torch.eye(6)
    s=native_mechanical_support_v1(vertices=x,faces=f,native_skin=w,parents=parents)
    torch.testing.assert_close(s["subtree_skin_mass"],torch.tensor([.5,1/3,1/6,.5,1/3,1/6],dtype=torch.double))
    r=native_joint_translation_response_v1(vertices=x,faces=f,native_skin=w,parents=parents)
    torch.testing.assert_close(r["translation_mean"],torch.tensor([.5,1/3,1/6,.5,1/3,1/6],dtype=torch.double))
    torch.testing.assert_close(r["translation_rms"][[0,3]],torch.full((2,),2**-.5,dtype=torch.double))
    m=native_rotation_probes_v1(x,parents,7)
    # Roots rotate around their own pivots, not a shared invented root.
    for j in (0,3):
        torch.testing.assert_close(m[0,:,j,:3,:3]@x[j]+m[0,:,j,:3,3],x[j].expand(3,3))
