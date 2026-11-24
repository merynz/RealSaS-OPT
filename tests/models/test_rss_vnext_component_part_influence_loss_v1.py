from __future__ import annotations

import pytest
import torch

from models.rss_vnext.axis_mechanical_part_graph_v1 import AXISMechanicalPartGraphV1
from models.rss_vnext.component_part_influence_loss_v1 import component_part_influence_loss_v1


def fixture():
    # Two disjoint components of the same potential semantic category.
    # Shared root stays residual, two distinct declared PARTs do not merge.
    xyz=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                      [0.,0.,2.],[1.,0.,2.],[0.,1.,2.]])
    faces=torch.tensor([[0,1,2],[3,4,5]])
    components=torch.tensor([8,8,8,2,2,2])
    graph=AXISMechanicalPartGraphV1(
        part_by_chain=(0,1),chain_paths=((0,1),(0,2)),
        joint_group_ids=torch.tensor([-1,0,1]),declared_part_count=2,
        unknown_joint_count=1,
    )
    source=torch.tensor([[[.2,.8,0.]]*3+[[.2,0.,.8]]*3])
    mask=torch.ones((1,6),dtype=torch.bool)
    return xyz,faces,components,graph,source,mask


def test_component_part_swap_is_visible_even_when_global_mass_is_equal():
    xyz,faces,ids,graph,source,mask=fixture()
    kwargs=dict(source_skin=source,vertex_xyz=xyz,faces=faces,
                component_ids=ids,qualified_vertex_mask=mask,part_graph=graph)
    exact=component_part_influence_loss_v1(predicted_skin=source,**kwargs)
    assert exact.loss.item()==pytest.approx(0.)
    torch.testing.assert_close(exact.source_mass,torch.tensor([[0.,.8,.2],[.8,0.,.2]]))
    swapped=source.flip(1).clone().requires_grad_()
    wrong=component_part_influence_loss_v1(predicted_skin=swapped,**kwargs)
    torch.testing.assert_close(source.sum(1),swapped.sum(1))
    assert wrong.loss.item()>1.
    wrong.loss.backward()
    assert swapped.grad.abs().sum()>0


def test_missing_support_is_masked_and_geometry_does_not_optimize_the_measure():
    xyz,faces,ids,graph,source,mask=fixture()
    xyz.requires_grad_()
    mask[0,0]=False
    student=source.clone()
    student[0,0]=torch.tensor([.2,0.,.8])
    student.requires_grad_()
    result=component_part_influence_loss_v1(
        predicted_skin=student,source_skin=source,vertex_xyz=xyz,faces=faces,
        component_ids=ids,qualified_vertex_mask=mask,part_graph=graph,
    )
    assert result.loss.item()==pytest.approx(0.)
    torch.testing.assert_close(result.qualified_area_fraction,torch.tensor([1.,2./3.]))
    result.loss.backward()
    assert xyz.grad is None
    assert student.grad[0,0].abs().sum()==0
    ids[0]=2
    with pytest.raises(ValueError,match="CROSS_COMPONENT_FACE"):
        component_part_influence_loss_v1(
            predicted_skin=student,source_skin=source,vertex_xyz=xyz,faces=faces,
            component_ids=ids,qualified_vertex_mask=mask,part_graph=graph,
        )
