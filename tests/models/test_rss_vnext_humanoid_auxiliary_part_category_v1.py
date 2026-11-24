from __future__ import annotations

import pytest
import torch

from models.rss_vnext.axis_mechanical_part_graph_v1 import (
    AXISMechanicalPartGraphV1,
)
from models.rss_vnext.humanoid_auxiliary_chain_owner_v1 import (
    qualified_humanoid_part_category_loss_v1,
)


def _fixture(*,conflict=False,unowned=False):
    logits=torch.tensor([[
        [3.,0.,0.,0.],[3.,0.,0.,0.],
        [0.,3.,0.,0.],[0.,3.,0.,0.],
    ]],requires_grad=True)
    labels=torch.tensor([[0,0,1,2 if conflict else 1]])
    mask=torch.tensor([[False,False,True,True]])
    groups=torch.tensor([-1,-1,0,-1 if unowned else 0])
    part=AXISMechanicalPartGraphV1(
        part_by_chain=(0,),chain_paths=((1,2,3),),
        joint_group_ids=groups,declared_part_count=1,
        unknown_joint_count=int((groups<0).sum()),
    )
    return logits,labels,mask,part


def test_native_part_class_loss_reaches_joint_owner_logits():
    logits,labels,mask,part=_fixture()
    result=qualified_humanoid_part_category_loss_v1(
        category_logits=logits,source_joint_category_ids=labels,
        source_joint_category_mask=mask,part_graph=part,
        body_joint_count=2,category_count=3,
    )
    assert result.qualified_part_count==1
    assert result.qualified_joint_count==2
    result.loss.backward()
    assert logits.grad is not None
    assert float(logits.grad.abs().sum())>0.


def test_conflicting_native_joint_families_cannot_train_one_part():
    logits,labels,mask,part=_fixture(conflict=True)
    with pytest.raises(ValueError,match="MULTI_CATEGORY_SOURCE_CONFLICT"):
        qualified_humanoid_part_category_loss_v1(
            category_logits=logits,source_joint_category_ids=labels,
            source_joint_category_mask=mask,part_graph=part,
            body_joint_count=2,category_count=3,
        )


def test_native_label_without_part_is_not_silently_dropped():
    logits,labels,mask,part=_fixture(unowned=True)
    with pytest.raises(ValueError,match="UNOWNED_AUX_JOINT"):
        qualified_humanoid_part_category_loss_v1(
            category_logits=logits,source_joint_category_ids=labels,
            source_joint_category_mask=mask,part_graph=part,
            body_joint_count=2,category_count=3,
        )


def test_v2_auxiliary_joint_before_body_reference_count_is_not_dropped():
    # Causal order can interleave deform helpers, AUX branches and BODY
    # role anchors. Only source AUX qualification and actual role addresses
    # establish the loss domain, not the template reference count.
    logits=torch.randn(1,6,4,requires_grad=True)
    labels=torch.tensor([[0,1,0,0,1,0]])
    mask=torch.tensor([[False,True,False,False,True,False]])
    body_roles=torch.tensor([[True,False,True,False,False,True]])
    groups=torch.tensor([-1,0,-1,-1,0,-1])
    part=AXISMechanicalPartGraphV1(
        part_by_chain=(0,),chain_paths=((1,4),),
        joint_group_ids=groups,declared_part_count=1,unknown_joint_count=4,
    )
    result=qualified_humanoid_part_category_loss_v1(
        category_logits=logits,source_joint_category_ids=labels,
        source_joint_category_mask=mask,part_graph=part,
        body_joint_count=None,category_count=3,body_role_joint_mask=body_roles,
    )
    assert result.qualified_joint_count==2
    result.loss.backward()
    assert logits.grad[0,1].abs().sum()>0
    assert logits.grad[0,4].abs().sum()>0
    assert logits.grad[0,3].abs().sum()==0
    with pytest.raises(ValueError,match="BODY_AUX_SOURCE_CONFLICT"):
        qualified_humanoid_part_category_loss_v1(
            category_logits=logits,source_joint_category_ids=labels,
            source_joint_category_mask=mask|body_roles,part_graph=part,
            body_joint_count=None,category_count=3,body_role_joint_mask=body_roles,
        )


def test_unknown_chain_skin_group_cannot_certify_a_declared_part():
    logits,labels,mask,_=_fixture()
    part=AXISMechanicalPartGraphV1(
        part_by_chain=(-1,),chain_paths=((1,2,3),),
        joint_group_ids=torch.tensor([-1,0,0,0]),
        declared_part_count=0,unknown_joint_count=1,
    )
    with pytest.raises(ValueError,match="UNDECLARED_AUX_JOINT"):
        qualified_humanoid_part_category_loss_v1(
            category_logits=logits,source_joint_category_ids=labels,
            source_joint_category_mask=mask,part_graph=part,
            body_joint_count=2,category_count=3,
        )
