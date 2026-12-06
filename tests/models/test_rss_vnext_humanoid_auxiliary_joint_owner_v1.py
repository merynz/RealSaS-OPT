from __future__ import annotations

import unittest
import torch

from models.rss_vnext.humanoid_auxiliary_joint_owner_v1 import (
    HumanoidAuxiliaryJointOwnerHeadV1,
)


class HumanoidAuxiliaryJointOwnerTests(unittest.TestCase):
    def test_aux_only_and_chain_semantics_gradients(self):
        torch.manual_seed(641)
        head=HumanoidAuxiliaryJointOwnerHeadV1(
            joint_width=16,category_width=8,
            auxiliary_category_mask=(False,True,True,True),
        )
        joints=torch.randn(1,10,16,requires_grad=True)
        # Predicted-only semantic category context from *the model*, not
        # a source truth tensor used as a forward input.
        cats=torch.randn(1,4,8,requires_grad=True)
        proposal=head(joint_hidden=joints,predicted_category_context=cats)
        self.assertEqual(proposal.category_logits.shape,(1,10,5))
        self.assertTrue(bool((proposal.category_logits[...,:1]<-1000).all()))
        labels=torch.tensor([[-1,-1,-1,2,2,2,1,1,3,3]],dtype=torch.long)
        mask=labels>=0
        loss=head.qualified_joint_label_loss(
            proposal,source_auxiliary_joint_category_ids=labels,
            source_auxiliary_joint_mask=mask,
        )
        loss.backward()
        self.assertGreater(float(joints.grad.abs().sum()),0)
        self.assertGreater(float(cats.grad.abs().sum()),0)
        self.assertGreater(float(head.joint_query[1].weight.grad.abs().sum()),0)
        self.assertGreater(float(head.category_key[1].weight.grad.abs().sum()),0)

    def test_body_and_unknown_cannot_be_positive_aux_truth(self):
        head=HumanoidAuxiliaryJointOwnerHeadV1(
            joint_width=8,category_width=8,
            auxiliary_category_mask=(False,True),
        )
        p=head(joint_hidden=torch.zeros(1,3,8),
               predicted_category_context=torch.zeros(1,2,8))
        with self.assertRaisesRegex(ValueError,"CATEGORY_UNKNOWN"):
            head.qualified_joint_label_loss(
                p,source_auxiliary_joint_category_ids=torch.tensor([[0,-1,-1]]),
                source_auxiliary_joint_mask=torch.tensor([[True,False,False]]),
            )
        with self.assertRaisesRegex(ValueError,"CATEGORY_UNKNOWN"):
            head.qualified_joint_label_loss(
                p,source_auxiliary_joint_category_ids=torch.tensor([[-1,2,-1]]),
                source_auxiliary_joint_mask=torch.tensor([[False,True,False]]),
            )
        with self.assertRaisesRegex(ValueError,"SOURCE_MASK_INVALID"):
            head.qualified_joint_label_loss(
                p,source_auxiliary_joint_category_ids=torch.full((1,3),-1),
                source_auxiliary_joint_mask=torch.zeros(1,3,dtype=torch.bool),
            )

    def test_invalid_taxonomy_has_no_auxiliary_target(self):
        with self.assertRaisesRegex(ValueError,"CONFIG_INVALID"):
            HumanoidAuxiliaryJointOwnerHeadV1(
                joint_width=8,category_width=8,
                auxiliary_category_mask=(False,False),
            )


if __name__=="__main__":
    unittest.main()


def test_independent_joint_functions_coexist_and_unknown_has_zero_gradient():
    from models.rss_vnext.humanoid_auxiliary_joint_owner_v1 import masked_joint_function_loss_v1
    head=HumanoidAuxiliaryJointOwnerHeadV1(joint_width=8,category_width=8,
        auxiliary_category_mask=(False,True),function_enabled=True)
    h=torch.randn(1,3,8,requires_grad=True)
    p=head(joint_hidden=h,predicted_category_context=torch.randn(1,2,8))
    logits=p.function_logits;logits.retain_grad()
    known=torch.tensor([[[True,True,False],[False,False,False],[False,True,True]]])
    present=torch.tensor([[[True,True,False],[False,False,False],[False,False,True]]])
    loss=masked_joint_function_loss_v1(logits,present,known)
    loss.backward()
    assert torch.equal(logits.grad[~known],torch.zeros_like(logits.grad[~known]))
    assert bool((logits.grad[known].abs()>0).all())
    assert h.grad[0,0].abs().sum()>0
    assert p.category_logits[0,0,0]<-1000 # BODY morphology mask doesn't mask function
