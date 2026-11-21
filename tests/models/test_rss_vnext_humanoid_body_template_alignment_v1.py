from __future__ import annotations

from dataclasses import replace
import unittest

import torch

from models.rss_vnext.humanoid_body_template_alignment_v1 import (
    HumanoidBodyTemplateV1, HumanoidBodyTemplateAlignerV1,
    template_identity_v1, qualified_body_alignment_losses_v1,
)
from models.rss_vnext.contracts import RSSvNextConfig


def sample_template() -> HumanoidBodyTemplateV1:
    names=("pelvis","spine","shoulder_l","elbow_l","hand_l",
           "shoulder_r","elbow_r","hand_r")
    parents=(-1,0,1,2,3,1,5,6)
    xyz=(
        (0.0,-0.15,0.),(0.,0.1,0.),
        (-.22,.25,0.),(-.48,.18,0.),(-.7,.1,0.),
        (.22,.25,0.),(.48,.18,0.),(.7,.1,0.)
    )
    return HumanoidBodyTemplateV1(
        names,parents,xyz,template_identity_v1(names,parents,xyz),
    )


class HumanoidBodyTemplateAlignmentV1Tests(unittest.TestCase):
    def test_template_and_model_preserve_branches_with_live_gradients(self):
        t=sample_template()
        m=HumanoidBodyTemplateAlignerV1(
            template=t,vertex_width=8,hidden_width=16,heads=4,layers=2,
        )
        torch.manual_seed(53)
        xyz=torch.rand(1,24,3)*1.4-.7
        h=torch.randn(1,24,8,requires_grad=True)
        output=m(vertex_xyz=xyz,vertex_features=h)
        self.assertEqual(output.aligned_joint_xyz.shape,(1,8,3))
        self.assertEqual(output.body_joint_tokens.shape,(1,8,16))
        self.assertEqual(output.parents,t.parents)
        self.assertEqual(output.template_sha256,t.template_sha256)
        self.assertTrue(bool((output.aligned_joint_xyz.abs()<1).all()))
        # Source teacher is never forward input.
        teacher=torch.tensor(t.reference_xyz,dtype=torch.float32)[None]
        mask=torch.ones((1,8),dtype=torch.bool)
        losses=qualified_body_alignment_losses_v1(
            output,source_body_joint_xyz=teacher,
            source_joint_mask=mask,template=t,
        )
        self.assertGreaterEqual(float(losses["transverse_projection"]),0)
        (losses["total"] + output.body_joint_tokens.square().mean()).backward()
        self.assertGreater(float(h.grad.abs().sum()),0)
        self.assertGreater(float(m.xyz_head[-1].weight.grad.abs().sum()),0)

    def test_source_missing_or_template_drift_rejected(self):
        t=sample_template()
        m=HumanoidBodyTemplateAlignerV1(
            template=t,vertex_width=4,hidden_width=8,heads=2,layers=1,
        )
        o=m(vertex_xyz=torch.zeros(1,5,3),
            vertex_features=torch.randn(1,5,4))
        with self.assertRaisesRegex(ValueError,"SOURCE_DOMAIN_INVALID"):
            qualified_body_alignment_losses_v1(
                o,source_body_joint_xyz=torch.zeros(1,7,3),
                source_joint_mask=torch.ones(1,7,dtype=torch.bool),template=t,
            )
        with self.assertRaisesRegex(ValueError,"TEMPLATE_DIGEST_MISMATCH"):
            replace(t,parents=(-1,0,0,2,3,1,5,6)).validate()

    def test_config_rejects_wrong_template_identity(self):
        t=sample_template()
        cfg=replace(
            RSSvNextConfig.tiny_for_test(),
            humanoid_body_template_joint_names=t.joint_names,
            humanoid_body_template_parents=t.parents,
            humanoid_body_template_reference_xyz=t.reference_xyz,
            humanoid_body_template_sha256=t.template_sha256,
        )
        cfg.validate()
        with self.assertRaisesRegex(ValueError,"BODY_TEMPLATE_HASH_DRIFT"):
            replace(cfg,humanoid_body_template_sha256="0"*64).validate()

    def test_no_implicit_generation_from_unsupported_geometry(self):
        t=sample_template()
        m=HumanoidBodyTemplateAlignerV1(
            template=t,vertex_width=4,hidden_width=8,heads=2,layers=1,
        )
        with self.assertRaisesRegex(ValueError,"MSTAR_DOMAIN_INVALID"):
            m(vertex_xyz=torch.full((1,5,3),2.0),
              vertex_features=torch.ones(1,5,4))
        # No unspecified source mesh or native rig can become an
        # optional template without explicit hash-qualified topology.
        with self.assertRaisesRegex(ValueError,"PARENT_TOPOLOGY_INVALID"):
            template_identity_v1(("pelvis","hand"),(-1,-1),
                                 ((0.,0.,0.),(.5,0.,0.)))


if __name__=="__main__":
    unittest.main()
