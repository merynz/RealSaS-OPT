from __future__ import annotations

from dataclasses import replace
import unittest

import torch

from models.rss_vnext.humanoid_semantic_auxiliary_v1 import (
    HumanoidAuxiliarySemanticFieldV1,
    humanoid_taxonomy_sha256_v1,
)
from models.rss_vnext.contracts import RSSvNextConfig


class HumanoidSemanticAuxiliaryV1Tests(unittest.TestCase):
    def _head(self):
        labels = ("body_core", "cape", "wing", "tail")
        kinds = ("BODY", "AUXILIARY", "AUXILIARY", "AUXILIARY")
        digest = humanoid_taxonomy_sha256_v1(labels, kinds)
        return HumanoidAuxiliarySemanticFieldV1(
            vertex_width=8, hidden_width=16,
            labels=labels, kinds=kinds, taxonomy_sha256=digest,
        )

    def test_shape_training_and_predicted_only_context_gradients(self):
        torch.manual_seed(31)
        model = self._head()
        vertices = torch.randn(1, 8, 8, requires_grad=True)
        out = model(vertices)
        self.assertEqual(out.vertex_logits.shape, (1, 8, 5))
        self.assertEqual(out.category_context.shape, (1, 4, 8))
        self.assertEqual(out.category_mass.shape, (1, 4))
        self.assertTrue(torch.isfinite(out.category_context).all())
        # A teacher is *never* passed to forward or AXIS context. The
        # independently source-qualified targets only affect the loss.
        labels = torch.tensor([[0, 0, 1, 1, 2, 2, 3, -1]], dtype=torch.long)
        masks = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.bool)
        loss = model.source_qualified_loss(out, labels, masks)
        # Both classifier and category context must remain trainable.
        (loss + out.category_context.square().sum()).backward()
        self.assertGreater(float(vertices.grad.abs().sum()), 0)
        self.assertGreater(
            float(model.classifier[-1].weight.grad.abs().sum()), 0
        )
        self.assertGreater(float(model.label_embedding.grad.abs().sum()), 0)

    def test_same_class_components_keep_separate_predicted_context_and_gradients(self):
        torch.manual_seed(732)
        head=self._head()
        # Four separate component instances, all with a predicted WING
        # posterior, should never be averaged into one category token.
        with torch.no_grad():
            head.classifier[-1].weight.zero_()
            head.classifier[-1].bias.fill_(-2.)
            head.classifier[-1].bias[2]=2.
        vertices=torch.randn(1,12,8,requires_grad=True)
        ids=torch.tensor([11,11,11,4,4,4,9,9,9,2,2,2])
        prediction=head(vertices,requested_auxiliary_labels=("wing",))
        tokens,components,categories=head.component_auxiliary_context_v1(
            prediction,vertices,ids,
        )
        self.assertEqual(tokens.shape,(1,4,8))
        self.assertEqual(components.tolist(),[2,4,9,11])
        self.assertEqual(categories.tolist(),[2,2,2,2])
        self.assertEqual(torch.unique(tokens[0],dim=0).shape[0],4)
        # Relabeling numeric component IDs can only permute tokens.
        renamed=torch.tensor([0,0,0,7,7,7,5,5,5,3,3,3])
        other,_,_=head.component_auxiliary_context_v1(
            prediction,vertices,renamed,
        )
        torch.testing.assert_close(other,tokens[:,[3,0,2,1]])
        tokens.square().sum().backward()
        self.assertGreater(float(vertices.grad.abs().sum()),0)
        self.assertGreater(float(head.classifier[-1].weight.grad.abs().sum()),0)
        self.assertGreater(float(head.label_embedding.grad.abs().sum()),0)
        excluded=head(vertices,requested_auxiliary_labels=())
        empty,_,_=head.component_auxiliary_context_v1(excluded,vertices,ids)
        self.assertEqual(empty.shape,(1,0,8))

    def test_missing_class_labels_are_unknown_not_false_negative(self):
        model = self._head()
        vertices = torch.randn(1, 4, 8)
        out = model(vertices)
        labels = torch.full((1, 4), -1, dtype=torch.long)
        masks = torch.zeros(1, 4, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "MASK_OR_ADDRESS_INVALID"):
            model.source_qualified_loss(out, labels, masks)
        masks[0, 0] = True
        with self.assertRaisesRegex(ValueError, "UNKNOWN_OR_CLASS_INVALID"):
            model.source_qualified_loss(out, labels, masks)

    def test_taxonomy_order_and_body_aux_kind_changes_invalidate_checkpoint(self):
        labels = ("body_core", "wing")
        kinds = ("BODY", "AUXILIARY")
        digest = humanoid_taxonomy_sha256_v1(labels, kinds)
        cfg = replace(RSSvNextConfig.tiny_for_test(),
                      humanoid_auxiliary_class_labels=labels,
                      humanoid_auxiliary_class_kinds=kinds,
                      humanoid_auxiliary_taxonomy_sha256=digest)
        cfg.validate()
        with self.assertRaisesRegex(ValueError, "TAXONOMY_HASH_DRIFT"):
            replace(cfg, humanoid_auxiliary_class_labels=labels[::-1]).validate()
        with self.assertRaisesRegex(ValueError, "TAXONOMY_HASH_DRIFT"):
            replace(cfg, humanoid_auxiliary_class_kinds=kinds[::-1]).validate()
        with self.assertRaisesRegex(ValueError, "CHECKPOINT_TAXONOMY_DRIFT"):
            HumanoidAuxiliarySemanticFieldV1(
                vertex_width=8, hidden_width=8,
                labels=labels[::-1], kinds=kinds,
                taxonomy_sha256=digest,
            )

    def test_qualified_vertex_mask_preserves_all_unseen_extensions(self):
        model = self._head()
        out = model(
            torch.randn(1, 4, 8),
            vertex_valid=torch.tensor([[1, 1, 0, 0]], dtype=torch.bool),
        )
        self.assertEqual(out.category_context.shape, (1, 4, 8))
        # The morphology ontology is expandable and never hard-requires
        # a "wing", "tail", "cape", or other fixed auxiliary category.
        unlabeled = HumanoidAuxiliarySemanticFieldV1(
            vertex_width=8, hidden_width=8,
            labels=("body_core",), kinds=("BODY",),
            taxonomy_sha256=humanoid_taxonomy_sha256_v1(
                ("body_core",), ("BODY",)
            ),
        )
        self.assertEqual(unlabeled(torch.randn(1, 2, 8)).vertex_logits.shape,
                         (1, 2, 2))


if __name__ == "__main__":
    unittest.main()


def test_measure_pooling_preserves_tiny_component_in_half_precision():
    torch.manual_seed(72)
    labels=("body","wing")
    kinds=("BODY","AUXILIARY")
    net=HumanoidAuxiliarySemanticFieldV1(vertex_width=8,hidden_width=16,
        labels=labels,kinds=kinds,taxonomy_sha256=humanoid_taxonomy_sha256_v1(labels,kinds))
    x=torch.randn(1,4,8,requires_grad=True)
    mass=torch.tensor([[.5,.5,1.e-10,1.e-10]])
    component=torch.tensor([0,0,1,1])
    out=net(x,vertex_mass=mass)
    tokens,_,_=net.component_auxiliary_context_v1(out,x,component,vertex_mass=mass)
    assert tokens[0,1].abs().sum()>0
    with torch.autocast(device_type="cpu",dtype=torch.float16):
        half=net(x,vertex_mass=mass)
        htokens,_,_=net.component_auxiliary_context_v1(half,x,component,vertex_mass=mass)
    assert torch.isfinite(htokens).all()
    torch.testing.assert_close(tokens.float(),htokens.float(),rtol=.02,atol=.002)
    htokens.float().square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
