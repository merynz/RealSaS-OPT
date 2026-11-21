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
