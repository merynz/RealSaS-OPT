from __future__ import annotations

import torch

from models.rss_vnext.humanoid_label_aware_grounding_v1 import (
    HumanoidLabelAwareAuxiliaryGrounderV1,
)
from models.rss_vnext.humanoid_semantic_auxiliary_v1 import (
    HumanoidAuxiliarySemanticFieldV1,humanoid_taxonomy_sha256_v1,
)


def test_reciprocal_grounding_keeps_final_mstar_and_body_gradient_paths():
    torch.manual_seed(641)
    labels=("body","wing","cape","tail")
    kinds=("BODY","AUXILIARY","AUXILIARY","AUXILIARY")
    head=HumanoidAuxiliarySemanticFieldV1(
        vertex_width=8,hidden_width=16,labels=labels,kinds=kinds,
        taxonomy_sha256=humanoid_taxonomy_sha256_v1(labels,kinds),
    )
    ground=HumanoidLabelAwareAuxiliaryGrounderV1(hidden_width=8,heads=2)
    vertices=torch.randn(1,11,8,requires_grad=True)
    body=torch.randn(1,5,8,requires_grad=True)
    predicted=head(vertices,requested_auxiliary_labels=("wing","tail"))
    out=ground(
        mesh_h=vertices,aligned_body_h=body,
        predicted_category_h=predicted.category_context,
        category_mass=predicted.category_mass,
        category_control_mask=predicted.category_control_mask,
    )
    assert out.category_tokens.shape==(1,4,8)
    assert out.body_tokens.shape==(1,5,8)
    assert torch.equal(out.category_tokens[0,2],torch.zeros(8))
    # Teacher signal belongs to an actual source-eligible loss; use a
    # synthetic scalar here ONLY for gradient wiring, never semantic proof.
    loss=out.category_tokens.square().sum()+out.body_tokens.square().sum()
    loss.backward()
    assert vertices.grad is not None and vertices.grad.abs().sum()>0
    assert body.grad is not None and body.grad.abs().sum()>0
    assert head.classifier[-1].weight.grad is not None
    assert any(p.grad is not None for p in ground.parameters())


def test_invalid_category_control_mask_is_rejected():
    ground=HumanoidLabelAwareAuxiliaryGrounderV1(hidden_width=8,heads=2)
    try:
        ground(
            mesh_h=torch.randn(1,5,8),
            aligned_body_h=torch.randn(1,3,8),
            predicted_category_h=torch.randn(1,2,8),
            category_mass=torch.ones(1,2),
            category_control_mask=torch.ones(2,dtype=torch.float32),
        )
    except ValueError as error:
        assert "PREDICTION_DOMAIN_INVALID" in str(error)
    else:
        raise AssertionError("Invalid artist mask was admitted")
