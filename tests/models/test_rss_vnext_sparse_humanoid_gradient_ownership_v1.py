from __future__ import annotations

from types import SimpleNamespace
import pytest
import torch
from torch import nn

from models.rss_vnext.product_seeded_phase_ownership_v1 import (
    ProductSeededPhaseOwnerPolicyV1,
)


def _result(**kw):
    base={
        "product_axis_mira_loss":None,
        "product_axis_mira_parts":{},
        "graphics_source_rgb_loss":None,
        "realsas_joint_slrm_loss":None,
        "product_mstar_pose_raster_loss":None,
    }
    base.update(kw)
    return SimpleNamespace(**base)


def test_sparse_e3_geometry_only_batch_does_not_require_fake_mira_gradient():
    policy=ProductSeededPhaseOwnerPolicyV1.standard(
        "AXIS_MIRA_MSTAR_BINDING",
    )
    model=nn.Module()
    model.iris=nn.Linear(2,2)
    model.tessa_seeded_head=nn.Linear(2,2)
    model.axis=nn.Linear(2,2)
    model.mira=nn.Linear(2,2)
    policy.activate_before_optimizer_v1(model)
    for module in (model.iris,model.tessa_seeded_head):
        for p in module.parameters():
            p.grad=torch.ones_like(p)
    expected=policy.expected_gradient_prefixes_for_product_result_v1(
        _result(),sparse=True,
    )
    assert expected==("iris.","tessa_seeded_head.")
    policy.assert_gradient_owners_after_backward(
        model,expected_prefixes=expected,
    )
    with pytest.raises(RuntimeError,match="EXPECTED_GRADIENT_MISSING"):
        policy.assert_gradient_owners_after_backward(model)


def test_sparse_e5_loss_support_determines_axis_mira_graphics_expectations():
    policy=ProductSeededPhaseOwnerPolicyV1.standard(
        "FULL_SHARED_H_FINETUNE",
    )
    loss=torch.tensor(1.)
    axis_only=policy.expected_gradient_prefixes_for_product_result_v1(
        _result(
            product_axis_mira_loss=loss,
            product_axis_mira_parts={"axis":loss},
        ),sparse=True,
    )
    assert "axis." in axis_only
    assert "mira." not in axis_only
    assert "graphics." not in axis_only
    full=policy.expected_gradient_prefixes_for_product_result_v1(
        _result(
            product_axis_mira_loss=loss,
            product_axis_mira_parts={"axis":loss,"source_skin_kl":loss},
            realsas_joint_slrm_loss=loss,
        ),sparse=True,
    )
    assert set(full)==set(policy.required_gradient_prefixes)
    strict=policy.expected_gradient_prefixes_for_product_result_v1(
        _result(),sparse=False,
    )
    assert strict==policy.required_gradient_prefixes


def test_sparse_owner_override_cannot_request_unowned_new_prefix():
    policy=ProductSeededPhaseOwnerPolicyV1.standard(
        "AXIS_MIRA_MSTAR_BINDING",
    )
    with pytest.raises(ValueError,match="SPARSE_GRADIENT_DOMAIN"):
        policy.assert_gradient_owners_after_backward(
            nn.Module(),expected_prefixes=("iris.","fake_owner."),
        )
