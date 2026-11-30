from types import SimpleNamespace
import pytest
import torch
from models.rss_vnext.product_seeded_phase_ownership_v1 import (
    ProductSeededPhaseOwnerPolicyV1,NATIVE_MIRA_SCHEMA,PROTECTED,
)
from models.rss_vnext.product_multitask_gradient_control_v1 import admitted_product_task_losses_v1
from models.rss_vnext.product_e_execution_evidence_v1 import measured_e_objectives_v1


def test_early_native_mira_owners_and_recovery_gradient_partition():
    policy=ProductSeededPhaseOwnerPolicyV1.standard("MSTAR_GEOMETRY_BOOTSTRAP",
        native_axis_prefix=True,native_mira=True)
    policy.validate()
    assert policy.schema==NATIVE_MIRA_SCHEMA and policy.protected_prefixes==PROTECTED
    result=SimpleNamespace(component_recovery_reason="admitted",seeded_tessa_loss=None,
        component_udf_loss=torch.tensor(2.,requires_grad=True),
        native_axis_prefix_loss=torch.tensor(3.,requires_grad=True),
        native_mira_independent_loss=torch.tensor(4.,requires_grad=True),
        total_loss=torch.tensor(5.5,requires_grad=True))
    assert "mira." in policy.expected_gradient_prefixes_for_product_result_v1(result,sparse=True)
    assert "tessa_seeded_head." not in policy.expected_gradient_prefixes_for_product_result_v1(result,sparse=True)
    kw=dict(component_udf_weight=1.,graphics_rgb_weight=0.,graphics_joint_ray_weight=0.,
        anchor_face_weight=0.,native_axis_prefix_weight=.5,native_mira_independent_weight=.5)
    groups=admitted_product_task_losses_v1(result,**kw)
    torch.testing.assert_close(sum(groups.values()),result.total_loss)
    torch.testing.assert_close(groups["MECHANICS"],torch.tensor(3.5))
    result.native_mira_independent_loss=None
    assert "mira." not in policy.expected_gradient_prefixes_for_product_result_v1(result,sparse=True)
    with pytest.raises(RuntimeError,match="SEEDED_SOURCE_REQUIRED"):
        admitted_product_task_losses_v1(result,**kw)


def test_early_native_mira_requires_prefix_and_reports_qualified_support():
    with pytest.raises(ValueError,match="NATIVE_MIRA_OWNER_STAGE"):
        ProductSeededPhaseOwnerPolicyV1.standard("MSTAR_GEOMETRY_BOOTSTRAP",native_mira=True)
    result=SimpleNamespace(native_mira_independent_loss=torch.tensor(1.),
        native_mira_independent_parts={"qualified_point_count":2,"kl":torch.tensor(.5)})
    assert measured_e_objectives_v1(result)["native_mira_independent.kl"]==.5
    result.native_mira_independent_parts["qualified_point_count"]=0
    with pytest.raises(ValueError,match="NATIVE_MIRA_INDEPENDENT_EVIDENCE"):
        measured_e_objectives_v1(result)
