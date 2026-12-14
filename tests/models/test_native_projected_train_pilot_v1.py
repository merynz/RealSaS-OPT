"""Narrow pilot guard regression; no synthetic production admission."""
import pytest
from tools.truth_foundry.native_projected_train_pilot_v1 import validate_native_projected_pilot_manifest_v1,PLAN_SHA256

def test_pilot_refuses_unpinned_plan():
    with pytest.raises(ValueError,match="PLAN_PIN"):
        validate_native_projected_pilot_manifest_v1({},expected_plan_sha256="0"*64)
    with pytest.raises(ValueError,match="PLAN_PIN"):
        validate_native_projected_pilot_manifest_v1({},expected_plan_sha256=PLAN_SHA256)
