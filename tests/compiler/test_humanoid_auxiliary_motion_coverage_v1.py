from __future__ import annotations

"""TailorRig++ learned auxiliary PARTs must be actually motion-retargetable."""

from dataclasses import replace
import pytest

from compiler.realsas_compiler_core.canonical_rig_ir_v2 import (
    CanonicalRigControlIRV2,
)
from compiler.realsas_compiler_core.humanoid_auxiliary_motion_coverage_v1 import (
    qualify_humanoid_auxiliary_retarget_coverage_v1 as court,
)
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_controllable_puppet_runtime_v1 import (
    qualified_synthetic_bundle,
)
from tests.compiler.test_source_motion_to_controls_v1 import (
    _source, _sealed_cas_parents, _binding,
)
from tests.compiler.test_product_downstream_cas_v1 import _Cas
from compiler.rss_vnext.workers.product_downstream_executor_v1 import (
    execute_motion_capability_v2, MOTION_CONTRACT,
)


def _part():
    return {
        "schema": "BUSTED.HumanoidAuxiliaryCausalPartBinding.v1",
        "authority": "PREDICTED_CATEGORY_ON_CAUSAL_PART_NOT_SOURCE_OR_PHYSICS",
        "body_joint_count": 1,
        "part_proposals": [{
            "part_id": 1,
            "auxiliary_joint_indices": [1, 2],
            "predicted_category": "wing",
            "category_confidence": 0.91,
            "state": "LEARNED_TYPED_AUXILIARY_PART_PROPOSAL",
        }],
        "source_semantic_authority": False,
        "attachment_qualified": False,
        "physics_qualified": False,
    }


def _inputs():
    base = qualified_synthetic_bundle().rig
    rig = replace(
        base,
        controls=base.controls + (
            CanonicalRigControlIRV2(
                "C_WING_A", "FK", ("J1",), "C_ROOT",
                (0., 1., 0.), "P_WING_A",
            ),
            CanonicalRigControlIRV2(
                "C_WING_B", "FK", ("J2",), "C_ROOT",
                (0., 2., 0.), "P_WING_B",
            ),
        ),
    )
    target_source = {"J0": "root", "J1": "shoulder", "J2": "hand"}
    target_controls = {
        "J0": "C_ROOT", "J1": "C_WING_A", "J2": "C_WING_B",
    }
    return rig, _source(), target_source, target_controls


def test_tailorrig_auxiliary_wing_chain_is_retargetable_only_if_complete():
    rig, source, source_map, control_map = _inputs()
    result = court(
        rig=rig, source_payload=source,
        target_joint_to_source=source_map,
        target_joint_to_control=control_map,
        part_bindings=_part(), required_categories=("wing",),
    )
    assert result["mapped_auxiliary_joint_count"] == 2
    assert {x["canonical_control_id"] for x in result["retarget_controls"]} == {
        "C_WING_A", "C_WING_B",
    }
    assert result["automatic_semantic_or_joint_correspondence_performed"] is False
    assert result["source_attachment_host_verified"] is False
    assert result["source_animation_rights_qualified"] is False
    assert result["product_revision_minted"] is False


def test_missing_fk_control_missing_category_and_no_mapped_body_abstain():
    rig, source, source_map, control_map = _inputs()
    def call(*, r=rig, sm=source_map, cm=control_map, pb=None):
        return court(
            rig=r, source_payload=source,
            target_joint_to_source=sm,
            target_joint_to_control=cm,
            part_bindings=_part() if pb is None else pb,
            required_categories=["wing"],
        )
    with pytest.raises(QualificationError, match="AUX_JOINTS_WITHOUT_RETARGET_CONTROLS"):
        call(sm={"J0": "root", "J1": "shoulder"},
             cm={"J0": "C_ROOT", "J1": "C_WING_A"})
    with pytest.raises(QualificationError, match="NO_MAPPED_BODY_ROOT_OR_PARENT"):
        call(sm={"J1": "shoulder", "J2": "hand"},
             cm={"J1": "C_WING_A", "J2": "C_WING_B"})
    with pytest.raises(QualificationError, match="TARGET_CONTROL_NOT_EXACT_ROOT_OR_FK"):
        call(r=replace(rig, controls=rig.controls[:-1]))
    with pytest.raises(QualificationError, match="REQUESTED_PART_MISSING"):
        bad = _part()
        bad["part_proposals"][0]["predicted_category"] = "cape"
        call(pb=bad)
    with pytest.raises(QualificationError, match="PART_JOINT_OWNER_COLLISION"):
        bad = _part()
        bad["part_proposals"].append(dict(bad["part_proposals"][0]))
        call(pb=bad)


def test_product_motion_abstains_when_claimed_auxiliary_wing_cannot_move():
    # Actual worker integration; a real source exists but target rig lacks
    # declared FKs for the requested auxiliary chain.
    cas = _Cas()
    rig, mechanics = _sealed_cas_parents()
    bind = _binding()
    bind["humanoid_auxiliary_motion_coverage"] = {
        "part_bindings": _part(),
        "required_categories": ["wing"],
    }
    request = {
        "capability_id": "product.motion",
        "kind": "MODULE",
        "capability_metadata": {
            "executor_contract": MOTION_CONTRACT,
        },
        "model_releases": [],
        "input_artifacts": [
            cas.put(rig, "RealSaS.CanonicalRigIR", "v2"),
            cas.put(mechanics, "RealSaS.CanonicalMechanicsIR", "v1"),
            cas.put(_source(), "RealSaS.SourceRigMotion", "v1"),
            cas.put(bind, "RealSaS.ControlMotionRetargetBinding", "v1"),
        ],
    }
    with pytest.raises(QualificationError, match="BUSTED_AUX_MOTION_COVERAGE"):
        execute_motion_capability_v2(
            request, read_object=cas.read_object, put_bytes=cas.put_bytes,
        )


def test_dynamic_body_addresses_allow_interleaved_auxiliary_and_reject_body_collision():
    rig,source,source_map,control_map=_inputs()
    # J0 is the common root, J1 is a wing, J2 a body branch. The
    # arbitrary causal order must not force J1 into the BODY prefix.
    rig=replace(rig,joints=(
        rig.joints[0],rig.joints[1],
        replace(rig.joints[2],parent_canonical_joint_id="J0"),
    ))
    binding=_part()
    binding["body_joint_count"]=2
    binding["body_joint_indices"]=[0,2]
    binding["part_proposals"][0]["auxiliary_joint_indices"]=[1]
    result=court(
        rig=rig,source_payload=source,
        target_joint_to_source=source_map,target_joint_to_control=control_map,
        part_bindings=binding,required_categories=["wing"],
    )
    assert result["mapped_auxiliary_joint_count"]==1
    assert result["retarget_controls"][0]["canonical_joint_id"]=="J1"
    binding["part_proposals"][0]["auxiliary_joint_indices"]=[2]
    with pytest.raises(QualificationError,match="PART_JOINT_OWNER_COLLISION"):
        court(
            rig=rig,source_payload=source,
            target_joint_to_source=source_map,target_joint_to_control=control_map,
            part_bindings=binding,required_categories=["wing"],
        )
    binding["body_joint_indices"]=[0,0]
    with pytest.raises(QualificationError,match="BODY_JOINT_ADDRESS_INVALID"):
        court(
            rig=rig,source_payload=source,
            target_joint_to_source=source_map,target_joint_to_control=control_map,
            part_bindings=binding,required_categories=["wing"],
        )
