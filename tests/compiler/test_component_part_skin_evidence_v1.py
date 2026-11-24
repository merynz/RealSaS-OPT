from __future__ import annotations

from dataclasses import replace
import pytest

from compiler.realsas_compiler_core.component_part_skin_evidence_v1 import (
    canonical_component_part_skin_evidence_v1 as evidence,
)
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_controllable_puppet_runtime_v1 import qualified_synthetic_bundle


def test_canonical_component_part_mass_is_replayed_not_a_semantic_label():
    bundle=qualified_synthetic_bundle()
    # Joint 0 belongs to both parts, joint 1 belongs to part 0, joint 2
    # belongs to part 1. Use separate paths sharing only the body root.
    rig=replace(bundle.rig,joints=(
        bundle.rig.joints[0],bundle.rig.joints[1],
        replace(bundle.rig.joints[2],parent_canonical_joint_id="J0"),
    ))
    events=[
        {"kind":2,"pointer_a":-1},{"kind":2,"pointer_a":0},{"kind":2,"pointer_a":0},
        {"kind":9,"pointer_a":0,"pointer_b":1,"pointer_c":0},
        {"kind":9,"pointer_a":0,"pointer_b":2,"pointer_c":1},
    ]
    out=evidence(mesh=bundle.mesh,rig=rig,skin=bundle.skin,control_events=events)
    row=out["components"][0]
    assert row["canonical_component_id"]=="body"
    assert row["residual_mass"]==pytest.approx(1./3.)
    assert [r["part_id"] for r in row["part_mass"]]==[0,1]
    assert [r["mass"] for r in row["part_mass"]]==pytest.approx([1./3.,1./3.])
    assert not out["component_ownership_qualified"]
    assert not out["attachment_qualified"]
    assert not out["physics_qualified"]
    events[2]["pointer_a"]=1
    with pytest.raises(QualificationError,match="CAUSAL_JOINT_REPLAY_DRIFT"):
        evidence(mesh=bundle.mesh,rig=rig,skin=bundle.skin,control_events=events)


def test_no_declared_parts_is_measured_as_residual_not_an_invented_binding():
    bundle=qualified_synthetic_bundle()
    events=[{"kind":2,"pointer_a":p} for p in (-1,0,1)]
    out=evidence(mesh=bundle.mesh,rig=bundle.rig,skin=bundle.skin,control_events=events)
    assert out["declared_part_count"]==0
    assert out["components"][0]["part_mass"]==[]
    assert out["components"][0]["residual_mass"]==pytest.approx(1.)
