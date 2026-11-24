from __future__ import annotations

import pytest

from compiler.realsas_compiler_core.types import QualificationError
from compiler.rss_vnext.core.rss_vnext_humanoid_rig_proposal_v2 import (
    AUTHORITY, SCHEMA, derive_body_role_coverage_v2,
    validate_humanoid_rig_proposal_v2,
)
from compiler.rss_vnext.core.rss_vnext_humanoid_auxiliary_part_binding_v1 import (
    qualify_humanoid_auxiliary_part_bindings_v1,
)

# Anatomical role chain: pelvis -> chest -> shoulder -> elbow -> wrist,
# but the physical chain has a twist between shoulder and elbow.
ROLE_PARENTS=(-1,0,1,2,3,2,5,6,7)
JOINTS=(
    (-1,0),  # pelvis role 0
    (0,2),   # chest role 2
    (1,6),   # shoulder role 6
    (2,-1),  # twist helper
    (3,7),   # elbow role 7
    (4,8),   # wrist role 8
    (1,-1),  # wing root (auxiliary)
    (6,-1),  # feather joint (auxiliary)
)


def _events():
    return [
        {"kind":2,"pointer_a":p,"pointer_b":r}
        for p,r in JOINTS
    ] + [{"kind":9,"pointer_a":6,"pointer_b":7,"pointer_c":0}]


def _proposal():
    events=_events()
    role_joints,body_joints=derive_body_role_coverage_v2(
        events,ROLE_PARENTS,
    )
    logits=[[-6.,-6.,-6.,-6.] for _ in JOINTS]
    for i in (6,7):
        logits[i]=[-9.,12.,-9.,-9.]
    return {
        "schema":SCHEMA,
        "authority":AUTHORITY,
        "body_template_sha256":"a"*64,
        "body_role_joint_indices":list(role_joints),
        "body_role_template_parents":list(ROLE_PARENTS),
        "body_joint_indices":list(body_joints),
        "body_joint_count":len(body_joints),
        "joint_count":len(JOINTS),
        "taxonomy_sha256":"b"*64,
        "joint_category_logits":logits,
        "artist_requested_categories":["wing"],
        "source_semantic_authority":False,
        "attachment_physics_authority":False,
    }


def test_dynamic_body_helper_bones_not_labeled_auxiliary_by_compiler():
    p=_proposal()
    assert p["body_joint_indices"]==[0,1,2,3,4,5]
    receipt=validate_humanoid_rig_proposal_v2(
        p,control_events=_events(),
        expected_template_sha256="a"*64,
        expected_taxonomy_sha256="b"*64,
        allowed_auxiliary_labels=("wing","cape"),
    )
    assert receipt["body_role_joint_indices"][7]==4
    assert receipt["body_joint_count"]==6
    output=qualify_humanoid_auxiliary_part_bindings_v1(
        proposal=p,control_events=_events(),
        taxonomy_labels=("torso","wing","cape"),
        taxonomy_kinds=("BODY","AUXILIARY","AUXILIARY"),
    )
    assert output["body_joint_indices"]==[0,1,2,3,4,5]
    assert output["part_proposals"][0]["auxiliary_joint_indices"]==[6,7]
    assert output["part_proposals"][0]["predicted_category"]=="wing"


def test_wrong_anatomical_parent_is_refused_not_reparented():
    events=_events()
    events[4]={"kind":2,"pointer_a":0,"pointer_b":7}
    with pytest.raises(QualificationError,match="ANCESTRY"):
        derive_body_role_coverage_v2(events,ROLE_PARENTS)


def test_duplicate_body_role_rejected():
    events=_events()
    events[3]={"kind":2,"pointer_a":2,"pointer_b":6}
    with pytest.raises(QualificationError,match="DUPLICATE"):
        derive_body_role_coverage_v2(events,ROLE_PARENTS)


def test_body_role_receipt_recomputes_all_body_joint_addresses():
    p=_proposal()
    p["body_joint_indices"].remove(3)
    p["body_joint_count"]-=1
    with pytest.raises(QualificationError,match="REPLAY_DRIFT"):
        validate_humanoid_rig_proposal_v2(p,control_events=_events())


def test_untrained_category_and_fake_source_authority_are_rejected():
    p=_proposal()
    with pytest.raises(QualificationError,match="CATEGORY"):
        validate_humanoid_rig_proposal_v2(
            p,control_events=_events(),allowed_auxiliary_labels=("cape",),
        )
    p=_proposal()
    p["source_semantic_authority"]=True
    with pytest.raises(QualificationError,match="SCHEMA"):
        validate_humanoid_rig_proposal_v2(p,control_events=_events())
