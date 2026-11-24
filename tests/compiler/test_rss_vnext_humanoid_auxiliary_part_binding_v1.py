from __future__ import annotations

import pytest

from compiler.rss_vnext.core.rss_vnext_humanoid_auxiliary_part_binding_v1 import (
    qualify_humanoid_auxiliary_part_bindings_v1,
)
from compiler.realsas_compiler_core.types import QualificationError


def _case(*,requested=("wing",),part=0):
    events=[
        {"kind":2,"pointer_a":-1},
        {"kind":2,"pointer_a":0},
        {"kind":2,"pointer_a":1},
        {"kind":2,"pointer_a":2},
        {"kind":9,"pointer_a":1,"pointer_b":3,"pointer_c":part},
    ]
    proposal={
        "body_joint_count":2,
        "joint_category_logits":[
            [15.,-10.,-10.,-10.],[15.,-10.,-10.,-10.],
            [-10.,15.,-10.,-10.],[-10.,15.,-10.,-10.],
        ],
        "artist_requested_categories":requested,
    }
    return events,proposal


def _bind(events,proposal):
    return qualify_humanoid_auxiliary_part_bindings_v1(
        proposal=proposal,control_events=events,
        taxonomy_labels=("body","wing","cape"),
        taxonomy_kinds=("BODY","AUXILIARY","AUXILIARY"),
    )


def test_wing_request_requires_causal_part_not_just_joint_classifier():
    events,proposal=_case()
    got=_bind(events,proposal)
    assert got["requested_categories_supported"]
    assert got["part_proposals"][0]["part_id"]==0
    assert got["part_proposals"][0]["auxiliary_joint_indices"]==[2,3]
    assert got["part_proposals"][0]["predicted_category"]=="wing"
    assert not got["attachment_qualified"]
    assert not got["physics_qualified"]


@pytest.mark.parametrize("mode",["no_chain","no_part","wrong_category","wrong_end"])
def test_unfulfilled_artist_request_abstains(mode):
    events,proposal=_case()
    if mode=="no_chain":events.pop()
    if mode=="no_part":events[-1]["pointer_c"]=-1
    if mode=="wrong_category":
        proposal["joint_category_logits"][2]=[-10.,-10.,15.,-10.]
        proposal["joint_category_logits"][3]=[-10.,-10.,15.,-10.]
    if mode=="wrong_end":events[-1]["pointer_b"]=0
    with pytest.raises(QualificationError,match="CHAIN_BINDING_"):
        _bind(events,proposal)


def test_empty_request_is_explicit_no_auxiliary_claim():
    events,proposal=_case(requested=())
    events=events[:2]
    proposal["joint_category_logits"]=proposal["joint_category_logits"][:2]
    got=_bind(events,proposal)
    assert got["part_proposals"]==[]
    assert got["requested_categories_supported"]


def test_unknown_request_retains_unqualified_auto_proposal():
    events,proposal=_case(requested=None)
    got=_bind(events,proposal)
    assert got["requested_categories_supported"] is None
    assert got["part_proposals"][0]["predicted_category"]=="wing"


def test_unrequested_auxiliary_joints_still_need_causal_part_group():
    events,proposal=_case(requested=None)
    events=events[:-1]
    with pytest.raises(QualificationError,match="UNASSIGNED_AUXILIARY_JOINT_ABSTAIN"):
        _bind(events,proposal)


def test_body_only_humanoid_is_allowed_without_any_chain():
    events,proposal=_case(requested=())
    events=events[:2]
    proposal["joint_category_logits"]=proposal["joint_category_logits"][:2]
    result=_bind(events,proposal)
    assert result["part_proposals"]==[]
    assert result["requested_categories_supported"] is True


@pytest.mark.parametrize("part",[-1,1])
def test_auxiliary_shared_with_other_or_unknown_part_abstains(part):
    events,proposal=_case()
    # J2 already belongs to PART 0; another chain claims it. Even a
    # high-confidence WING category cannot resolve the owner collision.
    events.append({"kind":9,"pointer_a":2,"pointer_b":3,"pointer_c":part})
    with pytest.raises(QualificationError,match="AMBIGUOUS_AUXILIARY_PART_OWNER"):
        _bind(events,proposal)


def test_same_declared_part_may_branch_at_shared_body_root():
    events,proposal=_case()
    events[3]["pointer_a"]=1
    events[-1]["pointer_b"]=2
    events.append({"kind":9,"pointer_a":1,"pointer_b":3,"pointer_c":0})
    out=_bind(events,proposal)
    assert out["part_proposals"][0]["auxiliary_joint_indices"]==[2,3]


def test_two_distinct_parts_may_share_body_root_without_owner_collision():
    events,proposal=_case()
    events[3]["pointer_a"]=1
    events[-1]["pointer_b"]=2
    events.append({"kind":9,"pointer_a":1,"pointer_b":3,"pointer_c":1})
    out=_bind(events,proposal)
    assert [p["auxiliary_joint_indices"] for p in out["part_proposals"]]==[[2],[3]]


def test_noncausal_or_disconnected_part_group_rejected():
    events,proposal=_case(part=4)
    with pytest.raises(QualificationError,match="NONCAUSAL_PART_ADDRESS"):
        _bind(events,proposal)
    events,proposal=_case()
    events.append({"kind":9,"pointer_a":0,"pointer_b":0,"pointer_c":0})
    with pytest.raises(QualificationError,match="DISCONNECTED_PART_CHAIN"):
        _bind(events,proposal)
