from __future__ import annotations

from copy import deepcopy
import pytest

from compiler.rss_vnext.core.rss_vnext_humanoid_rig_proposal_v1 import (
    SCHEMA,AUTHORITY,validate_humanoid_rig_proposal_v1,
)
from compiler.realsas_compiler_core.types import QualificationError


TEMPLATE="a"*64
TAXONOMY="b"*64
EVENTS=[
    {"kind":2,"pointer_a":-1,"coord_indices":(128,128,128)},
    {"kind":2,"pointer_a":0,"coord_indices":(128,180,128)},
    {"kind":2,"pointer_a":1,"coord_indices":(150,190,128)},
    {"kind":2,"pointer_a":1,"coord_indices":(100,190,128)},
]


def _record():
    return {
        "schema":SCHEMA,"authority":AUTHORITY,
        "body_template_sha256":TEMPLATE,
        "body_joint_count":2,
        "body_template_parents":[-1,0],
        "joint_count":4,
        "taxonomy_sha256":TAXONOMY,
        "joint_category_logits":[
            [-10000.,.2,.3],[ -10000.,.2,.3],
            [-10000.,2.,-.1],[ -10000.,.1,3.],
        ],
        "artist_requested_categories":["wing"],
        "source_semantic_authority":False,
        "attachment_physics_authority":False,
    }


def test_humanoid_semantic_rig_compiler_evidence_remains_only_proposal():
    data=validate_humanoid_rig_proposal_v1(
        _record(),control_events=EVENTS,
        expected_template_sha256=TEMPLATE,
        expected_taxonomy_sha256=TAXONOMY,
        allowed_auxiliary_labels=("wing","cape"),
    )
    assert data["body_joint_count"]==2
    assert data["joint_count"]==4
    assert data["category_count"]==2
    assert data["source_qualified"] is False
    assert data["product_admitted"] is False


@pytest.mark.parametrize("field,bad",[
    ("body_template_sha256","0"*64),
    ("taxonomy_sha256","0"*64),
    ("attachment_physics_authority",True),
    ("source_semantic_authority",True),
    ("artist_requested_categories",["dragon"]),
    ("body_template_parents",[-1,1]),
    ("joint_count",5),
])
def test_tampered_template_source_category_or_body_cannot_be_admitted(field,bad):
    proposal=_record();proposal[field]=bad
    with pytest.raises(QualificationError,match="BUSTED_HUMANOID_RIG_"):
        validate_humanoid_rig_proposal_v1(
            proposal,control_events=EVENTS,
            expected_template_sha256=TEMPLATE,
            expected_taxonomy_sha256=TAXONOMY,
            allowed_auxiliary_labels=("wing","cape"),
        )


def test_no_owner_logits_requires_empty_taxonomy_and_no_artist_request():
    x=_record()
    x["taxonomy_sha256"]=""
    x["joint_category_logits"]=None
    x["artist_requested_categories"]=None
    data=validate_humanoid_rig_proposal_v1(
        x,control_events=EVENTS,expected_template_sha256=TEMPLATE,
        expected_taxonomy_sha256="",
    )
    assert data["category_count"]==0
    x["artist_requested_categories"]=["wing"]
    with pytest.raises(QualificationError,match="ABSENT_CATEGORY_CONTRADICTION"):
        validate_humanoid_rig_proposal_v1(x,control_events=EVENTS)
