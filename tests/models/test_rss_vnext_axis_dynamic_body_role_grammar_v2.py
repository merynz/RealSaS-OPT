import pytest
import torch

from models.rss_vnext.axis_dynamic_body_role_grammar_v2 import (
    candidate_dynamic_body_roles_v2,source_body_path_mask_v2,
)
from compiler.rss_vnext.core.rss_vnext_humanoid_rig_proposal_v2 import (
    validate_humanoid_rig_proposal_v2,
)
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_rss_vnext_humanoid_rig_proposal_v2 import _proposal,_events,ROLE_PARENTS


def test_role_candidates_keep_helpers_and_forbid_wrong_ancestry():
    roles=(-1,0,1,1)
    def run(parents,assigned,new_parent):
        return candidate_dynamic_body_roles_v2(
            role_parents=roles,joint_parents=parents,
            joint_roles=assigned,new_parent=new_parent,
        )
    assert run((),(),-1)==(-1,0)
    assert run((-1,0),(0,1),0)==(-1,)
    assert run((-1,0,1),(0,1,-1),2)==(-1,2,3)
    # Missing intermediate role remains legal; cannot later place it as
    # an ancestor of an already emitted role.
    assert run((-1,0),(0,2),0)==(-1,3)
    with pytest.raises(ValueError,match="ANCESTRY"):
        run((-1,0,0),(0,1,2),2)


def test_source_body_path_includes_intermediate_helper_not_wing():
    mask=source_body_path_mask_v2(
        joint_parents=torch.tensor([-1,0,0,2]),
        joint_roles=torch.tensor([0,-1,-1,1]),
        role_parents=(-1,0),
    )
    assert mask.tolist()==[True,False,True,True]


def test_compiler_pins_role_parent_graph_not_only_claimed_hash():
    validate_humanoid_rig_proposal_v2(
        _proposal(),control_events=_events(),expected_role_parents=ROLE_PARENTS,
    )
    with pytest.raises(QualificationError,match="CHECKPOINT_ROLE_PARENT_GRAPH_DRIFT"):
        validate_humanoid_rig_proposal_v2(
            _proposal(),control_events=_events(),
            expected_role_parents=(-1,)+(0,)*(len(ROLE_PARENTS)-1),
        )
