from __future__ import annotations

import pytest

from models.rss_vnext.humanoid_skin_capacity_v1 import (
    MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS,
    qualify_humanoid_skin_capacity_v1,
)
from compiler.realsas_compiler_core.rss_vnext_discrete_skin_replay_v1 import (
    _MAX_REPLAY_WEIGHTS,
)


def test_exact_model_and_compiler_capacity_not_two_mismatched_limits():
    assert MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS==_MAX_REPLAY_WEIGHTS
    assert qualify_humanoid_skin_capacity_v1(
        vertex_count=50_000,joint_count=60,
    )==3_000_000
    assert qualify_humanoid_skin_capacity_v1(
        vertex_count=100_000,joint_count=80,
    )==MAX_HUMANOID_SKIN_VERTEX_JOINT_PAIRS


@pytest.mark.parametrize("v,j",[(0,40),(40,0),(150_000,100),(-1,10)])
def test_out_of_bounds_pairs_abstain(v,j):
    with pytest.raises(ValueError,match="CAPACITY_EXCEEDED"):
        qualify_humanoid_skin_capacity_v1(vertex_count=v,joint_count=j)
