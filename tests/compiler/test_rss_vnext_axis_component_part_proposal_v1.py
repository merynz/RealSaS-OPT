from types import SimpleNamespace
from copy import deepcopy
import pytest

from compiler.rss_vnext.core.rss_vnext_axis_component_part_proposal_v1 import (
    build_axis_component_part_proposal_v1,bind_axis_component_part_proposal_v1,
    validate_axis_component_part_proposal_v1,
)
from compiler.realsas_compiler_core.types import QualificationError


def test_addressed_proposal_rebinds_without_guessing_canonical_component():
    p=build_axis_component_part_proposal_v1(
        component_ids=[2,9],part_ids=[0,1],
        rows=[(0,[.1,.6],.7),(1,[.2,.2],.4)],component_keys_present=True,
    )
    events=[{"kind":9,"pointer_c":i} for i in (0,1)]
    mesh=SimpleNamespace(mesh_lineage_hash="a"*64,vertices=[
        SimpleNamespace(source_candidate_vertex_id="v2",component_id="wing"),
        SimpleNamespace(source_candidate_vertex_id="v1",component_id="body"),
        SimpleNamespace(source_candidate_vertex_id="v0",component_id="body"),
    ])
    args=dict(component_ids=[2,2,9],control_events=events)
    result=bind_axis_component_part_proposal_v1(
        p,**args,canonical_mesh=mesh,source_vertex_ids=("v0","v1","v2"),
    )
    assert result["part_proposals"][0]["candidate_canonical_component_id"]=="wing"
    assert result["part_proposals"][1]["candidate_canonical_component_id"] is None
    assert not result["component_ownership_qualified"]
    bad=deepcopy(p)
    bad["part_proposals"][0]["candidate_component_id"]=2
    with pytest.raises(QualificationError,match="CANDIDATE_ADDRESS"):
        validate_axis_component_part_proposal_v1(bad,**args)
    mesh.vertices[1].component_id="wing"
    with pytest.raises(QualificationError,match="CANONICAL_COMPONENT_SPLIT"):
        bind_axis_component_part_proposal_v1(
            p,**args,canonical_mesh=mesh,source_vertex_ids=("v0","v1","v2"),
        )
