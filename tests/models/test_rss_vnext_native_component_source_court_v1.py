import pytest
import torch
from models.rss_vnext.native_component_source_court_v1 import NativeComponentSourceCourtV1
from models.rss_vnext.automatic_component_seed_v1 import CLOSED,OPEN

def test_component_grouping_preserves_permutation_and_noncontiguous_native_ids():
    # Student component 0 corresponds to native 31, not native 7,
    # regardless of their geometric proximity or array ordering.
    court=NativeComponentSourceCourtV1(
        torch.tensor([0,0,1,1]),torch.tensor([7,31,7,31]),
        (31,7),(torch.empty(0,3),torch.zeros(3,3)),(CLOSED,OPEN))
    groups=court.grouped(torch.arange(4),torch.arange(4))
    assert [(a.tolist(),b.tolist()) for a,b in groups]==[
        ([0,1],[1,3]),([2,3],[0,2])]
    with pytest.raises(ValueError,match="SAMPLE_COVERAGE_ABSTAIN"):
        court.grouped(torch.arange(4),torch.tensor([0,2]))
