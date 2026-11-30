import pytest
import torch

from models.rss_vnext.native_fsq_context_drift_v1 import token_context_delta_v1


def test_native_fsq_context_counts_joint_and_token_changes_separately():
    fixed=torch.tensor([[[1,2,3],[4,5,6],[7,8,9]]])
    live=torch.tensor([[[1,2,3],[4,0,6],[0,0,9]]])
    assert token_context_delta_v1(fixed,live,tokens_per_joint=3)==dict(
        token_count=9,changed_token_count=3,joint_count=3,changed_joint_count=2)
    assert token_context_delta_v1(fixed,fixed,tokens_per_joint=3)["changed_joint_count"]==0


@pytest.mark.parametrize("live,t",[
    (torch.tensor([1,2]),3),
    (torch.tensor([1.,2.,3.]),3),
    (torch.tensor([1,-1,3]),3),
    (torch.tensor([1,2,3]),2),
    (torch.tensor([1,2,3]),0),
])
def test_native_fsq_context_rejects_incompatible_addresses(live,t):
    with pytest.raises(ValueError,match="NATIVE_FSQ_DRIFT_TOKEN_DOMAIN"):
        token_context_delta_v1(torch.tensor([1,2,3]),live,tokens_per_joint=t)
