import torch
from models.rss_vnext.native_live_open_pin_v1 import mutual_boundary_pairs_v1


def test_mutual_boundary_pairs_reordered_and_unmatched():
    x=torch.tensor([[0.,0.,0.],[.2,0.,0.],[.4,0.,0.]])
    y=torch.tensor([[.401,0.,0.],[.001,0.,0.],[.8,0.,0.]])
    assert mutual_boundary_pairs_v1(x,y,span=1.).tolist()==[[0,1],[2,0]]


def test_mutual_boundary_pairs_reject_duplicate_and_unknown_neighbor():
    x=torch.tensor([[0.,0.,0.],[.001,0.,0.],[.4,0.,0.]])
    y=torch.tensor([[0.,0.,0.],[.4,0.,0.]])
    assert mutual_boundary_pairs_v1(x,y,span=1.).tolist()==[[2,1]]


def test_mutual_boundary_pairs_empty_and_single():
    x=torch.zeros(1,3)
    assert mutual_boundary_pairs_v1(x,x,span=1.).tolist()==[[0,0]]
    assert mutual_boundary_pairs_v1(x,x[:0],span=1.).shape==(0,2)
