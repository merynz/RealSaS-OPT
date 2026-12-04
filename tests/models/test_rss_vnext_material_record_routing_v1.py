import pytest
import torch
from models.rss_vnext.material_record_codec_v1 import MaterialOrientedPointerV1, RealizedMaterialRecordsV1


def test_routing_normalization_and_every_legal_address():
    torch.manual_seed(13)
    counts = torch.tensor([1,2,3,1,4,1,2,3,1,2,1,3,2,1,1,2,3])
    offsets = torch.cat((counts.new_zeros(1),counts.cumsum(0)))
    n = int(offsets[-1])
    ptr = MaterialOrientedPointerV1(8).double()
    h = torch.randn(n,8,dtype=torch.double,requires_grad=True)
    rh = torch.randn(len(counts),8,dtype=torch.double,requires_grad=True)
    opened=RealizedMaterialRecordsV1(torch.zeros(n,3),h,rh,offsets)
    keys=ptr._keys(opened)
    for owner,excluded in [(0,-1),(0,1),(int(offsets[8])-1,int(offsets[8])),(n-3,n-2),(n-2,-1)]:
        targets=torch.tensor([v for v in range(owner+1,n) if v!=excluded])
        q=torch.randn(1,8,dtype=torch.double).expand(len(targets),-1)
        u=torch.full_like(targets,owner); ex=torch.full_like(targets,excluded)
        losses=ptr._pointer(q,u,ex,opened,keys,targets)
        assert torch.isfinite(losses).all()
        torch.testing.assert_close((-losses).exp().sum(),torch.tensor(1.,dtype=torch.double))
        greedy=ptr._pointer(q[:1],u[:1],ex[:1],opened,keys)
        assert int(greedy) in targets.tolist()
        if len(targets)==1: assert int(greedy)==int(targets[0])
    loss=ptr._pointer(torch.randn(2,8,dtype=torch.double),torch.tensor([0,0]),torch.tensor([-1,-1]),opened,keys,torch.tensor([1,n-1])).sum()
    loss.backward()
    assert rh.grad.abs().sum()>0 and torch.isfinite(rh.grad).all()
    assert h.grad.abs().sum()>0 and torch.isfinite(h.grad).all()
    with pytest.raises(ValueError,match='NO_LEGAL_ADDRESS'):
        ptr._pointer(torch.zeros(1,8,dtype=torch.double),torch.tensor([n-2]),torch.tensor([n-1]),opened,keys)


def test_routing_linear_key_storage_and_logarithmic_scores():
    ptr=MaterialOrientedPointerV1(8)
    p=4338
    levels=ptr._route_levels(p)
    assert [v[1] for v in levels]==[4338,543,68,9,2]
    assert sum(v[1] for v in levels)<p*1.15
    assert sum(min(ptr.ROUTE_RADIX,v[1]) for v in levels)==34
    h=torch.randn(p,8)
    opened=RealizedMaterialRecordsV1(torch.zeros(p,3),h,h,torch.arange(p+1))
    keys=ptr._keys(opened)
    assert keys[0].shape==(sum(v[1] for v in levels),8)
    # Last valid record, beyond all intermediate grouping boundaries.
    loss=ptr._pointer(h[:1],torch.tensor([0]),torch.tensor([1]),opened,keys,torch.tensor([p-1]))
    assert torch.isfinite(loss).all()
