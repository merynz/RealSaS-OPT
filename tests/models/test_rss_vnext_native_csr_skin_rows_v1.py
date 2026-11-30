import pytest
import torch
from models.rss_vnext.native_csr_skin_rows_v1 import NativeCSRSourceSkinRowsV1,native_skin_rows_v1

def source():
    return NativeCSRSourceSkinRowsV1(
        torch.tensor([0,2,3,3,5]),torch.tensor([0,2,1,0,1]),
        torch.tensor([.25,.75,1.,.5,.5]),torch.tensor([True,True,False,True]),
        torch.tensor([10,20,30]),torch.tensor([30,10,20])).validate()

def test_reordered_native_csr_rows_and_barycentric_parity():
    s=source()
    dense=torch.tensor([[.75,.25,0.],[0.,0.,1.],[0.,0.,0.],[0.,.5,.5]])
    rows=torch.tensor([3,0,3,2])
    torch.testing.assert_close(native_skin_rows_v1(s,rows),dense[rows],rtol=0,atol=0)
    tri=torch.tensor([[0,1,3],[0,2,3]])
    bary=torch.tensor([[.2,.3,.5],[.5,0.,.5]])
    x,mask=s.barycentric(tri,bary)
    torch.testing.assert_close(x,(dense[tri]*bary[...,None]).sum(1),rtol=1e-6,atol=1e-7)
    assert mask.tolist()==[True,False]  # conservative full corner support
    with pytest.raises(ValueError,match="QUERY_BUDGET"):
        s.dense_rows(rows,max_pairs=11)

def test_receipt_and_bad_permutation():
    from dataclasses import replace
    s=source()
    assert s.receipt_sha256()!=replace(s,axis_native_nodes=torch.tensor([10,20,30])).receipt_sha256()
    with pytest.raises(ValueError,match="DOMAIN"):
        replace(s,axis_native_nodes=torch.tensor([10,20,40])).validate()
    with pytest.raises(ValueError,match="SUPPORT"):
        replace(s,support=torch.ones(4,dtype=torch.bool)).validate()
