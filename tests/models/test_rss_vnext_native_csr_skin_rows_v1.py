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


def test_large_native_source_csr_remains_queryable_above_dense_student_limit():
    from models.rss_vnext.humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
    v,j=57484,1207
    # All vertices have one exact native influence; no V x J allocation.
    src=NativeCSRSourceSkinRowsV1(torch.arange(v+1),torch.arange(v)%j,
        torch.ones(v),torch.ones(v,dtype=torch.bool),
        torch.arange(j),torch.arange(j).flip(0)).validate()
    with pytest.raises(ValueError,match="PAIR_CAPACITY_EXCEEDED"):
        qualify_humanoid_skin_capacity_v1(vertex_count=v,joint_count=j)
    rows=torch.tensor([0,17,57483,17])
    x,known=src.dense_rows(rows)
    assert x.shape==(4,j) and known.all()
    assert torch.equal(x.argmax(-1),j-1-rows%j)
    with pytest.raises(ValueError,match="QUERY_BUDGET"):
        src.dense_rows(torch.arange(4_000_000//j+1))


def test_stationary_dense_digest_preserves_exact_legacy_bytes_and_axis_order():
    from models.rss_vnext.native_csr_skin_rows_v1 import native_skin_stationary_dense_digest_v1
    from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
    s=source()
    dense=torch.tensor([[.75,.25,0.],[0.,0.,1.],[0.,0.,0.],[0.,.5,.5]])
    expected=tensor_sha256_v1(dense[None])
    assert native_skin_stationary_dense_digest_v1(s)==expected
    assert native_skin_stationary_dense_digest_v1(dense)==expected
    from dataclasses import replace
    assert native_skin_stationary_dense_digest_v1(replace(s,axis_native_nodes=s.native_palette_nodes))!=expected

def test_stationary_dense_digest_crosses_chunk_boundary():
    from models.rss_vnext.native_csr_skin_rows_v1 import native_skin_stationary_dense_digest_v1
    from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
    v,j=2051,3
    s=NativeCSRSourceSkinRowsV1(torch.arange(v+1),torch.arange(v)%j,
        torch.ones(v),torch.ones(v,dtype=torch.bool),torch.arange(j),torch.arange(j).flip(0))
    expected=torch.nn.functional.one_hot(j-1-torch.arange(v)%j,j).float()
    assert native_skin_stationary_dense_digest_v1(s)==tensor_sha256_v1(expected[None])
