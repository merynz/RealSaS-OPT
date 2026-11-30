import torch
from models.rss_vnext.component_conditioned_udf_v1 import RSSvNextComponentConditionedUDFV1

def test_sparse_decoder_matches_dense_and_supports_large_ragged_inventory():
    torch.manual_seed(1)
    m=RSSvNextComponentConditionedUDFV1(16,max_query_slot_pairs=128,signed_enabled=True)
    h=torch.randn(7,16,requires_grad=True)
    z=torch.randn(16384,16,requires_grad=True)
    q=torch.tensor([0,5,2,3,1]);r=torch.tensor([16383,3,0,10000,2])
    y=m.query_sparse_pairs_v4(h,z,q,r)
    exact=torch.stack([m.query_slot(h[None,i:i+1],z[None,j:j+1],slot_index=0)[0,0] for i,j in zip(q.tolist(),r.tolist())])
    torch.testing.assert_close(y,exact)
    signed=m.query_sparse_pairs_v4(h,z,q,r,signed=True)
    exact_s=torch.stack([m.query_signed_slot(h[None,i:i+1],z[None,j:j+1],slot_index=0)[0,0] for i,j in zip(q.tolist(),r.tolist())])
    torch.testing.assert_close(signed,exact_s)
    (y.sum()+signed.sum()).backward()
    assert h.grad is not None and z.grad is not None
    assert int((z.grad.abs().sum(-1)>0).sum())==len(r)
