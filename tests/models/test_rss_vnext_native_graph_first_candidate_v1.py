import torch
from models.rss_vnext.experts.axis.native_graph_first_candidate_v1 import (
    NativeGraphFirstCandidateV1,native_graph_order_v1,
)

def test_graph_first_permutation_and_gradient():
    torch.manual_seed(12)
    torch.set_num_threads(1)
    m=NativeGraphFirstCandidateV1(32,16,4).eval()
    x=torch.randn(8,32)
    p=torch.randperm(8);inv=p.argsort()
    for contextual in (False,True):
        a=m(x,contextual=contextual);b=m(x[p],contextual=contextual)
        torch.testing.assert_close(a["coord_logits"],b["coord_logits"][inv],atol=2e-5,rtol=2e-5)
        cols=torch.cat((inv,torch.tensor([8])))
        torch.testing.assert_close(a["parent_logits"],b["parent_logits"][inv][:,cols],atol=2e-5,rtol=2e-5)
        assert torch.isneginf(a["parent_logits"][:,:8].diag()).all()
        loss,_=m.objective(a,torch.randint(0,16,(8,3)),torch.tensor([-1,0,1,1,2,3,4,5]))
        m.zero_grad();loss.backward()
        assert torch.isfinite(m.query.weight.grad).all()
        assert m.query.weight.grad.abs().sum()>0

def test_raw_graph_order_never_repairs_cycle_or_missing_root():
    assert native_graph_order_v1((2,2,-1,0))==(2,0,1,3)
    assert native_graph_order_v1((-1,2,1)) is None
    assert native_graph_order_v1((1,0)) is None
    assert native_graph_order_v1((-1,-1)) is None
    assert native_graph_order_v1((-1,-1),allow_forest=True)==(0,1)
