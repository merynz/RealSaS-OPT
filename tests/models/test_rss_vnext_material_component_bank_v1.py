import torch
from torch import nn
from models.rss_vnext.material_component_bank_v1 import component_area_pool_v1, axis_full_bank_attention_v1


def test_area_pool_matches_reference_and_gradient():
    torch.manual_seed(6)
    h=torch.randn(9,8,dtype=torch.double,requires_grad=True)
    l=torch.randn(9,5,dtype=torch.double,requires_grad=True)
    ids=torch.tensor([7,2,7,5,2,7,9,9,2]); cat=torch.tensor([1,3,4])
    m=torch.tensor([.001,.2,.001,.3,.1,.001,0.,0.,.2],dtype=torch.double)
    pooled,mass,components=component_area_pool_v1(h,l,m,ids,cat)
    ps=[]; ms=[]
    for c in components:
        use=ids==c; local=m[use]/m[use].sum().clamp_min(torch.finfo(m.dtype).tiny)
        w=l[use].softmax(-1)[:,cat]*local[:,None]; total=w.sum(0)
        ps.append((w.T@h[use])/total.clamp_min(torch.finfo(m.dtype).tiny)[:,None]); ms.append(total)
    expected=torch.stack(ps); em=torch.stack(ms)
    torch.testing.assert_close(pooled,expected); torch.testing.assert_close(mass,em)
    assert components.tolist()==[2,5,7,9] and not mass[-1].any()
    # Weight by mass, as the actual semantic token map does.
    a=(pooled*mass[...,None]).square().sum(); b=(expected*em[...,None]).square().sum()
    for x,y in zip(torch.autograd.grad(a,(h,l)),torch.autograd.grad(b,(h,l))):
        torch.testing.assert_close(x,y)


def test_attention_chunk_and_observable_match_full_bank_gradients():
    torch.manual_seed(9)
    a=nn.MultiheadAttention(16,4,batch_first=True).double()
    q=torch.randn(1,13,16,dtype=torch.double,requires_grad=True)
    k=torch.randn(1,19,16,dtype=torch.double,requires_grad=True)
    ids=torch.tensor([3,3,8,2,8,7,7,2,8,3,7,2])
    y=axis_full_bank_attention_v1(a,q,k,max_pairs=40)
    ref=a(q,k,k,need_weights=False)[0]
    torch.testing.assert_close(y,ref)
    params=(q,k,a.in_proj_weight,a.out_proj.weight)
    for x,z in zip(torch.autograd.grad(y.square().sum(),params,retain_graph=True),torch.autograd.grad(ref.square().sum(),params)):
        torch.testing.assert_close(x,z)
    cs,m=axis_full_bank_attention_v1(a,q,k,component_key_ids=ids,max_pairs=40)
    w=a(q,k,k,need_weights=True,average_attn_weights=True)[1][0,:,-len(ids):].float()
    exp=torch.stack([w[:,ids==c].sum(1) for c in cs],dim=1)
    torch.testing.assert_close(m,exp)
    assert bool((m.sum(-1)<1).all())
    for x,z in zip(torch.autograd.grad(m.square().sum(),params[:3],retain_graph=True),torch.autograd.grad(exp.square().sum(),params[:3])):
        torch.testing.assert_close(x,z,rtol=1e-5,atol=1e-7)


def test_pieta_size_component_bank_retains_all_addresses():
    n=1506; a=11
    h=torch.randn(n*2,16,requires_grad=True); l=torch.randn(n*2,a+1,requires_grad=True)
    ids=torch.arange(n).repeat_interleave(2); mass=torch.ones(n*2)
    p,m,c=component_area_pool_v1(h,l,mass,ids,torch.arange(a))
    assert p.shape==(n,a,16) and len(c)==n and p.numel()//16==16566
    (p*m[...,None]).square().mean().backward()
    assert torch.isfinite(h.grad).all() and torch.isfinite(l.grad).all()


def test_projected_full_bank_matches_all_parameter_and_live_memory_gradients():
    import copy
    from models.rss_vnext.material_component_bank_v1 import project_full_bank_kv_v1,read_projected_full_bank_v1
    torch.manual_seed(7)
    a=nn.MultiheadAttention(16,4,batch_first=True).double()
    reference=copy.deepcopy(a)
    q=torch.randn(1,9,16,dtype=torch.double,requires_grad=True)
    k=torch.randn(1,23,16,dtype=torch.double,requires_grad=True)
    rq=q.detach().clone().requires_grad_();rk=k.detach().clone().requires_grad_()
    y=read_projected_full_bank_v1(a,q,project_full_bank_kv_v1(a,k),max_query_chunk=7,max_pairs=46)
    r=reference(rq,rk,rk,need_weights=False)[0]
    torch.testing.assert_close(y,r)
    y.square().sum().backward();r.square().sum().backward()
    for x,z in zip((q,k,*a.parameters()),(rq,rk,*reference.parameters())):
        torch.testing.assert_close(x.grad,z.grad)
    assert k.grad[-1].abs().sum()>0


def test_projected_bank_respects_query_pair_budget(monkeypatch):
    import pytest
    import torch.nn.functional as F
    from models.rss_vnext.material_component_bank_v1 import project_full_bank_kv_v1,read_projected_full_bank_v1
    a=nn.MultiheadAttention(8,2,batch_first=True).eval()
    q=torch.randn(1,7,8);k=torch.randn(1,17,8)
    original=F.scaled_dot_product_attention;calls=[]
    def counted(q,k,v,**kwargs):
        calls.append((q.shape[2],k.shape[2]))
        return original(q,k,v,**kwargs)
    monkeypatch.setattr(F,"scaled_dot_product_attention",counted)
    projected=project_full_bank_kv_v1(a,k)
    read_projected_full_bank_v1(a,q,projected,max_query_chunk=7,max_pairs=34)
    assert calls==[(2,17),(2,17),(2,17),(1,17)]
    with pytest.raises(ValueError,match="KEY_BUDGET_HOLD"):
        read_projected_full_bank_v1(a,q,projected,max_pairs=16)
