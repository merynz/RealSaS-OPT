import torch
from types import SimpleNamespace
from models.rss_vnext.material_hybrid_pair_pointer_v1 import MaterialHybridPairPointerV1

def test_hybrid_knn_exact_ties_and_full_global_escape():
    torch.manual_seed(41)
    p=MaterialHybridPairPointerV1(8).double()
    x=torch.randn(300,3,dtype=torch.float64);x[:3]=0
    bank=p.neighbor_bank(x)
    exact=(x[:,None]-x[None]).square().sum(-1).argsort(dim=-1,stable=True)[:,:256]
    assert torch.equal(bank,exact)
    h=torch.randn(300,8,dtype=torch.float64,requires_grad=True)
    q=h[:1];u=torch.tensor([0]);lo=torch.zeros_like(u);hi=p.maxrank(u,len(h))
    key=p.vertex_key(h)
    far=next(i for i in range(1,len(h)) if i not in bank[0].tolist())
    loss=p.score(q,u,lo,hi,h,x,key,bank,target=torch.tensor([far]))
    assert torch.isfinite(loss).all()
    loss.sum().backward()
    assert p.gate.weight.grad is not None and p.vertex_key.weight.grad is not None

def test_hybrid_unique_multiplicity_loss_and_free_grammar():
    torch.manual_seed(12)
    p=MaterialHybridPairPointerV1(8).double()
    f=torch.tensor([[0,1,2],[0,1,2],[0,2,3],[2,3,4],[4,5,6]])
    off=torch.tensor([0,3,7]);t=SimpleNamespace(face_addresses=f,raw_vertex_ids=torch.arange(7),record_offsets=off)
    h=torch.randn(7,8,dtype=torch.float64,requires_grad=True)
    x=torch.randn(7,3,dtype=torch.float64,requires_grad=True)
    o=SimpleNamespace(features=h,xyz=x,offsets=off)
    ev=p.events(t)
    assert ev[5].tolist()==[2,0,1,0,1,0,0] and ev[6].tolist()==[2,1,1,1]
    terms=p.native_loss(o,t,chunk=2)
    assert set(terms)=={"stop","within","cross","multiplicity"}
    sum(terms.values()).backward()
    assert torch.isfinite(h.grad).all() and torch.isfinite(x.grad).all()
    with torch.no_grad():
        p.length[-1].weight.zero_();p.length[-1].bias.fill_(-10);p.length[-1].bias[1]=10
        p.repeat[-1].weight.zero_();p.repeat[-1].bias.fill_(-10);p.repeat[-1].bias[1]=10
    faces=p.emit(o,max_faces=20,max_steps_per_owner=8)
    assert faces.shape==(10,3) and torch.equal(faces[::2],faces[1::2])
    assert bool((faces[:,0,None]<faces[:,1:]).all()) and bool((faces[:,1]!=faces[:,2]).all())
