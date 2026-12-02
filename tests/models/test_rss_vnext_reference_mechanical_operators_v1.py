import torch
import torch.nn.functional as F
from models.rss_vnext.reference_mechanical_operators_v1 import (
    BodyAlignment, EdgeConv, ReciprocalAttention, LabelPrefix, body_loss, skeleton_paths,
)
from models.rss_vnext.reference_chain_skin_v1 import ReferenceChainSkin, skin_losses


def test_reference_body_and_edge_operator():
    torch.manual_seed(17)
    p=(-1,0,1,1,2,3); d=32
    x=torch.randn(2,6,3); mesh=torch.randn(2,12,d,requires_grad=True)
    m=BodyAlignment(width=d,heads=4,bands=4,layers=3)
    y,h=m(x,mesh,p)
    loss=body_loss(y,x,p,m.semantic_logits(mesh),torch.randint(11,(2,12)),root_projection='point')
    loss['total'].backward()
    assert all(a.grad is not None and torch.isfinite(a.grad).all() for a in m.parameters())
    edge=EdgeConv(d); a=torch.randn(2,6,d,requires_grad=True)
    out=edge(a,p); ref=[]
    for i in range(6):
        ns=[j for j in range(6) if p[j]==i or p[i]==j]
        q=a[:,i:i+1].expand(-1,len(ns),-1)
        ref.append(edge.edge(torch.cat((q,a[:,ns]-q),-1)).max(1).values)
    torch.testing.assert_close(out,torch.stack(ref,1))
    assert sum(len(c)-1 for c in skeleton_paths(p))==5


def test_reference_independent_reciprocal_and_label_prefix():
    torch.manual_seed(17); d=32; heads=4
    m=ReciprocalAttention(d,heads,structure_first=False)
    v=torch.randn(1,7,d,requires_grad=True); s=torch.randn(1,3,d,requires_grad=True)
    a,b=m(v,s)
    def manual(mod,q,mem):
        p=mod.attn; w=p.in_proj_weight; bias=p.in_proj_bias; hd=d//heads
        q,k,z=[F.linear(t,w[i*d:(i+1)*d],bias[i*d:(i+1)*d]).reshape(1,-1,heads,hd).transpose(1,2) for i,t in enumerate((q,mem,mem))]
        z=((q@k.transpose(-1,-2)/hd**.5).softmax(-1)@z).transpose(1,2).reshape(1,-1,d)
        return p.out_proj(z)
    ar=v+manual(m.s_to_v,m.vn(v),s)
    br=s+manual(m.v_to_s,m.sn(s),ar)
    torch.testing.assert_close(a,ar);torch.testing.assert_close(b,br)
    (a.square().mean()+b.square().mean()).backward()
    assert all(p.grad is not None and p.grad.norm()>0 for p in m.parameters())
    label=LabelPrefix(d,heads,10,structure_first=True)
    mesh=torch.randn(2,12,d); body=torch.randn(2,6,d)
    pre=label(mesh,body,torch.tensor([0,1]))
    assert pre.shape==(2,20,d)
    pre.square().mean().backward()
    assert label.label.weight.grad[0].norm()>0 and label.label.weight.grad[2].norm()==0
    q=torch.randperm(12)
    torch.testing.assert_close(pre[:,12:],label(mesh[:,q],body,torch.tensor([0,1]))[:,12:],atol=1e-6,rtol=1e-5)


def test_reference_chain_skin_three_pose_objective():
    torch.manual_seed(25);p=(-1,0,1,1,2,3);d=32
    m=ReferenceChainSkin(width=d,heads=4,bands=4,structure_first=False,chunk=3)
    v=torch.randn(1,9,d,requires_grad=True); mesh=torch.randn(1,12,d)
    out=m(v,mesh,torch.randn(1,6,3),p,torch.rand(1,9,6))
    w=torch.rand(1,9,6).softmax(-1); x=torch.rand(1,9,3)
    t=torch.eye(4).repeat(1,3,6,1,1);t[:,:,:,:3,3]=torch.randn(1,3,6,3)*.1
    loss=skin_losses(out,w,x,t,torch.randint(21,(1,9)),weights=dict(skin=1.,deformation=1.,chain=1.,semantic=1.))
    loss['total'].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    torch.testing.assert_close(out['weights'].sum(-1),torch.ones(1,9))
    torch.testing.assert_close(out['chain'].sum(-1),torch.ones(1,9))
    assert len(m.coarse)==4 and len(m.fine)==8
    assert out['chain_ids'].tolist()==[0,1,2,3,2,3]
