import torch
from torch import nn
import pytest
from models.rss_vnext.latent_domain_readout_v1 import LatentBanks,LatentDomainReadout
from models.rss_vnext.reference_mechanical_operators_v1 import BodyAlignment, HierarchicalJointEncoder, LabelPrefix
from models.rss_vnext.reference_chain_skin_v1 import ReferenceChainSkin,skin_losses
from models.rss_vnext.reference_skin_geometry_v1 import random_skin_poses


def fixture():
    torch.manual_seed(31)
    surf=nn.Linear(6,4); art=nn.Linear(6,5)
    banks=LatentBanks(surf(torch.randn(1,8,6)), art(torch.randn(1,3,6)))
    r=LatentDomainReadout(query_dim=6,surface_dim=4,articulation_dim=5,width=8,heads=2)
    q=torch.randn(1,5,6)
    return surf,art,banks,r,q


def test_bank_order_and_cardinality():
    _,_,b,r,q=fixture(); expected=r(q,b)
    p=LatentBanks(b.surface[:,torch.randperm(8)],b.articulation[:,torch.randperm(3)])
    torch.testing.assert_close(r(q,p),expected,atol=1e-6,rtol=1e-5)
    assert r(q[:,:2],LatentBanks(b.surface[:,:4],b.articulation[:,:1])).shape==(1,2,8)
    assert not torch.allclose(r(q,LatentBanks(b.surface*0,b.articulation)),expected)
    assert not torch.allclose(r(q,LatentBanks(b.surface,b.articulation*0)),expected)
    with pytest.raises(ValueError): r(q,LatentBanks(b.surface[:,:0],b.articulation))


def test_axis_body_aux_loss_reaches_both_bank_producers():
    s,a,b,r,q=fixture(); m=BodyAlignment(width=8,heads=2,bands=2,layers=2)
    joints=torch.tensor([[[0.,0,0],[0.,.3,0],[.3,.4,0]]]); parents=(-1,0,1)
    memory=r(q,b); pred,_=m(joints,memory,parents)
    aux=HierarchicalJointEncoder(8,2,2); prefix=LabelPrefix(8,2,10,structure_first=True)
    h=prefix(memory,aux(pred,memory,parents),torch.tensor([3]))
    (pred.square().mean()+h.square().mean()).backward()
    assert s.weight.grad.norm()>0 and a.weight.grad.norm()>0


def test_native_skin_gradient_no_mesh_decode():
    s,a,b,r,q=fixture(); joints=torch.tensor([[[0.,0,0],[0.,.3,0],[.3,.4,0]]]); parents=(-1,0,1)
    # Surface-local identities are independent of the global bank addresses.
    z=nn.Linear(4,4); v=torch.randn(1,7,3)*.2; normal=torch.randn_like(v)
    v[:,1]=v[:,0]; normal[:,1]=normal[:,0]
    local=z(torch.randn(1,7,4)); local.retain_grad()
    dense_read=LatentDomainReadout(query_dim=10,surface_dim=4,articulation_dim=5,width=8,heads=2)
    skin=ReferenceChainSkin(width=8,heads=2,bands=2,structure_first=True,chunk=3)
    dist=torch.rand(1,7,3); dist[:,1]=dist[:,0]
    out=skin(dense_read(torch.cat((v,normal,local),-1),b),r(q,b),joints,parents,dist)
    weights=torch.rand(1,7,3).softmax(-1)
    transforms=random_skin_poses(joints,parents,max_angle_degrees=15,generator=torch.Generator().manual_seed(9))
    loss=skin_losses(out,weights,v,transforms,torch.zeros(1,7,dtype=torch.long),weights=dict(skin=1.,deformation=1.,chain=1.,semantic=1.))['total']
    loss.backward()
    assert s.weight.grad.norm()>0 and a.weight.grad.norm()>0 and z.weight.grad.norm()>0 and local.grad.norm()>0
    # No output mesh decoder is in the graph. Arbitrary new domain shape is allowed.
    with torch.no_grad():
        other=LatentBanks(b.surface[:,:4],b.articulation[:,:2]); v2=v[:,:5]; local2=local[:,:5]
        result=skin(dense_read(torch.cat((v2,normal[:,:5],local2),-1),other),r(q[:,:3],other),joints[:,:2],(-1,0),dist[:,:5,:2])
        assert result['weights'].shape==(1,5,2)
        torch.testing.assert_close(result['weights'].sum(-1),torch.ones(1,5))
