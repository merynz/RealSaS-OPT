import torch
from models.rss_vnext.experts.axis.native_graph_chain_boundary_v1 import (
    NativeGraphChainBoundaryV1, chain_boundary_sites_v1, split_chain_boundaries_v1,
)
from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6, AXISRigProgramModelV6

def test_native_boundary_split_and_unknown_gradient():
    paths=((0,1,2,3),(3,4),(3,5,6))
    sites=chain_boundary_sites_v1(paths)
    assert sites==((0,1,2),(1,2,3),(3,5,6))
    assert split_chain_boundaries_v1(paths,(False,True,False))==((0,1,2),(2,3),(3,4),(3,5,6))
    z=torch.tensor([0.,0.,0.],requires_grad=True)
    loss=NativeGraphChainBoundaryV1.qualified_loss(z,torch.tensor([False,True,False]),torch.tensor([True,True,False]))
    loss.backward()
    assert z.grad[0]>0 and z.grad[1]<0 and z.grad[2]==0

def test_native_boundary_actual_owner_and_permutation():
    axis=AXISRigProgramModelV6(AXISRigProgramConfigV6(scene_dim=16,hidden_dim=16,layers=1,heads=4,
       max_pointer_entities=32,max_sequence_length=64,coord_bins=16,skin_vocab_size=16))
    assert not any(k.startswith("native_chain_boundary.") for k in axis.state_dict())
    m=axis.enable_native_chain_boundary_v1(4).eval()
    assert any(k.startswith("native_chain_boundary.") for k in axis.state_dict())
    h=torch.randn(7,16); c=torch.randn(7,4)
    sites=((0,1,2),(3,4,5))
    p=torch.tensor([5,1,3,0,4,6,2]); inv=p.argsort()
    new=tuple(tuple(int(inv[i]) for i in x) for x in sites)
    torch.testing.assert_close(m(h,c,sites),m(h[p],c[p],new),atol=1e-6,rtol=1e-6)
