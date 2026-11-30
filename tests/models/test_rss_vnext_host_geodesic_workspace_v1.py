"""Workspace changes must preserve the same graph and learned distribution."""
import copy
import pytest
import torch
from models.rss_vnext.humanoid_reciprocal_skin_v1 import (
    ExactGeodesicReplayWorkspaceV1,HumanoidReciprocalChainBoneSkinV1,
)


@pytest.mark.parametrize("policy",["VERTEX_EDGE_V1","TRIANGLE_STEINER_V2"])
@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="CUDA measurement requires GPU"))])
def test_host_workspace_keeps_distance_and_component_identity(policy,device):
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                    [0.,0.,2.],[1.,0.,2.],[0.,1.,2.]],device=device)
    f=torch.tensor([[0,1,2],[3,4,5]],device=device)
    j=torch.tensor([[0.,0.,0.],[.25,.25,0.],[.2,.3,2.]],device=device)
    args=dict(vertex_xyz=x,faces=f,joint_xyz=j,joint_parents=(-1,0,-1),
              policy=policy,allow_forest=True)
    host=ExactGeodesicReplayWorkspaceV1(host_resident=True)
    a,ac=host.evaluate(**args)
    b,bc=ExactGeodesicReplayWorkspaceV1().evaluate(**args)
    assert a.device.type=="cpu" and not a.requires_grad
    assert ac.device==x.device and torch.equal(ac,bc)
    assert torch.equal(a,b.cpu())
    assert host.evaluate(**args)[0] is a
    changed=x.clone()
    changed[1,0]=.9
    assert host.evaluate(**{**args,"vertex_xyz":changed})[0] is not a


@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason="CUDA measurement requires GPU"))])
def test_full_hierarchy_host_distance_and_global_chain_chunk_gradient_parity(device):
    torch.manual_seed(193)
    n,j=19,9
    model=HumanoidReciprocalChainBoneSkinV1(
        vertex_feature_dim=7,joint_feature_dim=6,hidden_dim=8,
        coarse_rounds=2,fine_rounds=2,chunk=n,
    ).to(device=device,dtype=torch.float64)
    streamed=copy.deepcopy(model)
    for layer in list(streamed.coarse)+list(streamed.fine):
        layer.chunk=4
    base=torch.randn(n,j,device=device,dtype=torch.float64,requires_grad=True)
    v=torch.randn(n,7,device=device,dtype=torch.float64,requires_grad=True)
    bones=torch.randn(j,6,device=device,dtype=torch.float64,requires_grad=True)
    geo=torch.rand(n,j,device=device,dtype=torch.float64)
    groups=torch.tensor([3,1,3,0,4,1,4,0,2],device=device)
    components=torch.arange(n,device=device)%3
    mass=torch.linspace(.1,1.,n,device=device,dtype=torch.float64)
    kw=dict(joint_logits=base,vertex_features=v,joint_features=bones,
            joint_group_ids=groups,vertex_component_ids=components,vertex_mass=mass)
    expected=model(**kw,bone_geodesic=geo)
    got=streamed(**kw,bone_geodesic=geo.cpu())
    torch.testing.assert_close(got,expected,atol=1e-10,rtol=1e-9)
    torch.testing.assert_close(got.sum(-1),torch.ones_like(mass),atol=1e-10,rtol=0)
    probe=torch.randn_like(got)
    a=torch.autograd.grad((expected*probe).sum(),(base,v,bones,*model.parameters()))
    b=torch.autograd.grad((got*probe).sum(),(base,v,bones,*streamed.parameters()))
    for x,y in zip(a,b):
        assert torch.isfinite(y).all()
        torch.testing.assert_close(x,y,atol=1e-9,rtol=1e-8)
    with torch.no_grad():
        replay=streamed(**kw,bone_geodesic=geo.cpu())
    torch.testing.assert_close(replay,got,atol=1e-10,rtol=1e-9)


def test_selected_final_rows_keep_all_vertices_in_reciprocal_context():
    torch.manual_seed(1934)
    n,j=17,7
    model=HumanoidReciprocalChainBoneSkinV1(
        vertex_feature_dim=5,joint_feature_dim=6,hidden_dim=8,
        coarse_rounds=2,fine_rounds=2,chunk=4,
    ).double()
    ids=torch.tensor([1,6,13,16])
    base=torch.randn(n,j,dtype=torch.float64,requires_grad=True)
    v=torch.randn(n,5,dtype=torch.float64,requires_grad=True)
    bones=torch.randn(j,6,dtype=torch.float64,requires_grad=True)
    geo=torch.rand(n,j,dtype=torch.float64)
    groups=torch.tensor([3,0,2,0,3,1,2])
    kw=dict(vertex_features=v,joint_features=bones,joint_group_ids=groups,
            bone_geodesic=geo,vertex_component_ids=torch.arange(n)%3,
            vertex_mass=torch.linspace(.2,1.,n,dtype=torch.float64))
    full=model(joint_logits=base,**kw)
    selected=model(joint_logits=base[ids],output_vertex_ids=ids,**kw)
    assert selected.shape==(len(ids),j)
    torch.testing.assert_close(full[ids],selected,atol=1e-10,rtol=1e-9)
    probe=torch.randn_like(selected)
    inputs=(base,v,bones,*model.parameters())
    a=torch.autograd.grad((full[ids]*probe).sum(),inputs,retain_graph=True)
    b=torch.autograd.grad((selected*probe).sum(),inputs)
    for x,y in zip(a,b):
        torch.testing.assert_close(x,y,atol=1e-9,rtol=1e-8)
    outside=torch.ones(n,dtype=torch.bool)
    outside[ids]=False
    assert b[0][outside].abs().sum()==0  # final base logits are local
    assert b[1][outside].abs().sum()>0   # global geometry context survives
    with pytest.raises(ValueError,match="OUTPUT_VERTEX_ADDRESS"):
        model(joint_logits=base[ids],output_vertex_ids=ids.flip(0),**kw)
