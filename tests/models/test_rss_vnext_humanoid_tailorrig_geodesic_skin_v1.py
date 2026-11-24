from __future__ import annotations

import pytest
import torch

from models.rss_vnext.humanoid_tailorrig_geodesic_skin_v1 import (
    axis_joint_geometry_v1,surface_bone_segment_geodesic_v1,
    HumanoidReciprocalChainBoneSkinV1,
)


def test_geodesic_sees_surface_fold_and_disconnected_components():
    # A folded but connected strip: v0/v3 are geometrically close despite
    # a length-3 surface walk; geodesic must not jump the fold.
    xyz=torch.tensor([
        [0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.],
        [.0,.0,.02],[1.,.0,.02],[.0,1.,.02],
    ],dtype=torch.float32)
    faces=torch.tensor([
        [0,1,2],[0,2,3],[4,5,6],
    ],dtype=torch.long)
    joint=torch.tensor([
        [0.,0.,0.],[0.,0.,.01],
    ],dtype=torch.float32)
    gd=surface_bone_segment_geodesic_v1(
        vertex_xyz=xyz,faces=faces,joint_xyz=joint,
        joint_parents=(-1,0),
    )
    assert gd.shape==(7,2)
    assert torch.isfinite(gd).all()
    # Disconnected cloth surface is reachable only via its own bone seed:
    # shortest path cannot jump directly between the two cloth components.
    assert gd[6,0]>gd[4,0]
    assert gd[3,0]>gd[0,0]
    with pytest.raises(ValueError,match="PARENT_GRAPH_INVALID"):
        axis_joint_geometry_v1(
            coord_indices=torch.ones(2,3,dtype=torch.long),
            parents=(-1,-1),coord_min=-1.,coord_max=1.,coord_bins=256,
        )


def test_train_and_hard_replay_same_geodesic_inputs_and_gradients():
    torch.manual_seed(416)
    module=HumanoidReciprocalChainBoneSkinV1(
        vertex_feature_dim=7,joint_feature_dim=6,
        hidden_dim=12,coarse_rounds=4,fine_rounds=8,chunk=3,
    )
    vertices=torch.randn(9,7,requires_grad=True)
    bones=torch.randn(5,6,requires_grad=True)
    logits=torch.randn(9,5,requires_grad=True)
    dist=torch.rand(9,5)
    groups=torch.tensor([-1,0,0,1,1],dtype=torch.long)
    output=module(
        joint_logits=logits,vertex_features=vertices,
        joint_features=bones,joint_group_ids=groups,
        bone_geodesic=dist,
    )
    assert output.shape==(9,5)
    assert torch.allclose(output.sum(dim=1),torch.ones(9),atol=1e-5)
    loss=(output**2).sum()
    loss.backward()
    assert logits.grad is not None and logits.grad.abs().sum()>0
    assert vertices.grad is not None and vertices.grad.abs().sum()>0
    assert bones.grad is not None and bones.grad.abs().sum()>0
    with torch.no_grad():
        replay=module(
            joint_logits=logits,vertex_features=vertices,
            joint_features=bones,joint_group_ids=groups,
            bone_geodesic=dist,
        )
    assert torch.allclose(output,replay,rtol=0.,atol=1e-6)


def test_no_source_geodesic_can_use_unqualified_seams():
    verts=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    faces=torch.tensor([[0,1,2]],dtype=torch.long)
    joints=torch.tensor([[0.,0.,0.]])
    with pytest.raises(ValueError,match="MSTAR_OR_BONE_INVALID"):
        surface_bone_segment_geodesic_v1(
            vertex_xyz=verts,faces=faces.float(),
            joint_xyz=joints,joint_parents=(-1,),
        )


@pytest.mark.parametrize("with_prior",[False,True])
def test_reciprocal_stream_matches_dense_values_and_gradients(with_prior):
    from models.rss_vnext.humanoid_tailorrig_geodesic_skin_v1 import _ReciprocalLayer
    import math
    import torch.nn.functional as F

    torch.manual_seed(731)
    layer=_ReciprocalLayer(7,3).double()
    vertices=torch.randn(11,7,dtype=torch.double,requires_grad=True)
    structural=torch.randn(5,7,dtype=torch.double,requires_grad=True)
    distances=torch.rand(11,5,dtype=torch.double,requires_grad=True)
    temperature=torch.tensor(.4,dtype=torch.double,requires_grad=True)
    prior=(torch.randn(11,5,dtype=torch.double,requires_grad=True)
           if with_prior else None)
    actual=layer(vertices,structural,distances,temperature,group_prior=prior)
    vs=layer.vertex_norm(vertices)
    st=layer.structure_norm(structural)
    scores=vs@st.T/math.sqrt(vs.shape[1])-F.softplus(temperature)*distances
    if prior is not None:
        scores=scores+prior
    attention=scores.softmax(dim=-1)
    expected=(
        vertices+layer.vertex_delta(attention@st),
        structural+layer.structure_delta(
            attention.T@vs/attention.sum(dim=0).clamp_min(1.e-8)[:,None],
        ),
    )
    for x,y in zip(actual,expected):
        torch.testing.assert_close(x,y,rtol=1.e-10,atol=1.e-11)
    inputs=(vertices,structural,distances,temperature,*layer.parameters())
    if prior is not None:
        inputs=(*inputs,prior)
    actual_grad=torch.autograd.grad(sum(x.square().sum() for x in actual),inputs)
    expected_grad=torch.autograd.grad(sum(x.square().sum() for x in expected),inputs)
    for x,y in zip(actual_grad,expected_grad):
        torch.testing.assert_close(x,y,rtol=1.e-9,atol=1.e-10)
    with torch.no_grad():
        replay=layer(vertices,structural,distances,temperature,group_prior=prior)
    for x,y in zip(replay,expected):
        torch.testing.assert_close(x,y,rtol=1.e-10,atol=1.e-11)


def test_geodesic_joint_chunks_exactly_replay_full_scipy_result(monkeypatch):
    import scipy.sparse.csgraph as graph
    import models.rss_vnext.humanoid_tailorrig_geodesic_skin_v1 as module
    real=graph.dijkstra
    calls=[]
    def capture(*args,**kwargs):
        calls.append(len(kwargs["indices"]))
        return real(*args,**kwargs)
    monkeypatch.setattr(graph,"dijkstra",capture)
    xyz=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                      [0.,0.,2.],[1.,0.,2.],[0.,1.,2.]])
    faces=torch.tensor([[0,1,2],[3,4,5]])
    joints=torch.tensor([[0.,0.,0.],[0.,0.,1.],[0.,0.,2.],
                         [.4,.4,0.],[.4,.4,2.]])
    args=dict(vertex_xyz=xyz,faces=faces,joint_xyz=joints,
              joint_parents=(-1,0,1,0,2),return_component_ids=True)
    monkeypatch.setattr(module,"geodesic_dijkstra_joint_chunk_v1",lambda **_:5)
    expected,labels=module.surface_bone_segment_geodesic_v1(**args)
    assert calls==[5]
    calls.clear()
    monkeypatch.setattr(module,"geodesic_dijkstra_joint_chunk_v1",lambda **_:2)
    actual,labels2=module.surface_bone_segment_geodesic_v1(**args)
    assert calls==[2,2,1]
    assert torch.equal(actual,expected)
    assert torch.equal(labels,labels2)


def test_real_dense_rig_workspace_is_bounded_without_dropping_joint_ids():
    from models.rss_vnext.humanoid_skin_capacity_v1 import (
        geodesic_dijkstra_joint_chunk_v1,MAX_GEODESIC_DIJKSTRA_WORKSPACE_BYTES,
    )
    v,j=55794,495
    chunk=geodesic_dijkstra_joint_chunk_v1(vertex_count=v,joint_count=j)
    assert 0<chunk<j
    assert chunk*(v+j)*8<=MAX_GEODESIC_DIJKSTRA_WORKSPACE_BYTES


@pytest.mark.parametrize("amp_dtype",[torch.bfloat16,torch.float16])
def test_hierarchy_probability_island_preserves_simplex_and_gradients_under_amp(amp_dtype):
    torch.manual_seed(117)
    module=HumanoidReciprocalChainBoneSkinV1(
        vertex_feature_dim=7,joint_feature_dim=6,hidden_dim=8,
        coarse_rounds=1,fine_rounds=1,chunk=3,
    )
    vertices=torch.randn(11,7,dtype=amp_dtype,requires_grad=True)
    bones=torch.randn(5,6,dtype=amp_dtype,requires_grad=True)
    logits=torch.randn(11,5,dtype=amp_dtype,requires_grad=True)
    distance=torch.rand(11,5)*100
    groups=torch.tensor([-1,0,0,1,1])
    components=torch.tensor([0]*5+[1]*6)
    args=dict(joint_logits=logits,vertex_features=vertices,
              joint_features=bones,joint_group_ids=groups,
              bone_geodesic=distance,vertex_component_ids=components)
    with torch.autocast(device_type="cpu",dtype=amp_dtype):
        out=module(**args)
    assert out.dtype==torch.float32
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.sum(-1),torch.ones(11),atol=1.e-5,rtol=0.)
    out.square().sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert vertices.grad is not None and torch.isfinite(vertices.grad).all()
    assert bones.grad is not None and torch.isfinite(bones.grad).all()
    assert module.bone_scorer.weight.grad.abs().sum()>0
    with torch.no_grad():
        replay=module(**args)
    torch.testing.assert_close(out,replay,atol=0.,rtol=0.)


def test_half_geometry_does_not_quantize_geodesic_probability_cue():
    xyz=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=torch.float16)
    faces=torch.tensor([[0,1,2]])
    joints=torch.tensor([[.2,.3,0.]],dtype=torch.float16)
    args=dict(faces=faces,joint_parents=(-1,))
    result=surface_bone_segment_geodesic_v1(
        vertex_xyz=xyz,joint_xyz=joints,**args,
    )
    reference=surface_bone_segment_geodesic_v1(
        vertex_xyz=xyz.float(),joint_xyz=joints.float(),**args,
    )
    assert result.dtype==torch.float32
    assert torch.equal(result,reference)


def test_reciprocal_surface_measure_invariant_to_duplicate_quadrature():
    """Splitting one quadrature mass must not change structure readback."""
    from models.rss_vnext.humanoid_tailorrig_geodesic_skin_v1 import _ReciprocalLayer
    torch.manual_seed(23)
    module=_ReciprocalLayer(8,2).double()
    v=torch.randn(4,8,dtype=torch.double,requires_grad=True)
    s=torch.randn(3,8,dtype=torch.double,requires_grad=True)
    gd=torch.rand(4,3,dtype=torch.double)
    temp=torch.tensor(.3,dtype=torch.double)
    mass=torch.tensor([.1,.2,.3,.4],dtype=torch.double)
    original=module(v,s,gd,temp,vertex_mass=mass)
    ids=torch.tensor([0,1,1,2,3])
    refined=module(v[ids],s,gd[ids],temp,
                   vertex_mass=mass.new_tensor([.1,.1,.1,.3,.4]))
    torch.testing.assert_close(original[1],refined[1],atol=1e-11,rtol=1e-10)
    torch.testing.assert_close(original[0][ids],refined[0],atol=1e-11,rtol=1e-10)
    g1=torch.autograd.grad(original[1].square().sum(),(v,s))
    g2=torch.autograd.grad(refined[1].square().sum(),(v,s))
    for a,b in zip(g1,g2):
        torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-9)


def test_full_hierarchy_surface_mass_duplicate_query_and_component_pool():
    torch.manual_seed(24)
    model=HumanoidReciprocalChainBoneSkinV1(
        vertex_feature_dim=5,joint_feature_dim=6,hidden_dim=8,
        coarse_rounds=2,fine_rounds=2,chunk=2,
    ).double()
    x=torch.randn(4,5,dtype=torch.double)
    j=torch.randn(3,6,dtype=torch.double)
    l=torch.randn(4,3,dtype=torch.double)
    d=torch.rand(4,3,dtype=torch.double)
    c=torch.tensor([0,0,1,1])
    g=torch.tensor([0,0,1])
    m=torch.tensor([.1,.2,.3,.4],dtype=torch.double)
    a=model(joint_logits=l,vertex_features=x,joint_features=j,
            joint_group_ids=g,bone_geodesic=d,vertex_component_ids=c,
            vertex_mass=m)
    ix=torch.tensor([0,1,1,2,3])
    b=model(joint_logits=l[ix],vertex_features=x[ix],joint_features=j,
            joint_group_ids=g,bone_geodesic=d[ix],vertex_component_ids=c[ix],
            vertex_mass=m.new_tensor([.1,.1,.1,.3,.4]))
    torch.testing.assert_close(a[ix],b,atol=1e-10,rtol=1e-9)
    with pytest.raises(ValueError,match="SURFACE_MASS_INVALID"):
        model(joint_logits=l,vertex_features=x,joint_features=j,
              joint_group_ids=g,bone_geodesic=d,vertex_mass=m*0)
