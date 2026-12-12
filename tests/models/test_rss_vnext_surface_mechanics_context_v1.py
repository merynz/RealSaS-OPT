from __future__ import annotations

"""Full H(x) and separate garment-vs-body surface identity remain learnable.

Synthetic mesh is a gradient/identity regression, not a performance result.
"""
from dataclasses import replace

import pytest
import torch

from models.rss_vnext import (
    RSSvNextConfig, RSSvNextPatchEncoderForTests,
    RSSvNextUnifiedCharacterModel,
)
from models.rss_vnext.tessa_seeded_surface_v1 import (
    build_tessa_seeded_surface_v1,
)
from tests.models.test_rss_vnext_unified_character_model import sequence_two_joints


def _net():
    torch.manual_seed(710)
    torch.set_num_threads(1)
    cfg = RSSvNextConfig.tiny_for_test()
    return RSSvNextUnifiedCharacterModel(
        cfg, vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim),
    ).train()


def _state(net):
    rgba = torch.rand(1, 2, 4, 8, 8)
    cam = torch.zeros(1, 2, 13)
    cam[..., 3] = cam[..., 7] = cam[..., 11] = cam[..., 12] = 1
    state, _, _ = net.encode_observations(rgba, cam)
    return state


def _seed(x=None, component=None):
    if x is None:
        x = torch.tensor([[
            [-0.35, 0.3, 0.0], [0.4, 0.3, 0.0],
            [-0.35, -0.45, 0.0], [0.4, -0.45, 0.0],
        ]], requires_grad=True)
    if component is None:
        component = torch.zeros(x.shape[1], dtype=torch.long)
    return build_tessa_seeded_surface_v1(
        iris_surface_xyz=x,
        iris_surface_faces=torch.tensor([[0, 2, 1], [1, 2, 3]]),
        component_ids_by_vertex=component,
        scene_sha256="a" * 64, original_surface_sha256="b" * 64,
    )


def test_seeded_axis_mira_same_mesh_full_h_and_hard_fsq_decoding():
    net = _net()
    state = _state(net)
    seed = _seed()
    result = net.build_seeded_mechanics_candidate_v1(
        state, seed, rig_sequence=sequence_two_joints(),
    )
    m = result["mesh_candidate"]
    assert m.seeded_surface is seed
    assert m.faces is seed.faces
    assert m.local_features.shape == m.mechanics_local_features.shape
    assert result["axis_control_conditioning"] == (
        "FULL_RAW_H_PLUS_ALL_INDEXED_FACE_CONTEXT"
    )
    assert torch.allclose(m.local_features, m.mechanics_local_features)
    w = result["skin_weight_proposal"]
    hard = result["discrete_skin_weight_proposal"]
    assert w.shape == hard.shape == (1, seed.xyz.shape[1], 2)
    torch.testing.assert_close(w, hard, atol=1e-5, rtol=1e-5)
    assert result["dynamic_mesh_candidate"].source_mesh is m
    # Neither H -> face context nor H -> MIRA is detached.
    loss = (w[:, :, 0] - 0.35).square().mean()
    loss.backward()
    last = net.surface_mechanics_context.conditioner[-1]
    assert last.weight.grad is not None
    assert last.weight.grad.abs().sum() > 0
    assert net.iris.scene.scene_queries.grad is not None
    assert net.iris.scene.scene_queries.grad.abs().sum() > 0
    assert seed.xyz.grad is not None and seed.xyz.grad.abs().sum() > 0


def test_coincident_covering_and_body_remain_distinguishable_with_same_H():
    net = _net()
    state = _state(net)
    # Two disconnected shells coincide in XYZ; they must not weld.
    xyz = torch.tensor([[
        [-0.2, 0.2, 0.0], [0.4, 0.2, 0.0], [-0.2, -0.4, 0.0],
        [-0.2, 0.2, 0.0], [0.4, 0.2, 0.0], [-0.2, -0.4, 0.0],
    ]], requires_grad=True)
    seed = build_tessa_seeded_surface_v1(
        iris_surface_xyz=xyz,
        iris_surface_faces=torch.tensor([[0, 2, 1], [3, 5, 4]]),
        component_ids_by_vertex=torch.tensor([0, 0, 0, 1, 1, 1]),
        scene_sha256="a"*64, original_surface_sha256="b"*64,
    )
    mesh = net.mesh_bridge.forward_seeded(
        state.scene_triplanes, seed,
        refine=net.surface_refine, semantics=net.semantic,
        affordances=net.affordance, graphics=net.graphics,
        quality=net.deformation_quality, udf=net.udf,
        sign_logit=net.sign_logit, role_head=net.presentation_role_head,
        role_schema_id=net.cfg.semantic_role_schema_id,
    )
    # Geometry/H identical for first and second component. The original
    # semantic evidence can DIFFER when source-qualified 3D supervision exists.
    assert torch.allclose(mesh.local_features[:, 0], mesh.local_features[:, 3])
    roles = mesh.presentation_role_logits.detach().clone()
    roles[0, :3] = torch.tensor([-8., -8., 8., -8.])
    roles[0, 3:] = torch.tensor([-8., -8., -8., 8.])
    roles.requires_grad_()
    mesh = replace(mesh, presentation_role_logits=roles)
    ctx = net.surface_mechanics_context
    with torch.no_grad():
        ctx.conditioner[-1].weight.normal_(0, 0.15)
    augmented = ctx(mesh)
    assert not torch.allclose(augmented[:, 0], augmented[:, 3], atol=1e-6)
    assert torch.allclose(mesh.local_features[:, 0], mesh.local_features[:, 3])
    (augmented[:, 3] - augmented[:, 0]).square().mean().backward()
    assert roles.grad is not None
    assert roles.grad.abs().sum() > 0
    assert xyz.grad is not None
    assert torch.isfinite(xyz.grad).all()


def test_conditioned_MIRA_features_have_explicit_shape_and_address_check():
    net = _net()
    state = _state(net)
    mesh = net.build_seeded_mechanics_candidate_v1(state, _seed())["mesh_candidate"]
    with pytest.raises(ValueError, match="MECHANICS_FEATURE_ADDRESS_DRIFT"):
        replace(
            mesh, mechanics_local_features=torch.randn(
                1, mesh.rest_vertices_iris.shape[1] - 1,
                net.cfg.iris.local_feature_dim,
            ),
        ).validate()


def test_native_incidence_context_preserves_nonmanifold_faces_without_product_qualification():
    from models.rss_vnext.surface_mechanics_context_v1 import RSSvNextSurfaceMechanicsContextV1
    ctx=RSSvNextSurfaceMechanicsContextV1(carrier_dim=4,role_count=2,region_count=2,affordance_count=2)
    # Same incidence pattern as actual SK175: one edge has four
    # oriented face occurrences, including a reversed triangle.
    f=torch.tensor([[0,1,2],[2,3,0],[0,3,2],[2,4,0]])
    x=torch.tensor([[[0.,0.,0.],[0.,1.,0.],[1.,0.,0.],[0.,-1.,0.],[0.,0.,1.]]])
    h=torch.randn(1,5,4,requires_grad=True)
    kw=dict(h=h,xyz=x,faces=f,normals=torch.ones_like(x),
        roles=torch.zeros(1,5,2),regions=torch.zeros(1,5,2),afford=torch.zeros(1,5,2),
        vertex_component_ids=torch.zeros(5,dtype=torch.long),
        face_component_ids=torch.zeros(4,dtype=torch.long))
    with pytest.raises(ValueError,match="RSS_VNEXT_MECHANICS_CONTEXT_NONMANIFOLD_EDGE"):
        ctx.forward_indexed(**kw)
    capture=[]
    handle=ctx.conditioner.register_forward_pre_hook(lambda _,args:capture.append(args[0].detach()))
    y=ctx.forward_indexed(**kw,native_incidence_only=True)
    handle.remove()
    assert torch.equal(y,h) and torch.equal(kw["faces"],f)
    # Exact raw face multiplicity, not deduplicated or fictitious manifold.
    torch.testing.assert_close(capture[0][:,-2],torch.tensor([.8,.5,.8,2/3,.5]))
    torch.testing.assert_close(capture[0][:,-1],torch.tensor([1.,1.,1.,0.,1.]))
    y.square().mean().backward()
    assert torch.isfinite(h.grad).all()
    assert ctx.conditioner[-1].weight.grad.abs().sum()>0
    with pytest.raises(ValueError,match="RSS_VNEXT_MECHANICS_CONTEXT_NONMANIFOLD_EDGE"):
        ctx.forward_indexed(**kw)
    # Old and native routes agree exactly for ordinary incidence.
    kw["faces"]=f[:1];kw["face_component_ids"]=torch.zeros(1,dtype=torch.long)
    assert torch.equal(ctx.forward_indexed(**kw),ctx.forward_indexed(**kw,native_incidence_only=True))
