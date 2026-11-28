from __future__ import annotations

"""CPU source-admission regression, NOT native corpus/GPU or cloth proof."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from models.rss_vnext.product_mstar_pose_graphics_v1 import (
    NativeMstarPoseRasterTargetV1, NativeMstarPoseRasterWeightsV1,
    qualified_product_mstar_pose_loss_v1, render_posed_indexed_mstar_v1,
    SCHEMA, VISIBLE_POLICY, masked_presentation_edge_loss_v1,
)
from models.rss_vnext.training_engine import source_surface_tensor_sha256
from models.rss_vnext.realsas_virtual_camera_policy_v1 import (
    target_canonical_and_six_cameras_v1,
)
from tests.models.test_rss_vnext_product_seeded_training_route_v1 import (
    _scenario,
)


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(20261120)
    torch.set_num_threads(1)


def _pose_case(monkeypatch):
    model, batch, *_ = _scenario(monkeypatch)
    state = model.encode_generated_multiview(
        batch.rgba, None,
        generated_rgba=batch.product_generated_rgba,
        generated_normals=batch.product_generated_normals,
        generated_cameras=batch.product_generated_cameras,
        generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
        source_binding_sha256=batch.product_source_binding_sha256,
    )
    original = batch.seeded_tessa_source_teacher.source_xyz
    faces = torch.tensor(
        [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]],
        dtype=torch.long,
    )
    _, six = target_canonical_and_six_cameras_v1(
        1, device="cpu", dtype=original.dtype,
    )
    return model, batch, state, original[None], faces, six[:, :1]


def test_canonical_surface_appearance_stays_stable_under_pose_depth_translation(
    monkeypatch,
):
    model, batch, state, rest, faces, cameras = _pose_case(monkeypatch)
    raster = lambda pose: render_posed_indexed_mstar_v1(
        rest_xyz=rest, posed_xyz=pose, faces=faces,
        scene_triplanes=state.scene_triplanes, iris=model.iris,
        graphics_head=model.graphics, role_head=model.presentation_role_head,
        cameras=cameras, height=16, width=16,
    )
    a = raster(rest)
    # Camera-forward translation changes depth, NOT canonical UV/color.
    forward = cameras[0, 0, 9:12]
    b = raster(rest + 0.055 * forward)
    torch.testing.assert_close(a.rgb_white, b.rgb_white, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(a.alpha, b.alpha, atol=1e-4, rtol=1e-4)
    assert not torch.equal(a.depth, b.depth)
    assert a.raster_backend_id.startswith("BUSTED_TORCH")
    assert a.authority == "MODEL_POSED_MSTAR_RENDER_NOT_SOURCE_TRUTH"


def test_posed_mstar_raster_backpropagates_to_geometry_and_graphics(
    monkeypatch,
):
    model, batch, state, rest, faces, cameras = _pose_case(monkeypatch)
    xyz = rest.detach().clone().requires_grad_()
    posed = (xyz + torch.tensor((0.027, 0.015, 0.01))).clone()
    out = render_posed_indexed_mstar_v1(
        rest_xyz=xyz, posed_xyz=posed, faces=faces,
        scene_triplanes=state.scene_triplanes, iris=model.iris,
        graphics_head=model.graphics, role_head=model.presentation_role_head,
        cameras=cameras, height=16, width=16,
    )
    loss = (
        (out.rgb_white - 0.32).square().mean()
        + (out.alpha - 0.72).square().mean()
        + out.normal_xyz.square().mean()
        + out.depth.square().mean() * 0.01
    )
    loss.backward()
    assert xyz.grad is not None and torch.isfinite(xyz.grad).all()
    assert bool(torch.any(xyz.grad.abs() > 0))
    assert model.graphics[-1].weight.grad is not None
    assert bool(torch.any(model.graphics[-1].weight.grad.abs() > 0))


def _admitted_case(monkeypatch, *, material=False):
    model, batch, state, rest, faces, cameras = _pose_case(monkeypatch)
    if material:
        model.cfg=replace(model.cfg,surface_material_opacity_enabled=True)
        model.graphics_material_opacity=torch.nn.Linear(state.local_features.shape[-1],1)
        torch.nn.init.zeros_(model.graphics_material_opacity.weight)
        torch.nn.init.zeros_(model.graphics_material_opacity.bias)
    num_pixels = 16 * 16
    target = NativeMstarPoseRasterTargetV1(
        pose_index=0, cameras=cameras,
        height=16, width=16,
        rgb_white=torch.full((1, num_pixels, 3), .67),
        alpha=torch.full((1, num_pixels, 1), .8),
        rgb_mask=torch.ones((1, num_pixels), dtype=torch.bool),
        alpha_mask=torch.ones((1, num_pixels), dtype=torch.bool),
        source_3d_truth_binding_sha256="e"*64,
    )
    source = batch.seeded_tessa_source_teacher
    support = SimpleNamespace(receipt_sha256=lambda: "c"*64)
    native = SimpleNamespace(
        native_pose_transport=support, source_asset_sha256=source.source_asset_sha256,
        source_pose_matrices=torch.eye(4).reshape(1, 1, 1, 4, 4),
        source_pose_mask=torch.ones((1, 1, rest.shape[1]), dtype=torch.bool),
    )
    b = SimpleNamespace(
        rgba=batch.rgba, camera_features=batch.camera_features,
        product_source_binding_sha256=batch.product_source_binding_sha256,
        product_generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
        source_qualification_key=batch.source_qualification_key,
        axis_teacher_sequence=object(),
    )
    mesh = SimpleNamespace(
        rest_vertices_iris=rest.detach().clone().requires_grad_(),
        faces=faces,
        seeded_surface=object(),
    )
    pose = mesh.rest_vertices_iris[:, None].clone()
    dig = source_surface_tensor_sha256
    registry = {
        "valid-pose-raster": {
            "schema": SCHEMA,
            "admission_status": "QUALIFIED_SOURCE_NATIVE_MSTAR_POSE_RENDER",
            "dataset_manifest_sha256": "f"*64,
            "source_asset_sha256": source.source_asset_sha256,
            "source_qualification_key": b.source_qualification_key,
            "observed_rgba_sha256": dig(b.rgba),
            "original_camera_sha256": dig(b.camera_features),
            "source_binding_sha256": b.product_source_binding_sha256,
            "generation_checkpoint_sha256": b.product_generation_checkpoint_sha256,
            "candidate_mstar_topology_address_sha256": "a"*64,
            "axis_teacher_sequence_sha256": "b"*64,
            "native_pose_transport_receipt_sha256": "c"*64,
            "source_pose_matrices_sha256": dig(native.source_pose_matrices),
            "source_pose_mask_sha256": dig(native.source_pose_mask),
            "pose_index": 0,
            "render_height": 16, "render_width": 16,
            "source_camera_sha256": dig(cameras),
            "target_rgb_white_sha256": dig(target.rgb_white),
            "target_alpha_sha256": dig(target.alpha),
            "target_rgb_mask_sha256": dig(target.rgb_mask),
            "target_alpha_mask_sha256": dig(target.alpha_mask),
            "target_role_sha256": None,
            "target_role_mask_sha256": None,
            "target_normal_sha256": None,
            "target_normal_mask_sha256": None,
            "target_depth_sha256": None,
            "target_depth_mask_sha256": None,
            "source_3d_truth_binding_sha256": "e"*64,
            "source_visibility_authority": VISIBLE_POLICY,
            "source_renderer_independent_of_student": True,
            "generated_six_views_are_not_source_gt": True,
            "source_native_pose_was_verified_before_renderer": True,
            "source_material_opacity_policy": "OPAQUE_SURFACE_ONLY",
            "source_truth_is_loss_only": True,
        }
    }
    def run(*, t=target, reg=registry, p=pose, n=native,
            weights=NativeMstarPoseRasterWeightsV1(),keys="valid-pose-raster"):
        return qualified_product_mstar_pose_loss_v1(
            model=model, state=state, mesh=mesh,
            predicted_posed_xyz=p, batch=b, seeded_teacher=n,
            target=t, admission_key=keys,
            trusted_registry=reg, dataset_manifest_sha256="f"*64,
            loss_weights=weights,
            tensor_digest=dig,
            axis_sequence_digest=lambda seq:"b"*64,
            seeded_mstar_address_digest=lambda seed:"a"*64,
        )
    return run, target, registry, native, mesh


def test_independently_admitted_pose_raster_loss_is_differentiable(monkeypatch):
    run, target, registry, native, mesh = _admitted_case(monkeypatch)
    loss, parts, pixels = run()
    assert set(parts) == {"rgb", "alpha"}
    assert pixels == 256 and loss.requires_grad and torch.isfinite(loss)
    loss.backward()
    assert mesh.rest_vertices_iris.grad is not None
    assert bool(torch.any(mesh.rest_vertices_iris.grad.abs() > 0))


def test_pose_teacher_tampering_or_invented_motion_is_rejected(monkeypatch):
    run, target, registry, native, mesh = _admitted_case(monkeypatch)
    with pytest.raises(ValueError, match="SOURCE_RECEIPT_DRIFT"):
        run(t=replace(target, rgb_white=target.rgb_white*.5))
    forged = {"valid-pose-raster":dict(registry["valid-pose-raster"])}
    forged["valid-pose-raster"]["source_renderer_independent_of_student"] = False
    with pytest.raises(ValueError, match="SOURCE_RECEIPT_DRIFT"):
        run(reg=forged)
    with pytest.raises(ValueError, match="NATIVE_POSE_REQUIRED"):
        run(n=SimpleNamespace(
            native_pose_transport=None,
            source_pose_matrices=native.source_pose_matrices,
            source_pose_mask=native.source_pose_mask,
        ))
    with pytest.raises(ValueError, match="POSE_ADDRESS_INVALID"):
        run(n=SimpleNamespace(
            native_pose_transport=native.native_pose_transport,
            source_asset_sha256=native.source_asset_sha256,
            source_pose_matrices=native.source_pose_matrices,
            source_pose_mask=torch.zeros_like(native.source_pose_mask),
        ))
    with pytest.raises(ValueError, match="OPTIONAL_PAIR"):
        run(t=replace(target, normal_xyz=torch.zeros(1,256,3)))


def test_2d_mstar_color_and_role_interpolation_matches_compiler_vertex_logit_abi(
    monkeypatch,
):
    """Compiler UV: barycentric average of vertex LOGITS, then sigmoid.

    Semantic role sublayer: mean vertex softmax per face, NOT softmax of
    interpolated logits. These two ABI invariants are independently checked
    against the native first-hit raster, preventing trainer-vs-Compiler drift.
    """
    from models.rss_vnext.busted_raster_backend_v1 import BustedTorchRasterV1

    model, _, state, rest, faces, cameras = _pose_case(monkeypatch)
    posed = rest + torch.tensor([0.025, -0.01, 0.04])
    renderer = render_posed_indexed_mstar_v1(
        rest_xyz=rest, posed_xyz=posed, faces=faces,
        scene_triplanes=state.scene_triplanes, iris=model.iris,
        graphics_head=model.graphics, role_head=model.presentation_role_head,
        cameras=cameras, height=16, width=16,
    )
    # Compiler consumes the exact same final M* vertex graphics logits.
    with torch.no_grad():
        h = model.iris.query(state.scene_triplanes, rest)["H"]
        logits = model.graphics(h)[0].float()
        role_logits = model.presentation_role_head(h)[0].float()
        vertex_role_probs = torch.softmax(role_logits, dim=-1)
    camera = cameras[0, 0].float()
    xyz = posed[0].float()
    delta = xyz - camera[None, :3]
    right = (delta @ camera[3:6]) / camera[12]
    up = (delta @ camera[6:9]) / camera[12]
    forward = delta @ camera[9:12]
    low = forward.min() - .05
    high = forward.max() + .05
    clip = torch.stack((
        right, up, (forward-low)*2/(high-low)-1,
        torch.ones_like(right),
    ), dim=-1)[None]
    raster, _ = BustedTorchRasterV1.rasterize(
        BustedTorchRasterV1.RasterizeCudaContext(),
        clip, faces.to(torch.int32), (16, 16),
    )
    ids = raster[0, ..., 3].long() - 1
    coverage = ids >= 0
    # The Blender / UV compiler operates in per-face barycentric texel
    # coordinates, which the first-hit raster reports as w0,w1,w2.
    face_logit = logits[faces[ids.clamp_min(0)]]
    w0, w1 = raster[0, ..., 0:1], raster[0, ..., 1:2]
    mixed_logits = (
        face_logit[..., 0, :]*w0
        + face_logit[..., 1, :]*w1
        + face_logit[..., 2, :]*(1.-w0-w1)
    )
    face_mean_role = vertex_role_probs[faces].mean(dim=1)
    role_expect = (
        face_mean_role[ids.clamp_min(0)]*coverage[...,None]
    ).flip(dims=(0,)).reshape(1, 256, -1)
    # Native raster AA multiplies predicted RGB once by edge coverage.
    base_color = torch.sigmoid(mixed_logits[..., :3])*coverage[...,None]
    alpha = raster[0, ..., 2:3] * coverage[...,None]
    rgb_expect = (base_color*alpha + 1. - alpha).flip(dims=(0,)).reshape(1,256,3)
    torch.testing.assert_close(
        renderer.rgb_white, rgb_expect, rtol=1e-5, atol=1e-6,
    )
    torch.testing.assert_close(
        renderer.roles, role_expect, rtol=1e-5, atol=1e-6,
    )


def test_masked_edge_loss_is_camera_local_and_does_not_supervise_unknown():
    # Two 2x2 cameras: a white/black inter-view boundary is NOT an edge.
    pred = torch.zeros(1,8,1,requires_grad=True)
    ref = torch.tensor([[[0.],[0.],[0.],[0.],[1.],[1.],[1.],[1.]]])
    mask = torch.ones(1,8,dtype=torch.bool)
    assert masked_presentation_edge_loss_v1(pred,ref,mask,height=2,width=2).item()==0.
    ref = ref.clone()
    ref[0,1,0]=1.
    loss=masked_presentation_edge_loss_v1(pred,ref,mask,height=2,width=2)
    assert loss.item()>0.
    loss.backward()
    assert pred.grad[0,1].abs().item()>0.
    mask[0,1]=False
    assert masked_presentation_edge_loss_v1(pred,ref,mask,height=2,width=2).item()==0.
    with pytest.raises(ValueError,match="NO_QUALIFIED_PAIR"):
        masked_presentation_edge_loss_v1(
            pred,ref,torch.zeros_like(mask),height=2,width=2)


def test_admitted_pose_raster_edge_terms_participate_in_existing_objective(monkeypatch):
    run, _, _, _, mesh = _admitted_case(monkeypatch)
    weights=NativeMstarPoseRasterWeightsV1(rgb_edge=.25,alpha_edge=.5)
    loss,parts,pixels=run(weights=weights)
    assert set(parts)=={"rgb","alpha","rgb_edge","alpha_edge"}
    assert pixels==256
    torch.testing.assert_close(loss,parts["rgb"]+parts["alpha"]+
                               .25*parts["rgb_edge"]+.5*parts["alpha_edge"])
    loss.backward()
    assert mesh.rest_vertices_iris.grad is not None
    assert torch.isfinite(mesh.rest_vertices_iris.grad).all()


def test_surface_appearance_interior_query_and_compiler_bake_weights_agree():
    import numpy as np
    from models.rss_vnext.surface_appearance_lattice_v1 import (
        query_surface_appearance_lattice_v1, interpolate_surface_appearance_lattice_v1,
        lattice_subdivision_v1, MAX_QUERIES, CHUNK)
    from compiler.rss_vnext.workers.rss_vnext_uv_texture_atlas_v1 import _lattice_texel_weights_v1
    class Iris:
        def query(self,scene,xyz):
            assert xyz.shape[1]<=CHUNK
            return {"H":xyz}
    class Graphics(torch.nn.Module):
        def forward(self,h):
            # A face interior has distinct color not recoverable from vertices.
            red=12*h[...,0]*h[...,1]
            return torch.stack((red,red*0,red*0,red*0,red*0),dim=-1)
    xyz=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]],requires_grad=True)
    faces=torch.tensor([[0,1,2]],dtype=torch.long)
    n,lattice=query_surface_appearance_lattice_v1(
        rest_xyz=xyz,faces=faces,scene_triplanes=torch.zeros(1,3,1,1,1),
        iris=Iris(),graphics_head=Graphics())
    bary=torch.tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[.5,.25,.25],
                       [.21,.36,.43],[0.,.13,.87]],requires_grad=True)
    sample=interpolate_surface_appearance_lattice_v1(
        lattice,n,torch.zeros(len(bary),dtype=torch.long),bary)
    assert torch.equal(sample[:3],torch.zeros_like(sample[:3]))
    assert sample[3,0].item()==.75
    idx,weights=_lattice_texel_weights_v1(n,bary.detach().numpy())
    expected=np.einsum("...k,...kc->...c",weights,lattice.detach().numpy()[0,idx])
    np.testing.assert_allclose(sample.detach().numpy(),expected,atol=2.e-6)
    sample[3:,0].sum().backward()
    assert xyz.grad.abs().sum()>0 and bary.grad.abs().sum()>0
    for count in (1,4096,32768):
        k=lattice_subdivision_v1(count)
        assert count*(k+1)*(k+2)//2<=MAX_QUERIES


def test_qualified_pose_objective_can_train_continuous_surface_appearance(monkeypatch):
    run,_,_,_,mesh=_admitted_case(monkeypatch)
    loss,parts,pixels=run(weights=NativeMstarPoseRasterWeightsV1(
        use_surface_appearance_lattice=True,rgb_edge=.1,alpha_edge=.1))
    assert pixels==256 and torch.isfinite(loss)
    loss.backward()
    assert mesh.rest_vertices_iris.grad is not None
    assert torch.isfinite(mesh.rest_vertices_iris.grad).all()


def test_admitted_multi_pose_group_reuses_canonical_field_and_keeps_each_pose_bound(monkeypatch):
    import models.rss_vnext.surface_appearance_lattice_v1 as appearance
    run,target,registry,native,mesh=_admitted_case(monkeypatch)
    n=SimpleNamespace(**vars(native))
    n.source_pose_matrices=native.source_pose_matrices.repeat(1,2,1,1,1)
    n.source_pose_mask=native.source_pose_mask.repeat(1,2,1)
    other=replace(target,pose_index=1,rgb_white=target.rgb_white*.8)
    dig=source_surface_tensor_sha256
    first=dict(registry["valid-pose-raster"],
               source_pose_matrices_sha256=dig(n.source_pose_matrices),
               source_pose_mask_sha256=dig(n.source_pose_mask))
    second=dict(first,pose_index=1,target_rgb_white_sha256=dig(other.rgb_white))
    reg={"valid-pose-raster":first,"second":second}
    p=torch.stack((mesh.rest_vertices_iris,
                   mesh.rest_vertices_iris+torch.tensor([.02,0.,.01])),dim=1)
    weights=NativeMstarPoseRasterWeightsV1(use_surface_appearance_lattice=True)
    one,parts1,_=run(t=target,reg=reg,p=p,n=n,weights=weights)
    two,parts2,_=run(t=other,keys="second",reg=reg,p=p,n=n,weights=weights)
    actual=appearance.query_surface_appearance_lattice_v1
    calls=[]
    def counted(**kwargs):
        calls.append(1)
        return actual(**kwargs)
    monkeypatch.setattr(appearance,"query_surface_appearance_lattice_v1",counted)
    group,parts,pixels=run(t=(target,other),keys=("valid-pose-raster","second"),
                           reg=reg,p=p,n=n,weights=weights)
    assert len(calls)==1 and pixels==512
    torch.testing.assert_close(group,(one+two)/2)
    for key in parts:
        torch.testing.assert_close(parts[key],(parts1[key]+parts2[key])/2)
    group.backward()
    assert mesh.rest_vertices_iris.grad is not None
    assert torch.isfinite(mesh.rest_vertices_iris.grad).all()
    with pytest.raises(ValueError,match="POSE_GROUP_DOMAIN"):
        run(t=(target,target),keys=("valid-pose-raster","second"),reg=reg,p=p,n=n)
    with pytest.raises(ValueError,match="SOURCE_RECEIPT_DRIFT"):
        run(t=(target,replace(other,rgb_white=other.rgb_white*.5)),
            keys=("valid-pose-raster","second"),reg=reg,p=p,n=n)


def test_qualified_material_hits_have_separate_opacity_and_composite_gradients(monkeypatch):
    from models.rss_vnext.surface_material_opacity_v1 import (
        SourceMaterialHitTeacherV1,composite_material_hits_v1)
    rgb=torch.tensor([[[[1.,0.,0.],[0.,0.,1.]]]])
    alpha=torch.tensor([[[.5,1.]]],requires_grad=True)
    valid=torch.ones(1,1,2,dtype=torch.bool)
    white,coverage=composite_material_hits_v1(rgb,alpha,valid)
    torch.testing.assert_close(white,torch.tensor([[[.5,0.,.5]]]))
    torch.testing.assert_close(coverage,torch.ones(1,1,1))
    white[...,0].sum().backward()
    assert alpha.grad[0,0,0].item()>0
    # Explicit independently admitted source material sample data is loss-only.
    run,target,registry,native,mesh=_admitted_case(monkeypatch,material=True)
    teacher=SourceMaterialHitTeacherV1(
        rest_xyz=mesh.rest_vertices_iris.detach()[:,:2].reshape(1,1,2,3),
        depth=torch.tensor([[[1.,2.]]]),rgb=rgb,opacity=alpha.detach(),
        valid=valid,qualified=torch.ones(1,1,dtype=torch.bool),
        rgb_white=white.detach(),alpha=coverage.detach(),
        source_material_binding_sha256="a"*64)
    t=replace(target,material_hit_teacher=teacher)
    reg={"valid-pose-raster":{**registry["valid-pose-raster"],
                             **teacher.receipt_fields(source_surface_tensor_sha256)}}
    w=NativeMstarPoseRasterWeightsV1(material_hits=.5)
    loss,parts,pixels=run(t=t,reg=reg,weights=w)
    assert pixels==256 and parts["material_hits"].item()>0
    torch.testing.assert_close(loss,parts["rgb"]+parts["alpha"]+.5*parts["material_hits"])
    loss.backward()
    assert mesh.rest_vertices_iris.grad is not None
    with pytest.raises(ValueError,match="MATERIAL_HIT_RECEIPT_DRIFT"):
        run(t=t,weights=w)
    with pytest.raises(ValueError,match="EXPLICIT_POLICY_REQUIRED"):
        run(t=t,reg=reg)
    with pytest.raises(ValueError,match="SOURCE_COMPOSITE_DRIFT"):
        run(t=replace(t,material_hit_teacher=replace(teacher,rgb_white=white.detach()*0)),
            reg=reg,weights=w)
    with pytest.raises(ValueError,match="DEPTH_ORDER"):
        run(t=replace(t,material_hit_teacher=replace(teacher,depth=torch.tensor([[[2.,1.]]]))),
            reg=reg,weights=w)


def test_student_layered_raster_uses_student_depth_and_both_material_gradients():
    from models.rss_vnext.student_layered_raster_v1 import layered_student_rgba_v1
    clip=torch.tensor([[[-.8,-.8,-.3,1.],[.8,-.8,-.3,1.],[-.8,.8,-.3,1.],
                        [-.8,-.8,.3,1.],[.8,-.8,.3,1.],[-.8,.8,.3,1.]]],
                      requires_grad=True)
    faces=torch.tensor([[0,1,2],[3,4,5]])
    field=torch.tensor([[[12.,-12.,-12.,0.,0.]]*6,
                        [[-12.,-12.,12.,0.,0.]]*6],requires_grad=True)
    opacity=torch.zeros(2,6,requires_grad=True)
    def render(p,**kw):
        return layered_student_rgba_v1(clip=p,faces=faces,lattice=field,
            opacity=opacity,subdivision=2,height=16,width=16,**kw)
    white,alpha=render(clip)
    torch.testing.assert_close(white[4,4],torch.tensor([.75,.25,.5]),atol=1e-5,rtol=0)
    torch.testing.assert_close(alpha[4,4],torch.tensor([.75]))
    swapped=clip.detach().clone();swapped[...,2]*=-1
    other,_=render(swapped)
    torch.testing.assert_close(other[4,4],torch.tensor([.5,.25,.75]),atol=1e-5,rtol=0)
    (white[4,4].sum()+alpha[4,4].sum()).backward()
    assert (field.grad.abs().sum((1,2))>0).all()
    assert (opacity.grad.abs().sum(1)>0).all()
    with pytest.raises(RuntimeError,match="HIT_OVERFLOW"):
        render(clip,max_layers=1)


def test_student_layered_shared_triangle_edge_is_not_double_coverage():
    from models.rss_vnext.student_layered_raster_v1 import layered_student_rgba_v1
    clip=torch.tensor([[[-1.,-1.,0.,1.],[1.,-1.,0.,1.],[1.,1.,0.,1.],[-1.,1.,0.,1.]]])
    faces=torch.tensor([[0,1,2],[0,2,3]])
    rgb,alpha=layered_student_rgba_v1(clip=clip,faces=faces,
        lattice=torch.zeros(2,6,5),opacity=torch.zeros(2,6),subdivision=2,
        height=8,width=8,samples=2,max_layers=1)
    torch.testing.assert_close(alpha,torch.full_like(alpha,.5))
    torch.testing.assert_close(rgb,torch.full_like(rgb,.75))


def test_admitted_layered_student_objective_is_distinct_from_opaque_truth(monkeypatch):
    from models.rss_vnext.product_mstar_pose_graphics_v1 import LAYERED_VISIBLE_POLICY
    run,target,registry,native,mesh=_admitted_case(monkeypatch,material=True)
    t=replace(target,visibility_policy=LAYERED_VISIBLE_POLICY)
    weights=NativeMstarPoseRasterWeightsV1(use_surface_appearance_lattice=True,
                                         use_student_layered_raster=True)
    reg={"valid-pose-raster":{**registry["valid-pose-raster"],
        "source_visibility_authority":LAYERED_VISIBLE_POLICY,
        "source_material_opacity_policy":"INDEPENDENT_MATERIAL_ALPHA_NOT_COVERAGE",
        "source_layered_composite_complete_on_qualified_masks":True,
        "source_layered_color_space":"STRAIGHT_RGB_WHITE_MATTE_V1",
        "source_layered_depth_order":"PHYSICAL_DEPTH_ONLY",
        "source_layered_no_truncated_or_unknown_hits":True}}
    loss,parts,pixels=run(t=t,reg=reg,weights=weights)
    assert pixels==256 and set(parts)=={"rgb","alpha"} and torch.isfinite(loss)
    loss.backward()
    assert mesh.rest_vertices_iris.grad is not None
    assert torch.isfinite(mesh.rest_vertices_iris.grad).all()
    with pytest.raises(ValueError,match="TARGET_POLICY_MISMATCH"):
        run(weights=weights)
    with pytest.raises(ValueError,match="SOURCE_RECEIPT_DRIFT"):
        run(t=t,weights=weights)
    with pytest.raises(ValueError,match="AMBIGUOUS_FIRST_HIT_TARGET"):
        run(t=replace(t,depth=torch.ones_like(t.alpha),depth_mask=t.alpha_mask),
            reg=reg,weights=weights)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires real CUDA device")
def test_student_layered_compiled_cuda_matches_cpu_reference_interior_and_gradients():
    pytest.importorskip("pytorch3d")
    from models.rss_vnext.student_layered_raster_v1 import layered_student_rgba_v1
    clip=torch.tensor([[[-.81,-.77,-.3,1.],[.79,-.73,-.3,1.],[-.76,.83,-.3,1.],
                        [-.81,-.77,.3,1.],[.79,-.73,.3,1.],[-.76,.83,.3,1.]]])
    faces=torch.tensor([[0,1,2],[3,4,5]])
    field=torch.tensor([[[3.,-3.,-3.,0.,0.]]*6,[[-3.,-3.,3.,0.,0.]]*6])
    field[0,1,0]=1.
    opacity=torch.zeros(2,6)
    def run(device):
        p=clip.to(device).requires_grad_()
        l=field.to(device).requires_grad_()
        a=opacity.to(device).requires_grad_()
        rgb,alpha=layered_student_rgba_v1(clip=p,faces=faces.to(device),lattice=l,
                    opacity=a,subdivision=2,height=16,width=24,samples=2,max_layers=2)
        (rgb[4,4].sum()+alpha[4,4].sum()).backward()
        assert p.grad is not None and p.grad.abs().sum()>0
        assert (a.grad.abs().sum(1)>0).all()
        assert (l.grad.abs().sum((1,2))>0).all()
        return rgb.detach().cpu(),alpha.detach().cpu()
    cpu=run("cpu");gpu=run("cuda")
    for a,b in zip(cpu,gpu):
        torch.testing.assert_close(a[3:6,3:6],b[3:6,3:6],atol=1e-5,rtol=1e-5)
