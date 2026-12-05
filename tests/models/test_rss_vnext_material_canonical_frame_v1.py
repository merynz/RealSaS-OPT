import pytest
import torch
from models.rss_vnext.material_canonical_frame_v1 import (
    CanonicalProfileV1, CanonicalGridAdapterV1, SCALE_EDGES,
    calibrate_anatomical_frame_v1, reference_direction_residual_v1,
)
from models.rss_vnext.material_record_pose_v1 import native_reference_replay_v1


def setup_frame():
    p = CanonicalProfileV1.provisional_a()
    mask = torch.ones(19, dtype=torch.bool)
    edges = torch.ones(len(SCALE_EDGES), dtype=torch.bool)
    return p, mask, edges


def test_proper_similarity_and_body_scale_independent_of_extent():
    p, m, e = setup_frame()
    r = torch.tensor([[0., -1, 0], [1., 0, 0], [0., 0, 1]], dtype=torch.double)
    o = torch.tensor([12., -5., 9.], dtype=torch.double)
    b = 3.7 * p.xyz @ r.T + o
    f = calibrate_anatomical_frame_v1(p, b, m, e)
    torch.testing.assert_close(f.to_anatomical(b), p.xyz)
    torch.testing.assert_close(f.to_source(p.xyz), b)
    assert f.scale == pytest.approx(3.7)
    assert torch.det(f.rotation) == pytest.approx(1.)
    near = CanonicalGridAdapterV1.from_extent(p.xyz.amin(0), p.xyz.amax(0), fill=.95)
    wing = torch.cat((p.xyz, p.xyz.new_tensor([[9., 0, 0]])))
    far = CanonicalGridAdapterV1.from_extent(wing.amin(0), wing.amax(0), fill=.95)
    assert near.factor > far.factor
    torch.testing.assert_close(far.to_anatomical(far.require_support(wing)), wing)
    with pytest.raises(ValueError, match="OUT_OF_SUPPORT"):
        near.require_support(wing)
    assert f.sha256() == calibrate_anatomical_frame_v1(p, b, m, e).sha256()


def test_camera_and_subset_share_adapter():
    p, m, e = setup_frame()
    b = p.xyz * 2 + 3
    f = calibrate_anatomical_frame_v1(p, b, m, e)
    y = f.to_anatomical(b)
    a = CanonicalGridAdapterV1.from_extent(y.amin(0), y.amax(0), fill=.9)
    r = torch.eye(3, dtype=torch.double)
    t = b.new_tensor([0., 2., 10.])
    ra, ta = f.source_camera_to_anatomical(r, t)
    rg, tg = a.anatomical_camera_to_grid(ra, ta)
    g = a.to_grid(y)
    torch.testing.assert_close(g @ rg.T + tg, (b @ r.T + t) / f.scale * a.factor)
    torch.testing.assert_close(a.to_grid(y[[2, 7]]), g[[2, 7]])


def test_mask_and_degenerate_frame_hold():
    p, m, e = setup_frame()
    m[13] = False
    with pytest.raises(ValueError, match="FRAME_SUPPORT"):
        calibrate_anatomical_frame_v1(p, p.xyz, m, e)
    m[13] = True
    with pytest.raises(ValueError, match="SCALE_SUPPORT"):
        calibrate_anatomical_frame_v1(p, p.xyz, m, torch.zeros_like(e))
    b = p.xyz.clone()
    b[16] = b[13]
    with pytest.raises(ValueError, match="DEGENERATE"):
        calibrate_anatomical_frame_v1(p, b, m, e)
    residual, support = reference_direction_residual_v1(p, p.xyz * 2, m)
    assert bool(support.all())
    torch.testing.assert_close(residual, torch.zeros_like(residual))


def test_indexed_native_forward_not_blend_of_inverses():
    p, m, e = setup_frame()
    f = calibrate_anatomical_frame_v1(p, p.xyz, m, e)
    x = p.xyz.new_tensor([[1., 0, 0], [1., 0, 0], [0., 1, 0]])
    w = x.new_tensor([[.5, .5], [1., 0.], [0., 1.]])
    inverse = torch.eye(4, dtype=x.dtype).repeat(2, 1, 1)
    posed = inverse.clone()
    posed[1, :3, :3] = x.new_tensor([[0., -1, 0], [1., 0, 0], [0., 0, 1]])
    y = native_reference_replay_v1(x, w, posed, inverse, f)
    torch.testing.assert_close(y, x.new_tensor([[.5, .5, 0], [1., 0, 0], [-1., 0, 0]]))
    # Same XYZ, distinct material addresses and different skin.
    assert not torch.equal(y[0], y[1])
    wrong = native_reference_replay_v1(y, w, torch.linalg.inv(posed), inverse, f)
    torch.testing.assert_close(wrong[0], x.new_tensor([.5, 0, 0]))
    assert not torch.equal(wrong[0], x[0])


def test_versioned_identity_and_numeric_input_rejection():
    from dataclasses import replace
    p, m, e = setup_frame()
    with pytest.raises(ValueError, match="PROFILE_IDENTITY"):
        replace(p, names=tuple(reversed(p.names)))
    f = calibrate_anatomical_frame_v1(p, p.xyz, m, e)
    with pytest.raises(ValueError, match="PROPER_ROTATION"):
        replace(f, rotation=-f.rotation)
    with pytest.raises(ValueError, match="POSITIVE_SCALE"):
        replace(f, scale=0.)
    with pytest.raises(ValueError, match="FRAME_IDENTITY"):
        replace(f, scale_edge_ids=(0, 0, 1))
    x = torch.ones(1, 3, dtype=torch.long)
    w = torch.ones(1, 1, dtype=torch.double)
    mat = torch.eye(4, dtype=torch.double)[None]
    with pytest.raises(ValueError, match="SOURCE_MATRIX_DOMAIN"):
        native_reference_replay_v1(x, w, mat, mat, f)


def test_coincident_native_role_keeps_position_but_can_withhold_direction():
    p, m, _ = setup_frame()
    x = p.xyz.clone()
    x[1] = x[0]
    with pytest.raises(ValueError, match="DIRECTION_DEGENERATE"):
        reference_direction_residual_v1(p, x, m)
    direction = torch.ones(18, dtype=torch.bool)
    direction[0] = False
    residual, support = reference_direction_residual_v1(p, x, m, direction_valid=direction)
    assert int(support.sum()) == 17 and residual[0] == 0
    assert bool(m.all()) and torch.equal(x[0], x[1])
    m[2] = False
    with pytest.raises(ValueError, match="DIRECTION_SUPPORT"):
        reference_direction_residual_v1(p, x, m, direction_valid=direction)


def test_anatomical_body_alignment_is_not_axis_grid():
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import (
        ROLE_NAMES_V2, ROLE_PARENTS_V2, ROLE_REST_XYZ_V2,
    )
    from models.rss_vnext.humanoid_body_template_alignment_v1 import (
        HumanoidBodyTemplateV1, HumanoidBodyTemplateAlignerV1, template_identity_v1,
    )
    t = HumanoidBodyTemplateV1(ROLE_NAMES_V2, ROLE_PARENTS_V2, ROLE_REST_XYZ_V2,
        template_identity_v1(ROLE_NAMES_V2, ROLE_PARENTS_V2, ROLE_REST_XYZ_V2))
    aligner = HumanoidBodyTemplateAlignerV1(template=t, vertex_width=8, hidden_width=8,
                                          heads=2, layers=1)
    x = torch.tensor([[[-3.101, 0., 0.], [3.101, 0., 0.], [0., 1.4, .1]]])
    h = torch.zeros(1, 3, 8)
    with torch.no_grad():
        aligner.xyz_head[-1].weight.zero_()
        aligner.xyz_head[-1].bias.zero_()
    with pytest.raises(ValueError, match="MSTAR_DOMAIN"):
        aligner(vertex_xyz=x, vertex_features=h, material_role_alignment=True)
    p = aligner(vertex_xyz=x, vertex_features=h, material_role_alignment=True,
                anatomical_reference=True)
    ref = torch.tensor(ROLE_REST_XYZ_V2)
    torch.testing.assert_close(p.aligned_joint_xyz[0], ref-ref[:1])
    with torch.no_grad():
        aligner.xyz_head[-1].bias.fill_(2.5)
    p = aligner(vertex_xyz=x, vertex_features=h, material_role_alignment=True,
                anatomical_reference=True)
    assert bool((p.aligned_joint_xyz > 1).any())
    p.aligned_joint_xyz.sum().backward()
    assert bool((aligner.xyz_head[-1].bias.grad.abs() > 0).all())
    bounded = aligner(vertex_xyz=x/4, vertex_features=h, material_role_alignment=True)
    assert bool((bounded.aligned_joint_xyz.abs() <= 1).all())


def test_anatomical_scale_diagnostics_similarity_and_pose_sensitivity():
    from models.rss_vnext.material_canonical_frame_v1 import anatomical_frame_diagnostics_v1
    p,m,e=setup_frame()
    q=anatomical_frame_diagnostics_v1(p,p.xyz,m,e)
    r=p.xyz.new_tensor([[0,-1,0],[1,0,0],[0,0,1]])
    q2=anatomical_frame_diagnostics_v1(p,8*p.xyz@r.T+2,m,e)
    torch.testing.assert_close(torch.tensor(q["edge_ratios_relative_to_median"]),
                               torch.tensor(q2["edge_ratios_relative_to_median"]))
    assert q2["scale"]==pytest.approx(q["scale"]*8)
    assert q2["lateral_up_sine"]==pytest.approx(q["lateral_up_sine"])
    assert q2["max_abs_leave_one_out_relative_delta"]==pytest.approx(0.,abs=1e-12)
    # A perturbed landmark is not silently overwritten by the template.
    b=p.xyz.clone(); b[7]=b[6]+.4*(b[7]-b[6])
    z=anatomical_frame_diagnostics_v1(p,b,m,e)
    assert min(z["edge_ratios_relative_to_median"])<.5
    assert z["pose_qualified"] is False
