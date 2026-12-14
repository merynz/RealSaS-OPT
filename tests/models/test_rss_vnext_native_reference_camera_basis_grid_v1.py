import numpy as np
import pytest
import torch
from dataclasses import replace
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.realsas_camera_basis_policy_v1 import (
    LEGACY_CAMERA_BASIS_V1,NATIVE_CAMERA_BASIS_V1,
    NATIVE_VIEW_ORDER_V1,H_VIEW_ORDER_V1,native_reference_camera_bank_v1,
    require_conditioning_camera_basis_v1,camera_basis_for_reference_pose_v1)
from tools.truth_foundry.native_trs_source_grid_candidate_v1 import (
    source_reference_grid_from_cameras_v1,prepare_native_trs_source_grid_candidate_v1)


def _cameras():
    # Synthetic known renderer apparatus: translated centre, non-unit scale,
    # camera distance distinct from the trial virtual radius.
    center=np.array([.3,-.2,.7]);half=1.7
    rows=native_reference_camera_bank_v1(radius=2.91,dtype=torch.float64)[0].numpy()
    return [dict(view=name,origin=(center+half*r[:3]).tolist(),right=r[3:6].tolist(),
        up=r[6:9].tolist(),forward=r[9:12].tolist(),ortho_width=2*half,
        ortho_height=2*half,clip_start=.1,clip_end=15.)
        for name,r in zip(NATIVE_VIEW_ORDER_V1,rows)]


def test_camera_policy_is_not_an_automatic_parity_guess():
    from models.rss_vnext.realsas_virtual_camera_policy_v1 import target_canonical_and_six_cameras_v1
    from models.rss_vnext.reference_pose_policy_v8 import NATIVE_REFERENCE_POLICY,LEGACY_REFERENCE_POLICY
    native=native_reference_camera_bank_v1(view_order=H_VIEW_ORDER_V1)
    _,legacy=target_canonical_and_six_cameras_v1(1)
    assert camera_basis_for_reference_pose_v1(NATIVE_REFERENCE_POLICY)==NATIVE_CAMERA_BASIS_V1
    assert camera_basis_for_reference_pose_v1(LEGACY_REFERENCE_POLICY)==LEGACY_CAMERA_BASIS_V1
    require_conditioning_camera_basis_v1(native,policy=NATIVE_CAMERA_BASIS_V1)
    require_conditioning_camera_basis_v1(legacy,policy=LEGACY_CAMERA_BASIS_V1)
    for x,p in ((native,LEGACY_CAMERA_BASIS_V1),(legacy,NATIVE_CAMERA_BASIS_V1)):
        with pytest.raises(ValueError,match="CANONICAL_CAMERA_BASIS_INVALID"):
            require_conditioning_camera_basis_v1(x,policy=p)
    with pytest.raises(ValueError,match="VIEW_BASIS_DRIFT"):
        require_conditioning_camera_basis_v1(native[:,[0,2,1,3,4,5]],policy=NATIVE_CAMERA_BASIS_V1)


def test_source_grid_is_camera_apparatus_not_hidden_extent():
    c=_cameras()
    v=source_reference_grid_from_cameras_v1(c)
    a=v["adapter"]
    torch.testing.assert_close(a.center,torch.tensor([.3,-.2,.7],dtype=torch.float64))
    assert a.radius_inf==pytest.approx(1.7)
    assert v["normalized_source_radius"]==pytest.approx(2.91)
    assert v["linear_projection_max_abs"]<1e-12
    assert v["offset_projection_max_abs"]<1e-12
    xyz=torch.tensor([[.1,.4,.5],[-1.,-.3,.9],[1.1,.7,-.4]],dtype=torch.float64)
    g=a.to_grid(xyz)
    torch.testing.assert_close(a.to_anatomical(g),xyz,atol=1e-12,rtol=0)
    vcam=v["virtual_trial_native"][0]
    for j,row in enumerate(c):
        o=torch.tensor(row["origin"],dtype=torch.float64)
        axes=torch.tensor([row["right"],row["up"]],dtype=torch.float64)
        src=(xyz-o)@axes.T/(row["ortho_width"]/2.)
        tgt=(g-vcam[j,:3])@vcam[j,3:9].reshape(2,3).T
        torch.testing.assert_close(src,tgt,atol=1e-12,rtol=0)
    identity=dict(schema="BUSTED.NativeTRSRetainedObservationRebindCandidate.v1",
        binder_sha256="a"*64,source_candidate_sha256="b"*64,
        transported_source_cameras_sha256=digest_json(c),height=512,width=512,
        teacher_admission=False,training_admission=False,iris_grid_qualified=False)
    p=prepare_native_trs_source_grid_candidate_v1(identity,c,expected_observation_sha256=digest_json(identity))
    assert not p["identity"]["iris_grid_qualified"]
    assert not p["identity"]["trellis_grid_qualified"]
    assert not p["identity"]["actor_native_extent_used"]
    c[1]["origin"][1]+=.1
    with pytest.raises(ValueError,match="OBSERVATION_PIN"):
        prepare_native_trs_source_grid_candidate_v1(identity,c,expected_observation_sha256=digest_json(identity))
    with pytest.raises(ValueError,match="GRID_CENTER_DRIFT|OPTICAL_CENTER"):
        source_reference_grid_from_cameras_v1(c)


def test_actual_shared_H_native_camera_forward_backward():
    from tests.models.test_rss_vnext_realsas_scene_conditioning_v1 import model
    from models.rss_vnext.realsas_scene_conditioning_v1 import (
        NativeStageBConditioningBankV1,transport_native_stage_b_levels_v1,
        native_stage_b_level_receipts_v1)
    net=model()
    rgb=torch.rand(1,6,3,16,16)
    n=torch.rand_like(rgb)
    cam=native_reference_camera_bank_v1()
    banks=tuple(NativeStageBConditioningBankV1(rgb,n,cam,"a"*64,level=i,
        camera_basis_policy=NATIVE_CAMERA_BASIS_V1) for i in range(3))
    levels=transport_native_stage_b_levels_v1(banks)
    rgba,cameras,normals=levels[0].tensors()
    order=[NATIVE_VIEW_ORDER_V1.index(v) for v in H_VIEW_ORDER_V1]
    assert torch.equal(rgba[:,:,:3],rgb[:,order])
    assert torch.equal(cameras,cam[:,order])
    assert torch.equal(normals,2*n[:,order]-1)
    assert all(v["camera_basis_policy"]==NATIVE_CAMERA_BASIS_V1
        for v in native_stage_b_level_receipts_v1(levels))
    with pytest.raises(ValueError,match="LEVEL_CAMERA_DRIFT"):
        transport_native_stage_b_levels_v1((banks[0],replace(banks[1],
            camera_basis_policy=LEGACY_CAMERA_BASIS_V1),banks[2]))
    x=torch.rand(1,1,4,16,16)
    kw=dict(generated_rgba=rgba,generated_cameras=cameras,generated_normals=normals,
        generation_checkpoint_sha256="b"*64,source_binding_sha256="c"*64)
    with pytest.raises(ValueError,match="CANONICAL_CAMERA_BASIS_INVALID"):
        net.encode_generated_multiview(x,None,**kw)
    state=net.encode_generated_multiview(x,None,**kw,conditioning_camera_policy=NATIVE_CAMERA_BASIS_V1)
    assert state.camera_features is None and state.generated_view_count==6
    assert torch.equal(state.observed_rgba,x)
    assert torch.isfinite(state.scene_triplanes).all()
    state.scene_triplanes.square().mean().backward()
    for p in (net.iris.view_bank.camera_projection[0].weight,net.normal_condition_proj.weight):
        assert p.grad is not None and bool(torch.isfinite(p.grad).all()) and p.grad.abs().sum()>0
