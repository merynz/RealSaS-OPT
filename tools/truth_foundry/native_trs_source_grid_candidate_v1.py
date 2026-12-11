"""Renderer-defined source reference grid, not a predicted IRIS/TRELLIS teacher.

Recover the grid center and scale from the pinned physical orthographic
camera apparatus. Native mesh bounds, native hidden extent, generated
images and H never enter this calculation. Camera distance is a separate
optical-depth gauge, not image scale. No registry/admission is issued.
"""
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1
from models.rss_vnext.material_record_condition_v1 import tensor_pin_v1
from models.rss_vnext.realsas_camera_basis_policy_v1 import (
    NATIVE_CAMERA_BASIS_V1,NATIVE_VIEW_ORDER_V1,H_VIEW_ORDER_V1,
    native_reference_camera_bank_v1,require_conditioning_camera_basis_v1)


def _need(ok,why):
    if not ok:raise ValueError("NATIVE_SOURCE_REFERENCE_GRID_"+why)


def source_reference_grid_from_cameras_v1(cameras):
    _need(type(cameras) is list and len(cameras)==6
        and tuple(c["view"] for c in cameras)==NATIVE_VIEW_ORDER_V1,"ORDER")
    origin=np.asarray([c["origin"] for c in cameras],np.float64)
    axes=np.asarray([[c["right"],c["up"],c["forward"]] for c in cameras],np.float64)
    width=np.asarray([c["ortho_width"] for c in cameras],np.float64)
    height=np.asarray([c["ortho_height"] for c in cameras],np.float64)
    _need(origin.shape==(6,3) and axes.shape==(6,3,3) and width.shape==height.shape==(6,)
        and all(np.isfinite(v).all() for v in (origin,axes,width,height))
        and np.all(width>0) and np.allclose(width,height,atol=1e-9,rtol=0)
        and np.allclose(width,width[0],atol=1e-9,rtol=0),"DOMAIN")
    # The bank is a centered circular apparatus. Its front/back midpoint
    # determines the center; verify ALL other rows instead of a bbox guess.
    center=(origin[0]+origin[3])/2.
    half=float(width[0]/2.)
    adapter=CanonicalGridAdapterV1(torch.from_numpy(center.copy()),half,1.)
    normalized=adapter.to_grid(torch.from_numpy(origin)).numpy()
    rows=torch.from_numpy(np.concatenate((normalized,axes.reshape(6,9),
        (width/(2*half))[:,None]),axis=1))[None]
    require_conditioning_camera_basis_v1(rows,policy=NATIVE_CAMERA_BASIS_V1,view_order=NATIVE_VIEW_ORDER_V1)
    transverse=np.einsum("vi,vji->vj",origin-center,axes[:,:2])
    radius=-np.einsum("vi,vi->v",normalized,axes[:,2])
    _need(np.max(abs(transverse))<=1e-9*max(1.,half),"OPTICAL_CENTER")
    # The deterministic virtual trial uses identical screen geometry but
    # radius=2, not the actor-specific measured camera distance.
    virtual=native_reference_camera_bank_v1(dtype=torch.float64)
    # Prove affine projection parity over the whole chart: two linear
    # screen rows and the constant offset, in normalized screen units.
    linear=axes[:,:2]/(width[:,None,None]/2)
    virtual_linear=virtual[0,:,3:9].numpy().reshape(6,2,3)/half
    vo=virtual[0,:,:3].numpy()
    va=virtual[0,:,3:9].numpy().reshape(6,2,3)
    offset=-np.einsum("vi,vji->vj",origin,linear)
    voffset=-np.einsum("vi,vji->vj",np.broadcast_to(center,(6,3)),virtual_linear)-np.einsum("vi,vji->vj",vo,va)
    linear_error=float(np.max(abs(linear-virtual_linear)))
    offset_error=float(np.max(abs(offset-voffset)))
    _need(max(linear_error,offset_error)<=2e-9,"PROJECTION_AFFINE_DRIFT")
    order=[NATIVE_VIEW_ORDER_V1.index(v) for v in H_VIEW_ORDER_V1]
    return dict(adapter=adapter,source_cameras_native=rows,
        virtual_trial_native=virtual,virtual_trial_h=virtual[:,order].contiguous(),
        normalized_source_radius=float(radius[0]),optical_center_residual=float(np.max(abs(transverse))),
        linear_projection_max_abs=linear_error,offset_projection_max_abs=offset_error)


def prepare_native_trs_source_grid_candidate_v1(observation_identity,cameras,*,expected_observation_sha256):
    _need(type(observation_identity) is dict
        and observation_identity.get("schema")=="BUSTED.NativeTRSRetainedObservationRebindCandidate.v1"
        and digest_json(observation_identity)==expected_observation_sha256
        and observation_identity.get("transported_source_cameras_sha256")==digest_json(cameras)
        and observation_identity.get("teacher_admission") is False
        and observation_identity.get("training_admission") is False
        and observation_identity.get("iris_grid_qualified") is False
        and observation_identity.get("height")==observation_identity.get("width"),"OBSERVATION_PIN")
    v=source_reference_grid_from_cameras_v1(cameras)
    a=v["adapter"]
    identity=dict(schema="BUSTED.NativeTRSSourceReferenceGridCandidate.v1",
        observation_binding_sha256=expected_observation_sha256,
        binder_sha256=observation_identity["binder_sha256"],
        source_candidate_sha256=observation_identity["source_candidate_sha256"],
        source_camera_sha256=digest_json(cameras),camera_basis_policy=NATIVE_CAMERA_BASIS_V1,
        grid_center=a.center.tolist(),grid_radius_inf=a.radius_inf,grid_fill=a.fill,
        source_reference_adapter_sha256=a.sha256(),
        source_normalized_camera_sha256=tensor_pin_v1(v["source_cameras_native"]),
        virtual_trial_native_sha256=tensor_pin_v1(v["virtual_trial_native"]),
        virtual_trial_h_sha256=tensor_pin_v1(v["virtual_trial_h"]),
        **{k:v[k] for k in ("normalized_source_radius","optical_center_residual",
            "linear_projection_max_abs","offset_projection_max_abs")},
        grid_authority="PINNED_RENDERER_PROJECTION_ONLY",
        actor_native_extent_used=False,virtual_trial_radius_is_depth_gauge=True,
        generated_camera_review_qualified=False,iris_grid_qualified=False,
        trellis_grid_qualified=False,teacher_admission=False,training_admission=False)
    return dict(**v,identity=identity,binding_sha256=digest_json(identity))
