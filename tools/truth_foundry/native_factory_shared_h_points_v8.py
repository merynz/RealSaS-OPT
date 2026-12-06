"""F05/F07 -> H loss-side point target, no corpus production or admission."""
import numpy as np
import torch
from models.rss_vnext.native_render_membership_v8 import MembershipPointTargetsV8
from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1
from models.rss_vnext.native_canonical_record_geometry_v1 import NativeCanonicalRecordGeometryV1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from .native_reference_render_plan_v1 import verify_reference_render_plan_v1


def build_shared_h_membership_points_v8(*,geometry,witness,skin,adapter,
        render_plan,render_arrays,manifest,source_key,registry):
    # Existing independently admitted native same-index reference and exact
    # F05 interval plan. Grid adapter must be independently matched to H
    # conditioning/raster calibration, never inferred from hidden extent.
    if type(geometry) is not NativeCanonicalRecordGeometryV1 or type(adapter) is not CanonicalGridAdapterV1:
        raise ValueError("FACTORY_H_POINT_FRAME_DOMAIN")
    y,_,_=geometry.admit(witness,skin,manifest=manifest,source_key=source_key,registry=registry)
    plan=verify_reference_render_plan_v1(render_plan,render_arrays);base=plan["base"]
    if ("membership_bounds" not in base or base["source_asset_sha256"]!=witness.source_asset_sha256
        or base["reference_program_sha256"]!=geometry.reference_program_sha256
        or not np.array_equal(render_arrays["faces"],witness.faces.detach().cpu().numpy())
        or not np.array_equal(render_arrays["reference_vertices_source_world"],
                              geometry.observed_reference_xyz.detach().cpu().numpy())):
        raise ValueError("FACTORY_H_POINT_RENDER_ADDRESS_DRIFT")
    pin=digest_json(plan)
    expected=dict(schema="BUSTED.SharedHNativeMembershipFrameReview.v8.1",
        dataset_manifest_sha256=manifest,source_qualification_key=source_key,
        source_asset_sha256=witness.source_asset_sha256,
        source_witness_sha256=witness.receipt_sha256(),render_plan_sha256=pin,
        reference_program_sha256=geometry.reference_program_sha256,
        grid_adapter_sha256=adapter.sha256(),native_membership_bounds_independently_reviewed=True,
        same_h_grid_and_reference_camera_independently_verified=True)
    if registry.get(source_key+":shared_h_membership_frame")!=expected:
        raise ValueError("FACTORY_H_POINT_FRAME_REVIEW_HOLD")
    with torch.no_grad():
        # One interior centroid per face, area quadrature in reference
        # anatomy. Approximate integral, not exact arbitrary neural field.
        tri=y.double()[witness.faces]
        area=.5*torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)
        positive=area>0
        if not bool(positive.any()):raise ValueError("FACTORY_H_POINT_AREA_HOLD")
        xyz=adapter.require_support(tri[positive].mean(dim=1)).float()
        b=torch.tensor(base["membership_bounds"],dtype=torch.long,device=y.device)
        ids=torch.arange(len(tri),device=y.device,dtype=torch.long)[positive]
        target=MembershipPointTargetsV8(xyz,b[positive],area[positive],ids,pin,
            geometry.reference_program_sha256,adapter.sha256(),witness.receipt_sha256())
    target.validate()
    return target
