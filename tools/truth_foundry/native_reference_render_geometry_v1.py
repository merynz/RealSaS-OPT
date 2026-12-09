"""Bind F05 candidate job geometry to the existing F07 model-side candidate."""
from __future__ import annotations
import numpy as np
from .native_reference_render_plan_v1 import build_reference_render_plan_v1
from models.rss_vnext.reference_framing_policy_v8 import LEGACY_INPUT_POLICY


def build_reference_render_geometry_candidate_v1(*, geometry,witness,skin,
        source_arrays,max_level=None,membership_bounds=None,membership_only=False,level_reviewed,cameras,resolution,
        appearance_policy_sha256,renderer_sha256,native_reference_selection=None,
        membership_review_candidate=None,observation_identity=None,framing_policy=LEGACY_INPUT_POLICY):
    # The F07 evaluator checks same-address independent posed vertex replay.
    geometry.evaluate(witness,skin)
    if geometry.reference_program_sha256 is None:
        raise ValueError("FACTORY_REFERENCE_RENDER_PROGRAM_REQUIRED")
    if not np.array_equal(source_arrays["faces"],witness.faces.detach().cpu().numpy()):
        raise ValueError("FACTORY_REFERENCE_RENDER_FACE_ADDRESS_DRIFT")
    arrays=dict(source_arrays,reference_vertices_source_world=
                geometry.observed_reference_xyz.detach().cpu().numpy().copy())
    plan=build_reference_render_plan_v1(arrays=arrays,max_level=max_level,
        membership_bounds=membership_bounds,membership_only=membership_only,
        level_reviewed=level_reviewed,cameras=cameras,resolution=resolution,
        source_asset_sha256=witness.source_asset_sha256,
        reference_program_sha256=geometry.reference_program_sha256,
        appearance_policy_sha256=appearance_policy_sha256,renderer_sha256=renderer_sha256,
        native_reference_selection=native_reference_selection,
        membership_review_candidate=membership_review_candidate,observation_identity=observation_identity,
        framing_policy=framing_policy)
    return plan,arrays
