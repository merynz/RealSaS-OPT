"""Bind F05 candidate job geometry to the existing F07 model-side candidate."""
from __future__ import annotations
import numpy as np
from .native_reference_render_plan_v1 import build_reference_render_plan_v1
from models.rss_vnext.reference_framing_policy_v8 import LEGACY_INPUT_POLICY


def build_reference_render_geometry_candidate_v1(*, geometry,witness,skin,
        source_arrays,max_level=None,membership_bounds=None,membership_only=False,level_reviewed,cameras,resolution,
        appearance_policy_sha256,renderer_sha256,native_reference_selection=None,
        membership_review_candidate=None,observation_identity=None,framing_policy=LEGACY_INPUT_POLICY,
        camera_coordinate_space="SOURCE_WORLD"):
    """Observation orientation is explicit, not inferred from anatomical axes.

    The render plan remains source-world. An anatomical-space camera is
    transported using the exact same F07 frame, without changing the pose,
    native face addresses, or anatomical scale. Existing callers are unchanged.
    """
    # The F07 evaluator checks same-address independent posed vertex replay.
    geometry.evaluate(witness,skin)
    if geometry.reference_program_sha256 is None:
        raise ValueError("FACTORY_REFERENCE_RENDER_PROGRAM_REQUIRED")
    if not np.array_equal(source_arrays["faces"],witness.faces.detach().cpu().numpy()):
        raise ValueError("FACTORY_REFERENCE_RENDER_FACE_ADDRESS_DRIFT")
    arrays=dict(source_arrays,reference_vertices_source_world=
                geometry.observed_reference_xyz.detach().cpu().numpy().copy())
    if camera_coordinate_space=="ANATOMICAL_REFERENCE_V1":
        from .native_observation_camera_transport_v1 import transport_observation_cameras_v1
        from models.rss_vnext.material_canonical_frame_v1 import AnatomicalFrameV1
        frame=geometry.frame
        if not isinstance(frame,AnatomicalFrameV1):
            raise ValueError("FACTORY_OBSERVATION_CAMERA_FRAME_HOLD")
        o=frame.origin.detach().cpu().numpy()
        R=frame.rotation.detach().cpu().numpy()
        scale=frame.scale
        cameras=transport_observation_cameras_v1(cameras,-o@R/scale,R.T,1./scale)
    elif camera_coordinate_space!="SOURCE_WORLD":
        raise ValueError("FACTORY_OBSERVATION_CAMERA_SPACE_HOLD")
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


def build_native_trs_reference_render_geometry_candidate_v1(*,raw_candidate,record,
        binder_identity,frame_evidence,independent_reference_world,independent_reference_xyz,
        independent_evaluator_sha256,cameras,resolution,membership_review_candidate,
        renderer_sha256,framing_policy,normal_kind="ORIENTED_TRIANGLE",
        actor_scope_review=None,actor_scope_review_sha256=None,source_upright_observation=False,
        actor_scope_l2_review=None,actor_scope_l2_review_sha256=None,
        actor_scope_layer_review=None,actor_scope_layer_review_sha256=None):
    """Transport an exact selected source state into the existing F05 plan.

    No re-evaluation through the legacy rigid canonical geometry type.
    Source bytes, selected evaluator output, original face/corner addresses,
    and the existing TRS record remain separately pinned. Only geometric
    normals and the non-vertex-color source domain are supported here;
    no invented appearance, pose approval or registry entry.
    """
    from .native_trs_record_v1 import verify_native_trs_source_join_v1
    from .native_reference_render_plan_v1 import array_digest_v1
    from .native_reference_observation_v8 import (
        native_reference_observation_identity_v8,observation_policy_sha256_v8,GEOMETRIC,
        BASE_COLOR_RGB_POLICY,TYPED_RGB_POLICY)
    from .native_observation_camera_transport_v1 import transport_observation_cameras_v1
    from models.rss_vnext.factory_reference_layer_bank_v1 import (
        digest_json,replay_native_membership_ranges_v8)
    a,i,z,_=verify_native_trs_source_join_v1(raw_candidate,record)
    if (digest_json(binder_identity)!=record.candidate_sha256
            or digest_json(frame_evidence)!=binder_identity["frame_review_sha256"]
            or frame_evidence.get("teacher_admission") is not False
            or frame_evidence.get("reference_frame_qualified") is not False
            or independent_evaluator_sha256!=binder_identity["independent_evaluator_sha256"]
            or normal_kind!=GEOMETRIC):
        raise ValueError("FACTORY_TRS_REFERENCE_RENDER_IDENTITY_HOLD")
    state=frame_evidence["source_state"]
    if (state.get("source_candidate_sha256")!=record.source_candidate_sha256
            or state.get("independent_evaluator_sha256")!=independent_evaluator_sha256):
        raise ValueError("FACTORY_TRS_REFERENCE_RENDER_STATE_HOLD")
    W=np.asarray(independent_reference_world);y=np.asarray(independent_reference_xyz)
    if record.reference_state_index==0:
        wp=state["default_world_sha256"];yp=state["default_xyz_sha256"]
        kind="SOURCE_DECLARED_DEFAULT"
        if frame_evidence.get("schema")!="BUSTED.NativeTRSDefaultFrameCandidate.v1":
            raise ValueError("FACTORY_TRS_REFERENCE_RENDER_STATE_HOLD")
    else:
        wp=state["selected_world_sha256"];yp=state["selected_xyz_sha256"]
        kind="SOURCE_DERIVED_REVIEWED_REFERENCE"
        if (frame_evidence.get("schema")!="BUSTED.NativeTRSAuthoredFrameCandidateDiagnostic.v1"
                or state.get("selected_source_state_id")!=record.reference_state_id
                or state.get("selected_source_state_index")!=record.reference_state_index
                or digest_json(state)!=binder_identity["reference_state_evidence_sha256"]
                or wp!=binder_identity["selected_source_world_sha256"]
                or yp!=binder_identity["selected_independent_xyz_sha256"]):
            raise ValueError("FACTORY_TRS_REFERENCE_RENDER_STATE_HOLD")
    if (W.dtype!=np.float64 or W.shape!=a["default_world_raw"].shape
            or y.dtype!=np.float64 or y.shape!=z["reference_xyz"].shape
            or not np.isfinite(W).all() or not np.isfinite(y).all()
            or array_digest_v1(W)!=wp or array_digest_v1(y)!=yp):
        raise ValueError("FACTORY_TRS_REFERENCE_RENDER_EXACT_SOURCE_STATE_HOLD")
    o=np.asarray(binder_identity["frame_origin"]);R=np.asarray(binder_identity["frame_rotation"])
    s=binder_identity["frame_scale"]
    err=float(np.linalg.norm((y-o)@R/s-z["reference_xyz"],axis=1).max())
    if not np.isfinite(err) or err>2e-5:
        raise ValueError("FACTORY_TRS_REFERENCE_RENDER_CHART_HOLD")
    if any("COLOR_0" in p["attributes"] for p in i["primitive_records"]):
        raise ValueError("FACTORY_TRS_REFERENCE_RENDER_VERTEX_COLOR_HOLD")
    arrays=dict(reference_vertices_source_world=y.copy(),faces=a["faces"].copy(),
        face_owner_privileged=a["primitive_owner"].copy(),
        face_material_privileged=a["material_ids"].copy(),
        triangle_uv=a["triangle_uv_gltf"].copy(),triangle_uv_valid=a["triangle_uv_valid"].copy())
    # The caller supplies reviewed candidate membership; this bridge cannot
    # mark a withheld level valid. Full actor may be reviewed separately.
    m=replay_native_membership_ranges_v8(membership_review_candidate,
        faces=arrays["faces"].tolist(),source_asset_sha256=record.source_asset_sha256)
    evidence=dict(schema="BUSTED.NativeTRSReferenceRenderJoinCandidate.v1",
        binder_sha256=record.candidate_sha256,frame_evidence_sha256=digest_json(frame_evidence),
        reference_state_id=record.reference_state_id,reference_state_index=record.reference_state_index,
        independent_world_sha256=wp,independent_xyz_sha256=yp,
        independent_evaluator_sha256=independent_evaluator_sha256,chart_max_l2=err,
        membership_candidate_sha256=m["candidate_sha256"],teacher_admission=False)
    workflow=i.get("material_workflow_candidate")
    rgb_policy=BASE_COLOR_RGB_POLICY;workflow_pin=None
    if workflow is not None:
        if (workflow.get("policy")!="MATERIAL_ONLY_REQUIRED_SPEC_GLOSS_RAW_CANDIDATE_V1"
                or workflow.get("full_shader_qualified") is not False
                or workflow.get("teacher_admission") is not False):
            raise ValueError("FACTORY_TRS_REFERENCE_RENDER_MATERIAL_WORKFLOW_HOLD")
        rgb_policy=TYPED_RGB_POLICY;workflow_pin=digest_json(workflow)
        evidence.update(rgb_policy=rgb_policy,material_workflow_sha256=workflow_pin)
    scope=None
    if actor_scope_review is not None or actor_scope_review_sha256 is not None:
        from .native_actor_scope_candidate_v1 import compile_native_actor_scope_candidate_v1
        scope=compile_native_actor_scope_candidate_v1(raw_candidate,review=actor_scope_review,
            expected_review_sha256=actor_scope_review_sha256)
        if not scope["complete_candidate"]:
            raise ValueError("FACTORY_TRS_REFERENCE_RENDER_ACTOR_SCOPE_HOLD")
        evidence.update(actor_scope_candidate_sha256=scope["candidate_sha256"],
            actor_scope_review_sha256=actor_scope_review_sha256)
    if type(source_upright_observation) is not bool:
        raise ValueError("FACTORY_TRS_OBSERVATION_FRAME_POLICY_HOLD")
    if source_upright_observation:
        from models.rss_vnext.reference_framing_policy_v8 import SQUARE_INPUT_POLICY
        from .native_upright_observation_camera_v1 import build_source_upright_camera_bank_candidate_v1
        if cameras is not None or framing_policy!=SQUARE_INPUT_POLICY:
            raise ValueError("FACTORY_TRS_OBSERVATION_FRAME_POLICY_HOLD")
        points=y[np.unique(arrays["faces"]) if scope is None else scope["actor_vertex_ids"]]
        upright=build_source_upright_camera_bank_candidate_v1(points,R,source_axes=i.get("source_axes"))
        cams=upright["cameras"]
        evidence.update(observation_frame_policy=upright["policy"],
            observation_basis=upright["observation_basis"],source_axes=upright["source_axes"],
            observation_points_sha256=array_digest_v1(points),
            observation_camera_sha256=digest_json(cams),ground_contact_qualified=False)
    else:
        # Legacy explicitly anatomical-space camera transport.
        cams=transport_observation_cameras_v1(cameras,-o@R/s,R.T,1./s)
    program=digest_json(evidence)
    selection=dict(schema="BUSTED.NativeReferenceSelection.v8",
        source_asset_sha256=record.source_asset_sha256,reference_program_sha256=program,
        reference_state_sha256=yp,anatomical_frame_sha256=frame_evidence["frame_sha256"],
        selection=dict(policy="SOURCE_NATIVE_REFERENCE_V1",state_kind=kind,
                       source_state_evidence_sha256=digest_json(state)))
    color=np.ones((len(y),4),dtype=np.float32)
    obs=native_reference_observation_identity_v8(arrays=arrays,
        source_asset_sha256=record.source_asset_sha256,dependencies=i["dependencies"],
        vertex_color=color,normal_kind=normal_kind,source_address_evidence_sha256=program,
        rgb_policy=rgb_policy,material_workflow_sha256=workflow_pin)
    # Both routes preserve source-world XYZ and the selected mechanical record.
    plan=build_reference_render_plan_v1(arrays=arrays,membership_bounds=m["membership_bounds"],
        membership_only=True,level_reviewed=m["level_reviewed"],cameras=cams,resolution=resolution,
        source_asset_sha256=record.source_asset_sha256,reference_program_sha256=program,
        appearance_policy_sha256=observation_policy_sha256_v8(obs),renderer_sha256=renderer_sha256,
        native_reference_selection=selection,membership_review_candidate=m,
        observation_identity=obs,framing_policy=framing_policy,
        actor_scope_review=actor_scope_review,actor_scope_review_sha256=actor_scope_review_sha256,
        actor_scope_l2_review=actor_scope_l2_review,actor_scope_l2_review_sha256=actor_scope_l2_review_sha256,
        actor_scope_layer_review=actor_scope_layer_review,actor_scope_layer_review_sha256=actor_scope_layer_review_sha256)
    return dict(plan=plan,arrays=arrays,vertex_color=color,evidence=evidence,
        reference_vertex_normals=None,teacher_admission=False)
