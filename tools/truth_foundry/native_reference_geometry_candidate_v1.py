"""Factory bridge into the existing native canonical geometry owner.

The external reference evaluator must supply its own world and posed vertex
bytes. This producer never writes registry admission or qualifies source DOF.
"""
from __future__ import annotations
import numpy as np
import torch
from .native_reference_pose_program_v1 import evaluate_native_reference_pose_v1, _affine
from models.rss_vnext.native_canonical_record_geometry_v1 import NativeCanonicalRecordGeometryV1


def build_native_reference_geometry_candidate_v1(*, scene_program_inputs, frame,
        witness, native_skin, inverse_bind, native_skin_node_ids,
        native_joint_order_sha256, independent_reference_world,
        independent_reference_xyz,independent_reference_full_world=None,
        independent_reference_evaluator_sha256=None):
    if (scene_program_inputs.get("source_asset_sha256") != witness.source_asset_sha256
        or scene_program_inputs.get("frame_sha256") != frame.sha256()
        or scene_program_inputs.get("profile_sha256") != frame.profile_sha256):
        raise ValueError("FACTORY_REFERENCE_SOURCE_FRAME_IDENTITY")
    replay = evaluate_native_reference_pose_v1(**scene_program_inputs)
    palette = tuple(replay["program"]["palette_node_ids"])
    derived="reference_world_sha256" in replay["program"]
    full_evidence=None
    if derived:
        from .native_reference_pose_program_v1 import _pin
        from .native_reference_render_plan_v1 import array_digest_v1
        if not _pin(independent_reference_evaluator_sha256) or independent_reference_full_world is None:
            raise ValueError("FACTORY_REFERENCE_DERIVED_INDEPENDENT_EVALUATOR_REQUIRED")
        full=_affine(independent_reference_full_world,len(replay["program"]["node_ids"]))
        if np.max(abs(full-replay["world"]))>scene_program_inputs.get("tolerance",1e-8):
            raise ValueError("FACTORY_REFERENCE_DERIVED_FULL_WORLD_HOLD")
        full_evidence=dict(evaluator_sha256=independent_reference_evaluator_sha256,
            full_world_sha256=array_digest_v1(full))
    elif independent_reference_full_world is not None or independent_reference_evaluator_sha256 is not None:
        raise ValueError("FACTORY_REFERENCE_FOREIGN_DERIVED_EVIDENCE")
    if tuple(native_skin_node_ids) != palette:
        raise ValueError("FACTORY_REFERENCE_PALETTE_ORDER_HOLD")
    if (not isinstance(independent_reference_world, torch.Tensor)
        or independent_reference_world.shape != (len(palette),4,4)
        or independent_reference_world.device != witness.vertices.device
        or not independent_reference_world.is_floating_point()):
        raise ValueError("FACTORY_REFERENCE_INDEPENDENT_WORLD_DOMAIN")
    source = _affine(independent_reference_world.detach().cpu().numpy(),len(palette))
    error = float(np.max(np.abs(source-replay["palette_global"])))
    if error > scene_program_inputs.get("tolerance",1e-8):
        raise ValueError("FACTORY_REFERENCE_INDEPENDENT_WORLD_HOLD")
    if derived:
        rows={n:i for i,n in enumerate(replay["program"]["node_ids"])}
        if not np.array_equal(source,full[[rows[n] for n in palette]]):
            raise ValueError("FACTORY_REFERENCE_DERIVED_PALETTE_JOIN_HOLD")
    candidate = NativeCanonicalRecordGeometryV1(
        frame, independent_reference_world, inverse_bind, independent_reference_xyz,
        native_joint_order_sha256, replay["program_sha256"])
    candidate.evaluate(witness,native_skin)
    from .native_reference_surface_distortion_v1 import measure_reference_surface_distortion_v1
    distortion=measure_reference_surface_distortion_v1(witness,independent_reference_xyz,
        reference_program_sha256=replay["program_sha256"])
    report=dict(program_sha256=replay["program_sha256"],surface_distortion=distortion,
        independent_world_max_abs=error, teacher_admission=False,authority="CANDIDATE_REPLAY_ONLY")
    if derived:report["independent_derived_reference"]=full_evidence
    return candidate,report
