from __future__ import annotations

"""Clip-FIRST library preflight for one humanoid+auxiliary target rig.

Evaluate every caller-provided source clip + explicit mapping with the ACTUAL
product.motion retargeter and optional auxiliary PART/FK coverage gate.
Never synthesize FK controls, source joint correspondences, wing semantics,
license grants or replacement animation. A missing/unsupported clip is reported
as NOT_READY, not treated as a successful rest-hold fallback.

The result is a deterministic candidate selection REPORT ONLY. A selected
clip must still enter the active product.motion CAS/Compiler and independent
source/rights/pose/Graphics/ProductProof courts.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from hashlib import sha256
import json
from typing import Any

from .canonical_mechanics_ir_v1 import CanonicalMechanicsIRV1
from .canonical_rig_ir_v2 import CanonicalRigIRV2
from .control_motion_ir_v1 import qualify_control_motion_v1, seal_control_motion_proposal_v1
from .humanoid_auxiliary_motion_coverage_v1 import (
    qualify_humanoid_auxiliary_retarget_coverage_v1,
)
from .source_motion_clip_v2_bridge_v1 import (
    bridge_motion_source_clip_v2_to_source_rig_motion_v1,
)
from .source_motion_to_controls_v1 import (
    retarget_source_motion_to_canonical_controls_v1,
)
from .types import QualificationError

SCHEMA = "BUSTED.MotionLibraryRetargetPreflight.v1"
MAX_CLIPS = 1024


def _string(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def _digest(payload: Mapping[str, Any]) -> str:
    return sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


def preflight_motion_library_for_humanoid_v1(
    *,
    rig: CanonicalRigIRV2,
    mechanics: CanonicalMechanicsIRV1,
    entries: Sequence[Mapping[str, Any]],
    required_categories: Sequence[str] = (),
    part_bindings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate real library clips; do not choose animation by a filename.

    Each entry is {clip_id, source_payload, binding}. The binding is an
    explicit ControlMotionRetargetBinding.v1 from a separately admitted
    source-to-target correspondence producer or artist; it is not inferred
    here. Optional wing/cape category coverage requires a separately
    qualified AXIS causal PART candidate (NOT a semantic name guess).
    """
    if (
        not isinstance(rig, CanonicalRigIRV2)
        or not isinstance(mechanics, CanonicalMechanicsIRV1)
        or mechanics.rig_lineage_hash != rig.rig_lineage_hash
        or mechanics.control_program_hash != rig.control_program_hash
        or not isinstance(entries, (list, tuple))
        or not 1 <= len(entries) <= MAX_CLIPS
        or not isinstance(required_categories, (list, tuple))
        or any(not _string(v) for v in required_categories)
        or len(set(required_categories)) != len(required_categories)
        or bool(required_categories) != (part_bindings is not None)
    ):
        raise QualificationError("MOTION_LIBRARY_PREFLIGHT_INPUT_OR_PARENT_INVALID")

    results = []
    seen = set()
    for i, entry in enumerate(entries):
        if not isinstance(entry, Mapping) or not _string(entry.get("clip_id")):
            raise QualificationError("MOTION_LIBRARY_PREFLIGHT_CLIP_ID_INVALID")
        clip_id = entry["clip_id"]
        if clip_id in seen:
            raise QualificationError("MOTION_LIBRARY_PREFLIGHT_DUPLICATE_CLIP_ID")
        seen.add(clip_id)
        source = entry.get("source_payload")
        binding = entry.get("binding")
        row: dict[str, Any] = {
            "clip_id": clip_id,
            "library_index": i,
            "status": "NOT_READY",
            "reason": None,
            "all_requested_auxiliary_parts_controlled": False,
            "canonical_motion_proposal_hash": None,
            "source_rights_independently_verified": False,
            "motion_fidelity_independently_verified": False,
        }
        if not isinstance(source, Mapping):
            row["reason"] = "SOURCE_CLIP_NOT_MATERIALIZED"
        elif not isinstance(binding, Mapping):
            row["reason"] = "EXPLICIT_JOINT_CONTROL_CORRESPONDENCE_MISSING"
        elif binding.get("schema_version") != "RealSaS.ControlMotionRetargetBinding.v1":
            row["reason"] = "RETARGET_BINDING_SCHEMA_INVALID"
        else:
            try:
                candidate = (
                    bridge_motion_source_clip_v2_to_source_rig_motion_v1(source)
                    if source.get("schema") == "RealSaS.MotionSourceClip.v2"
                    else source
                )
                if candidate.get("schema_version") != "RealSaS.SourceRigMotion.v1":
                    raise QualificationError("MOTION_LIBRARY_SOURCE_SCHEMA_INVALID")
                semantic_report=None
                if "semantic_correspondence" in binding:
                    if "target_joint_to_source" in binding or "target_joint_to_control" in binding:
                        raise QualificationError("PRODUCT_MOTION_RETARGET_BINDING_AMBIGUOUS")
                    from .motion_semantic_retarget_binding_v1 import resolve_semantic_retarget_binding_v1
                    semantic_report=resolve_semantic_retarget_binding_v1(
                        rig=rig,source_payload=candidate,request=binding["semantic_correspondence"])
                    joint_to_source=semantic_report["target_joint_to_source"]
                    joint_to_control=semantic_report["target_joint_to_control"]
                else:
                    joint_to_source = binding["target_joint_to_source"]
                    joint_to_control = binding["target_joint_to_control"]
                if required_categories:
                    qualify_humanoid_auxiliary_retarget_coverage_v1(
                        rig=rig, source_payload=candidate,
                        target_joint_to_source=joint_to_source,
                        target_joint_to_control=joint_to_control,
                        part_bindings=part_bindings,
                        required_categories=required_categories,
                    )
                    row["all_requested_auxiliary_parts_controlled"] = True
                proposal = retarget_source_motion_to_canonical_controls_v1(
                    candidate, rig=rig, mechanics=mechanics,
                    target_joint_to_source=joint_to_source,
                    target_joint_to_control=joint_to_control,
                    object_rotation=binding["object_rotation"],
                    target_body_scale=binding["target_body_scale"],
                    clip_id=binding["clip_id"],
                    display_name=binding["display_name"],
                    intent=binding["intent"],
                    loop=binding["loop"],
                    twist_distribution=binding.get("twist_distribution"),
                    control_frame_policy=binding.get("control_frame_policy"),
                    segment_proportion_policy=binding.get("segment_proportion_policy"),
                    contact_root_correction=binding.get("contact_root_correction"),
                    contact_fk_ik=binding.get("contact_fk_ik"),
                    source_contact_request=binding.get("source_contact_request"),
                    source_contact_binding=binding.get("source_contact_binding"),
                )
                if semantic_report is not None:
                    proposal=seal_control_motion_proposal_v1(replace(proposal,metadata={
                        **proposal.metadata,"semantic_retarget_binding_report":semantic_report}))
                qualify_control_motion_v1(
                    proposal, rig=rig, mechanics=mechanics,
                )
                row["status"] = "RETARGETABLE_CANDIDATE"
                row["canonical_motion_proposal_hash"] = proposal.proposal_lineage_hash
            except (QualificationError, KeyError, ValueError, TypeError) as exc:
                row["reason"] = (
                    str(exc) if isinstance(exc, QualificationError)
                    else "MOTION_LIBRARY_RETARGET_INPUT_INVALID"
                )
        results.append(row)

    eligible = [r["clip_id"] for r in results
                if r["status"] == "RETARGETABLE_CANDIDATE"]
    return {
        "schema": SCHEMA,
        "rig_lineage_hash": rig.rig_lineage_hash,
        "mechanics_lineage_hash": mechanics.mechanics_lineage_hash,
        "requested_auxiliary_categories": list(required_categories),
        "total_clip_count": len(entries),
        "retargetable_candidate_count": len(eligible),
        "retargetable_clip_ids": eligible,
        "entries": results,
        "automatically_selected_motion": False,
        "automatically_inferred_joint_correspondence": False,
        "source_redistribution_or_product_proof": False,
        "authority": "CLIP_LIBRARY_COVERAGE_DIAGNOSTIC_NOT_PRODUCT_RELEASE",
    }


__all__ = ["SCHEMA", "preflight_motion_library_for_humanoid_v1"]
