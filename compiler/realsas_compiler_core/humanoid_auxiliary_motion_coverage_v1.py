from __future__ import annotations

"""TailorRig++ auxiliary PART -> full canonical FK motion coverage gate.

TailorRig-like category-conditioned joint generation alone is insufficient:
a rigged wing may exist geometrically while missing animator FK controls for
every required wing joint, making source-clip retarget impossible. This
explicit opt-in gate joins the same canonical AXIS J/CHAIN/PART ownership with
exact existing ROOT/FK controls and independently identified source joints.

NO category, source correspondence, grip/host attachment, physics or missing
control is inferred by this gate. The part classifier remains an UNQUALIFIED
neural structural candidate; passing the gate means 'controllable/retargetable
by a caller-selected source clip', NOT anatomically correct or ProductProof.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from .canonical_rig_ir_v2 import CanonicalRigIRV2
from .types import QualificationError

SCHEMA = "BUSTED.HumanoidAuxiliaryRetargetCoverage.v1"
PART_SCHEMA = "BUSTED.HumanoidAuxiliaryCausalPartBinding.v1"
EXPECTED_PART_AUTHORITY = "PREDICTED_CATEGORY_ON_CAUSAL_PART_NOT_SOURCE_OR_PHYSICS"


def _reject(reason: str):
    raise QualificationError("BUSTED_AUX_MOTION_COVERAGE_" + reason)


def qualify_humanoid_auxiliary_retarget_coverage_v1(
    *, rig: CanonicalRigIRV2,
    source_payload: Mapping[str, Any],
    target_joint_to_source: Mapping[str, str],
    target_joint_to_control: Mapping[str, str],
    part_bindings: Mapping[str, Any],
    required_categories: Sequence[str],
) -> dict[str, Any]:
    if (
        not isinstance(rig, CanonicalRigIRV2)
        or not isinstance(source_payload, Mapping)
        or not isinstance(part_bindings, Mapping)
        or part_bindings.get("schema") != PART_SCHEMA
        or part_bindings.get("authority") != EXPECTED_PART_AUTHORITY
        or part_bindings.get("attachment_qualified") is not False
        or part_bindings.get("source_semantic_authority") is not False
        or part_bindings.get("physics_qualified") is not False
        or not isinstance(target_joint_to_source, Mapping)
        or not isinstance(target_joint_to_control, Mapping)
        or not isinstance(required_categories, (list, tuple))
        or not required_categories
        or any(type(c) is not str or not c.strip() for c in required_categories)
        or len(set(required_categories)) != len(required_categories)
        or set(target_joint_to_source) != set(target_joint_to_control)
    ):
        _reject("INPUT_CONTRACT")
    ordered = tuple(rig.joints)
    ids = tuple(j.canonical_joint_id for j in ordered)
    if len(set(ids)) != len(ids):
        _reject("DUPLICATE_CANONICAL_JOINT")
    index = {jid: i for i, jid in enumerate(ids)}
    body_count = part_bindings.get("body_joint_count")
    if type(body_count) is not int or not 1 <= body_count < len(ids):
        _reject("BODY_AUX_JOINT_PARTITION")
    # New binding receipts preserve actual V2 body addresses. A legacy
    # V1 locked-prefix receipt may omit the field; never collapse an
    # explicitly addressed V2 rig to its body count.
    raw_body = part_bindings.get("body_joint_indices")
    if "body_joint_indices" not in part_bindings:
        body_indices = set(range(body_count))
    else:
        if (
            not isinstance(raw_body,(list,tuple))
            or len(raw_body)!=body_count
            or any(type(i) is not int or not 0<=i<len(ids) for i in raw_body)
            or len(set(raw_body))!=body_count
        ):
            _reject("BODY_JOINT_ADDRESS_INVALID")
        body_indices=set(raw_body)
        # A body role path includes its ancestor helpers; an AUX cannot
        # masquerade as a missing body ancestor in an explicit receipt.
        if any(
            ordered[i].parent_canonical_joint_id is not None
            and index.get(ordered[i].parent_canonical_joint_id) not in body_indices
            for i in body_indices
        ):
            _reject("BODY_JOINT_ANCESTRY_INVALID")
    parts = part_bindings.get("part_proposals")
    if not isinstance(parts, (list, tuple)) or not parts:
        _reject("NO_AUXILIARY_PARTS")
    categories = set(required_categories)
    candidate_members: set[int] = set()
    accepted_parts = []
    for part in parts:
        if not isinstance(part, Mapping):
            _reject("PART_ENTRY_INVALID")
        label = part.get("predicted_category")
        if label not in categories:
            continue
        if part.get("state") != "LEARNED_TYPED_AUXILIARY_PART_PROPOSAL":
            _reject("PART_CATEGORY_UNCERTAIN")
        indices = part.get("auxiliary_joint_indices")
        if (
            not isinstance(indices, (list, tuple))
            or not indices
            or any(type(i) is not int or not 0 <= i < len(ids)
                   or i in body_indices for i in indices)
            or len(set(indices)) != len(indices)
            or candidate_members.intersection(indices)
        ):
            _reject("PART_JOINT_OWNER_COLLISION")
        candidate_members.update(indices)
        accepted_parts.append({
            "part_id": part.get("part_id"),
            "category": label,
            "joint_indices": tuple(indices),
        })
    if set(p["category"] for p in accepted_parts) != categories:
        _reject("REQUESTED_PART_MISSING")
    source_rows = source_payload.get("source_skeleton")
    source_tracks = source_payload.get("tracks")
    if not isinstance(source_rows, (list, tuple)) or not isinstance(
        source_tracks, (list, tuple)
    ):
        _reject("SOURCE_CLIP_MISSING")
    source_ids = [r.get("source_joint_id") for r in source_rows
                  if isinstance(r, Mapping)]
    track_ids = [r.get("source_joint_id") for r in source_tracks
                 if isinstance(r, Mapping)]
    if (
        len(source_ids) != len(source_rows)
        or len(set(source_ids)) != len(source_ids)
        or set(source_ids) != set(track_ids)
        or len(track_ids) != len(set(track_ids))
    ):
        _reject("SOURCE_CLIP_JOINT_COVERAGE")
    controls = {c.canonical_control_id: c for c in rig.controls}
    if len(controls) != len(rig.controls):
        _reject("DUPLICATE_CONTROLS")
    source_map = dict(target_joint_to_source)
    control_map = dict(target_joint_to_control)
    if len(set(source_map.values())) != len(source_map):
        _reject("SOURCE_JOINT_REUSED")
    if len(set(control_map.values())) != len(control_map):
        _reject("CANONICAL_CONTROL_REUSED")
    for jid, sid in source_map.items():
        if jid not in index or sid not in source_ids:
            _reject("SOURCE_TO_TARGET_JOINT_INVALID")
        ctl = controls.get(control_map.get(jid))
        if ctl is None or ctl.control_kind not in ("ROOT", "FK") or (
            ctl.target_canonical_joint_ids != (jid,)
        ):
            _reject("TARGET_CONTROL_NOT_EXACT_ROOT_OR_FK")
    mapped_body = {jid for jid in source_map if index[jid] in body_indices}
    if not mapped_body:
        _reject("NO_MAPPED_BODY_ROOT_OR_PARENT")
    if not candidate_members.issubset(
        index[jid] for jid in source_map
    ):
        _reject("AUX_JOINTS_WITHOUT_RETARGET_CONTROLS")

    owners = []
    for part in accepted_parts:
        for joint_idx in part["joint_indices"]:
            jid = ids[joint_idx]
            cur = ordered[joint_idx].parent_canonical_joint_id
            visited = {jid}
            attached_to_mapped_body = False
            while cur is not None:
                if cur not in index or cur in visited:
                    _reject("AUX_PARENT_TREE_INVALID")
                visited.add(cur)
                if cur in mapped_body:
                    attached_to_mapped_body = True
                    break
                cur = ordered[index[cur]].parent_canonical_joint_id
            if not attached_to_mapped_body:
                _reject("AUX_JOINT_HAS_NO_MAPPED_BODY_ANCESTOR")
            owners.append({
                "category": part["category"],
                "canonical_joint_id": jid,
                "canonical_control_id": control_map[jid],
                "explicit_source_joint_id": source_map[jid],
            })
    return {
        "schema": SCHEMA,
        "status": "PASS_EXPLICIT_AUXILIARY_MOTION_CONTROL_COVERAGE_NOT_SOURCE_PROOF",
        "rig_lineage_hash": rig.rig_lineage_hash,
        "control_program_hash": rig.control_program_hash,
        "required_categories": sorted(categories),
        "mapped_auxiliary_joint_count": len(owners),
        "retarget_controls": owners,
        "source_clip_is_kinematic_candidate_only": True,
        "automatic_semantic_or_joint_correspondence_performed": False,
        "source_attachment_host_verified": False,
        "source_animation_rights_qualified": False,
        "product_revision_minted": False,
    }


__all__ = [
    "SCHEMA", "qualify_humanoid_auxiliary_retarget_coverage_v1",
]
