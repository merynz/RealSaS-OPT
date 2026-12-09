from __future__ import annotations

"""Shared source identity for reference A/B/C render teachers, not a renderer.

Registry admission is independent of this digest/consistency court.
"""
from hashlib import sha256
import json
from typing import Mapping

SCHEMA = "BUSTED.FactoryReferenceLayerBank.v1"
ACTOR_FIELDS = (
    "source_asset_sha256", "native_source_receipt_sha256",
    "canonical_state_sha256", "source_geometry_inventory_sha256",
    "face_role_assignment_sha256", "appearance_policy_sha256",
    "semantic_policy_sha256",
)
SHARED_FIELDS = ACTOR_FIELDS + (
    "factory_actor_truth_sha256", "dataset_manifest_sha256",
    "original_front_rgba_sha256", "canonical_rgba_sha256",
    "target_cameras_sha256", "plucker_controls_sha256", "time_ids_sha256",
    "factory_base_render_recipe_sha256",
)
LEVEL_FIELDS = (
    "source_layer_render_recipe_sha256", "source_selected_faces_sha256",
    "rgb_sha256", "normal_encoded_rgb_sha256", "alpha_sha256", "valid_sha256",
    "source_layer_depth_sha256", "source_layer_semantic_sha256",
    "source_layer_pixel_owner_sha256",
)

def digest_json(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                            allow_nan=False).encode()).hexdigest()

def _sha(x):
    return type(x) is str and len(x) == 64 and all(y in "0123456789abcdef" for y in x)

NATIVE_FACE_POLICY_ID = "BUSTED.StageB.NativeFaceMembership.v1"
NATIVE_FACE_INTERVAL_SCHEMA_ID = "BUSTED.StageB.NativeFaceMembershipBounds.v2"
NATIVE_MEMBERSHIP_ONLY_POLICY_ID = "BUSTED.StageB.NativeRenderMembershipOnly.v2"
NATIVE_FACE_LEVELS = ("complete_actor", "dressed_core", "anatomical_core")
NATIVE_FACE_ROLES = ("anatomy", "garment", "equipment", "hair_fur")


def native_face_policy_v1():
    return dict(schema_id=NATIVE_FACE_POLICY_ID, roles=list(NATIVE_FACE_ROLES),
                level_names=list(NATIVE_FACE_LEVELS))


def native_membership_only_policy_v2():
    """Three render interventions, no mandatory object-class ontology."""
    return dict(schema_id=NATIVE_MEMBERSHIP_ONLY_POLICY_ID, roles=[],
                level_names=list(NATIVE_FACE_LEVELS))


def is_membership_only_policy_v2(policy):
    return isinstance(policy, Mapping) and policy.get("schema_id") == NATIVE_MEMBERSHIP_ONLY_POLICY_ID


def is_native_face_policy_v1(policy):
    return isinstance(policy, Mapping) and policy.get("schema_id") in (
        NATIVE_FACE_POLICY_ID, NATIVE_MEMBERSHIP_ONLY_POLICY_ID)


def membership_only_role_record_sha256_v2():
    # Existing ABI field pins an explicit absence-of-role-channel record.
    # It does not claim the actor lacks any physical role.
    return digest_json(dict(schema=NATIVE_MEMBERSHIP_ONLY_POLICY_ID,
                            physical_role_channel="NOT_SUPPLIED"))


def verify_membership_only_role_record_v2(row):
    if (row.get("face_role_assignment_sha256") != membership_only_role_record_sha256_v2()
        or row.get("source_face_role_assignment_independently_reviewed") is not False
        or row.get("factory_source_face_roles_complete") is not False
        or row.get("factory_role_presence") != {}
        or row.get("factory_keep_roles") is not None
        or row.get("factory_native_face_selection", {}).get("schema_id") != NATIVE_FACE_INTERVAL_SCHEMA_ID):
        raise ValueError("FACTORY_MEMBERSHIP_ONLY_ROLE_AUTHORITY")


def build_native_face_selection_v1(*, faces, max_level, level_reviewed):
    """Compute ordered source-face selections, never source admission.

    Lists of raw indexed triangles and per-face membership in full(0),
    dressed(1), core(2), or unknown(-1). The full source inventory is
    retained even for unknown membership. A false review flag withholds
    the whole slot (e.g. absent underlying anatomy). Equal adjacent
    selections are legal; no geometry is invented or welded.
    """
    if (type(faces) not in (list, tuple) or not faces
        or any(type(f) not in (list, tuple) or len(f) != 3
               or any(type(i) is not int or i < 0 for i in f) for f in faces)
        or type(max_level) not in (list, tuple) or len(max_level) != len(faces)
        or any(type(i) is not int or not -1 <= i <= 2 for i in max_level)
        or type(level_reviewed) not in (list, tuple) or len(level_reviewed) != 3
        or any(type(v) is not bool for v in level_reviewed)):
        raise ValueError("FACTORY_NATIVE_FACE_SELECTION_DOMAIN")
    face_sha = digest_json(faces)
    membership_sha = digest_json(dict(face_sha256=face_sha, max_level=max_level))
    unknown = sum(i == -1 for i in max_level)
    selected = tuple(tuple(i for i, value in enumerate(max_level)
                           if level == 0 or value >= level) for level in range(3))
    counts = [len(ids) for ids in selected]
    # A partial subset is a diagnostic candidate, never a render teacher
    # when the other faces' membership has not been decided.
    valid = [bool(level_reviewed[level] and counts[level] > 0
                  and (level == 0 or unknown == 0)) for level in range(3)]
    receipt = dict(schema_id=NATIVE_FACE_POLICY_ID, ordered_faces_sha256=face_sha,
        membership_sha256=membership_sha, face_count=len(faces), unknown_count=unknown,
        level_reviewed=list(level_reviewed), level_valid=valid, selected_counts=counts,
        selected_sha256=[digest_json(dict(ordered_faces_sha256=face_sha, indices=ids))
                         for ids in selected])
    return selected, receipt


def verify_native_face_selection_v1(receipt, *, faces, max_level, level_reviewed):
    selected, expected = build_native_face_selection_v1(
        faces=faces, max_level=max_level, level_reviewed=level_reviewed)
    if receipt != expected:
        raise ValueError("FACTORY_NATIVE_FACE_SELECTION_REPLAY_DRIFT")
    return selected



def build_native_face_selection_bounds_v2(*, faces, membership_bounds, level_reviewed):
    """Per-source-face inclusive bounds on the deepest retained render level.

    (0,0)=full only; (1,1)=dressed only beyond full; (2,2)=all.
    (1,2) proves dressed membership without claiming anatomical membership.
    (0,1) proves anatomical exclusion without deciding dressed membership.
    (0,2) is fully unresolved. Bounds are independently reviewed evidence,
    not inferred from SLR class, mesh connectivity, names or skin weights.
    The selected rows are the guaranteed-in subset. A slot with any
    unresolved row, absent geometry or withheld review is not a teacher.
    """
    if (type(faces) not in (list, tuple) or not faces
        or any(type(f) not in (list, tuple) or len(f) != 3
               or any(type(i) is not int or i < 0 for i in f) for f in faces)
        or type(membership_bounds) not in (list, tuple)
        or len(membership_bounds) != len(faces)
        or any(type(b) not in (list, tuple) or len(b) != 2
               or any(type(v) is not int for v in b)
               or not 0 <= b[0] <= b[1] <= 2 for b in membership_bounds)
        or type(level_reviewed) not in (list, tuple) or len(level_reviewed) != 3
        or any(type(v) is not bool for v in level_reviewed)):
        raise ValueError("FACTORY_NATIVE_FACE_BOUNDS_DOMAIN")
    face_sha = digest_json(faces)
    selected = tuple(tuple(i for i, (lo, hi) in enumerate(membership_bounds)
                           if lo >= level) for level in range(3))
    counts = [len(ids) for ids in selected]
    unknown = [sum(lo < level <= hi for lo, hi in membership_bounds)
               for level in range(3)]
    receipt = dict(schema_id=NATIVE_FACE_INTERVAL_SCHEMA_ID,
        ordered_faces_sha256=face_sha,
        membership_sha256=digest_json(dict(face_sha256=face_sha,
                                          membership_bounds=membership_bounds)),
        face_count=len(faces),
        unknown_count=sum(lo != hi for lo, hi in membership_bounds),
        level_unknown_counts=unknown, level_reviewed=list(level_reviewed),
        level_valid=[bool(level_reviewed[i] and counts[i] > 0 and unknown[i] == 0)
                     for i in range(3)],
        selected_counts=counts,
        selected_sha256=[digest_json(dict(ordered_faces_sha256=face_sha, indices=ids))
                         for ids in selected])
    return selected, receipt


def verify_native_face_selection_bounds_v2(receipt, *, faces, membership_bounds, level_reviewed):
    selected, expected = build_native_face_selection_bounds_v2(
        faces=faces, membership_bounds=membership_bounds, level_reviewed=level_reviewed)
    if receipt != expected:
        raise ValueError("FACTORY_NATIVE_FACE_SELECTION_REPLAY_DRIFT")
    return selected


def _native_face_bounds_digest_v2(receipt):
    # Structural validation is not an independent source review. The render
    # planner additionally replays exact bounds against the ordered faces.
    keys = {"schema_id", "ordered_faces_sha256", "membership_sha256", "face_count",
            "unknown_count", "level_unknown_counts", "level_reviewed", "level_valid",
            "selected_counts", "selected_sha256"}
    if (set(receipt) != keys or receipt["schema_id"] != NATIVE_FACE_INTERVAL_SCHEMA_ID
        or not _sha(receipt["ordered_faces_sha256"]) or not _sha(receipt["membership_sha256"])
        or type(receipt["face_count"]) is not int or receipt["face_count"] < 1
        or type(receipt["unknown_count"]) is not int):
        raise ValueError("FACTORY_NATIVE_FACE_RECEIPT_DOMAIN")
    n, total_unknown = receipt["face_count"], receipt["unknown_count"]
    counts, hashes = receipt["selected_counts"], receipt["selected_sha256"]
    reviewed, valid, unknown = (receipt["level_reviewed"], receipt["level_valid"],
                                receipt["level_unknown_counts"])
    if (any(type(v) not in (list, tuple) or len(v) != 3
            for v in (counts, hashes, reviewed, valid, unknown))
        or any(type(v) is not int or not 0 <= v <= n for v in (*counts, *unknown))
        or counts[0] != n or unknown[0] != 0
        or not counts[0] >= counts[1] >= counts[2]
        or any(c + u > n for c, u in zip(counts, unknown))
        or counts[1] + unknown[1] < counts[2] + unknown[2]
        or not max(unknown) <= total_unknown <= min(n, sum(unknown))
        or any(not _sha(v) for v in hashes)
        or any(type(v) is not bool for v in (*reviewed, *valid))
        or list(valid) != [bool(reviewed[i] and counts[i] > 0 and unknown[i] == 0)
                           for i in range(3)]
        or any((counts[i] == counts[i+1]) != (hashes[i] == hashes[i+1])
               for i in range(2))):
        raise ValueError("FACTORY_NATIVE_FACE_RECEIPT_LEVELS")
    return digest_json(receipt)


def native_face_selection_digest_v1(receipt):
    """Validate legacy or bounds receipt. Only source replay proves membership."""
    if isinstance(receipt, Mapping) and receipt.get("schema_id") == NATIVE_FACE_INTERVAL_SCHEMA_ID:
        return _native_face_bounds_digest_v2(receipt)
    keys = {"schema_id", "ordered_faces_sha256", "membership_sha256", "face_count",
            "unknown_count", "level_reviewed", "level_valid", "selected_counts",
            "selected_sha256"}
    if (not isinstance(receipt, Mapping) or set(receipt) != keys
        or receipt["schema_id"] != NATIVE_FACE_POLICY_ID
        or not _sha(receipt["ordered_faces_sha256"]) or not _sha(receipt["membership_sha256"])
        or type(receipt["face_count"]) is not int or receipt["face_count"] < 1
        or type(receipt["unknown_count"]) is not int
        or not 0 <= receipt["unknown_count"] <= receipt["face_count"]):
        raise ValueError("FACTORY_NATIVE_FACE_RECEIPT_DOMAIN")
    counts, hashes = receipt["selected_counts"], receipt["selected_sha256"]
    reviewed, valid = receipt["level_reviewed"], receipt["level_valid"]
    if (any(type(v) not in (list, tuple) or len(v) != 3
            for v in (counts, hashes, reviewed, valid))
        or any(type(v) is not int or v < 0 for v in counts)
        or counts[0] != receipt["face_count"] or not counts[0] >= counts[1] >= counts[2]
        or counts[1] > counts[0] - receipt["unknown_count"]
        or any(not _sha(v) for v in hashes)
        or any(type(v) is not bool for v in (*reviewed, *valid))
        or list(valid) != [bool(reviewed[i] and counts[i] > 0
                                and (i == 0 or receipt["unknown_count"] == 0))
                           for i in range(3)]
        or any((counts[i] == counts[i+1]) != (hashes[i] == hashes[i+1])
               for i in range(2))):
        raise ValueError("FACTORY_NATIVE_FACE_RECEIPT_LEVELS")
    return digest_json(receipt)


def semantic_policy_digest(policy):
    if is_native_face_policy_v1(policy):
        expected = native_membership_only_policy_v2() if is_membership_only_policy_v2(policy) else native_face_policy_v1()
        if policy != expected:
            raise ValueError("FACTORY_LAYER_POLICY")
        return digest_json(policy)
    if not isinstance(policy, Mapping) or set(policy) != {"schema_id", "roles", "keep_roles"}:
        raise ValueError("FACTORY_LAYER_POLICY")
    roles, keep, schema = policy["roles"], policy["keep_roles"], policy["schema_id"]
    if (type(schema) is not str or not schema or type(roles) not in (list, tuple)
        or not 3 <= len(roles) <= 16
        or any(type(r) is not str or not r or r.strip() != r for r in roles)
        or len(set(roles)) != len(roles) or type(keep) not in (list, tuple) or len(keep) != 3
        or any(type(k) not in (list, tuple) or not k or list(k) != [r for r in roles if r in k] for k in keep)
        or list(keep[0]) != list(roles) or not set(keep[2]) < set(keep[1]) < set(keep[0])):
        raise ValueError("FACTORY_LAYER_POLICY")
    return digest_json({"schema": "RSSvNext.StageBSemanticLevelPolicy.v1",
                        "schema_id": schema, "roles": roles, "keep_roles": keep})

def actor_truth_digest(row):
    if any(not _sha(row.get(k)) for k in ACTOR_FIELDS):
        raise ValueError("FACTORY_LAYER_ACTOR_IDENTITY")
    fields = {k: row[k] for k in ACTOR_FIELDS}
    if is_membership_only_policy_v2(row.get("factory_semantic_policy")):
        verify_membership_only_role_record_v2(row)
    if is_native_face_policy_v1(row.get("factory_semantic_policy")):
        fields["native_face_selection_sha256"] = native_face_selection_digest_v1(
            row.get("factory_native_face_selection"))
    return digest_json({"schema": SCHEMA, **fields})

def verify_factory_layer_row_v1(row,*,allow_image_only=False):
    # This owner also serves ray/geometry consumers. Only Stage B may opt
    # into its narrower image supervision; never treat it as H ray truth.
    if isinstance(row,Mapping) and row.get("factory_image_supervision_scope") is not None:
        from .reference_image_supervision_v8 import image_only_scope_v8
        if not image_only_scope_v8(row) or not allow_image_only:
            raise ValueError("FACTORY_LAYER_IMAGE_ONLY_NOT_RAY_AUTHORITY")
    if (not isinstance(row, Mapping) or row.get("factory_render_contract_schema") != SCHEMA
        or row.get("factory_actor_truth_sha256") != actor_truth_digest(row)
        or row.get("semantic_policy_sha256") != semantic_policy_digest(row.get("factory_semantic_policy"))
        or any(row.get(k) is not True for k in (
            "source_geometry_inventory_independently_reviewed",
            "source_layer_selection_independently_audited",
            "source_appearance_independently_reviewed"))
        or row.get("source_missing_geometry_synthesized_as_truth") is not False
        or row.get("generated_model_prediction_as_teacher") is not False
        or not _sha(row.get("source_selected_faces_sha256"))):
        raise ValueError("FACTORY_LAYER_SOURCE_AUTHORITY")
    policy, level = row["factory_semantic_policy"], row.get("semantic_level")
    if is_membership_only_policy_v2(policy):
        verify_membership_only_role_record_v2(row)
    elif row.get("source_face_role_assignment_independently_reviewed") is not True:
        raise ValueError("FACTORY_LAYER_SOURCE_AUTHORITY")
    if type(level) is not int or not 0 <= level < 3:
        raise ValueError("FACTORY_LAYER_INDEX")
    if is_native_face_policy_v1(policy):
        receipt = row["factory_native_face_selection"]
        if (row.get("source_native_face_membership_independently_reviewed") is not True
            or row.get("factory_keep_roles") is not None
            or not receipt["level_valid"][level]
            or row["source_selected_faces_sha256"] != receipt["selected_sha256"][level]):
            raise ValueError("FACTORY_NATIVE_FACE_LAYER_SELECTION_HOLD")
        expected = (NATIVE_FACE_LEVELS[level],)
    else:
        expected = tuple(policy["keep_roles"][level])
        if type(row.get("factory_keep_roles")) not in (list, tuple) or tuple(row["factory_keep_roles"]) != expected:
            raise ValueError("FACTORY_LAYER_ROLE_SELECTION")
    presence = row.get("factory_role_presence")
    if (not isinstance(presence, Mapping) or set(presence) != set(policy["roles"])
        or any(v not in ("PRESENT_IN_SOURCE", "ABSENT_IN_COMPLETE_SOURCE", "UNKNOWN") for v in presence.values())):
        raise ValueError("FACTORY_LAYER_ROLE_PRESENCE")
    return expected



def compile_native_membership_ranges_v8(*,faces,source_asset_sha256,ordered_faces_sha256,
        membership_ranges,level_review_sha256):
    """Compact F04 reviewed ranges -> existing interval membership operator.

    Each range [start,end,lo,hi,evidence_sha256] explicitly addresses native
    face rows. Omitted rows remain [0,2]. Source roles, mesh names, component
    and skin IDs never imply an interval. Level evidence is separately pinned
    from face decisions. This is a review transport candidate, not admission.
    """
    if (not _sha(source_asset_sha256) or ordered_faces_sha256!=digest_json(faces)
            or type(membership_ranges) not in (list,tuple)
            or type(level_review_sha256) not in (list,tuple) or len(level_review_sha256)!=3
            or any(x is not None and not _sha(x) for x in level_review_sha256)):
        raise ValueError("FACTORY_MEMBERSHIP_RANGE_SOURCE_DRIFT")
    n=len(faces);rows=[]
    for row in membership_ranges:
        if (type(row) not in (list,tuple) or len(row)!=5
                or any(type(x) is not int for x in row[:4])
                or not 0<=row[0]<row[1]<=n or not 0<=row[2]<=row[3]<=2
                or not _sha(row[4])):
            raise ValueError("FACTORY_MEMBERSHIP_RANGE_DOMAIN")
        rows.append(list(row))
    rows.sort(key=lambda r:r[0])
    if any(a[1]>b[0] for a,b in zip(rows,rows[1:])):
        raise ValueError("FACTORY_MEMBERSHIP_RANGE_OVERLAP")
    bounds=[[0,2] for _ in range(n)]
    for start,end,lo,hi,_ in rows:
        bounds[start:end]=[[lo,hi] for _ in range(end-start)]
    reviewed=[x is not None for x in level_review_sha256]
    _,receipt=build_native_face_selection_bounds_v2(faces=faces,
        membership_bounds=bounds,level_reviewed=reviewed)
    identity=dict(schema="BUSTED.NativeMembershipRangeReviewCandidate.v8",
        source_asset_sha256=source_asset_sha256,ordered_faces_sha256=ordered_faces_sha256,
        membership_ranges=rows,level_review_sha256=list(level_review_sha256),
        membership_sha256=receipt["membership_sha256"],selection_sha256=digest_json(receipt))
    return dict(identity=identity,candidate_sha256=digest_json(identity),
        membership_bounds=bounds,level_reviewed=reviewed,teacher_admission=False)


def replay_native_membership_ranges_v8(candidate,*,faces,source_asset_sha256):
    if not isinstance(candidate,Mapping) or not isinstance(candidate.get("identity"),Mapping):
        raise ValueError("FACTORY_MEMBERSHIP_RANGE_CANDIDATE_DRIFT")
    i=candidate["identity"]
    expected=compile_native_membership_ranges_v8(faces=faces,source_asset_sha256=source_asset_sha256,
        ordered_faces_sha256=i["ordered_faces_sha256"],membership_ranges=i["membership_ranges"],
        level_review_sha256=i["level_review_sha256"])
    if expected!=candidate:
        raise ValueError("FACTORY_MEMBERSHIP_RANGE_CANDIDATE_DRIFT")
    return expected
