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

def semantic_policy_digest(policy):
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
    return digest_json({"schema": SCHEMA, **{k: row[k] for k in ACTOR_FIELDS}})

def verify_factory_layer_row_v1(row):
    if (not isinstance(row, Mapping) or row.get("factory_render_contract_schema") != SCHEMA
        or row.get("factory_actor_truth_sha256") != actor_truth_digest(row)
        or row.get("semantic_policy_sha256") != semantic_policy_digest(row.get("factory_semantic_policy"))
        or any(row.get(k) is not True for k in (
            "source_geometry_inventory_independently_reviewed",
            "source_face_role_assignment_independently_reviewed",
            "source_layer_selection_independently_audited",
            "source_appearance_independently_reviewed"))
        or row.get("source_missing_geometry_synthesized_as_truth") is not False
        or row.get("generated_model_prediction_as_teacher") is not False
        or not _sha(row.get("source_selected_faces_sha256"))):
        raise ValueError("FACTORY_LAYER_SOURCE_AUTHORITY")
    policy, level = row["factory_semantic_policy"], row.get("semantic_level")
    if type(level) is not int or not 0 <= level < 3:
        raise ValueError("FACTORY_LAYER_INDEX")
    expected = tuple(policy["keep_roles"][level])
    if type(row.get("factory_keep_roles")) not in (list, tuple) or tuple(row["factory_keep_roles"]) != expected:
        raise ValueError("FACTORY_LAYER_ROLE_SELECTION")
    presence = row.get("factory_role_presence")
    if (not isinstance(presence, Mapping) or set(presence) != set(policy["roles"])
        or any(v not in ("PRESENT_IN_SOURCE", "ABSENT_IN_COMPLETE_SOURCE", "UNKNOWN") for v in presence.values())):
        raise ValueError("FACTORY_LAYER_ROLE_PRESENCE")
    return expected

def bank_digest(rows):
    return digest_json({"schema": SCHEMA, "stage": "B_PAIRED_RGB_NORMAL_MVADAPTER",
        "members": [{k: v for k, v in row.items() if k != "factory_layer_bank_sha256"} for row in rows]})

def qualify_stage_b_factory_bank_v1(*, key, registry):
    row = registry.get(key)
    if not isinstance(row, Mapping):
        raise ValueError("FACTORY_LAYER_BANK_MISSING")
    keys = row.get("factory_layer_bank_member_keys")
    if (type(keys) not in (list, tuple) or len(keys) != 3
        or any(type(k) is not str or not k for k in keys)
        or len(set(keys)) != 3 or key not in keys):
        raise ValueError("FACTORY_LAYER_BANK_MEMBERS")
    members = [registry.get(k) for k in keys]
    for i, (member_key, m) in enumerate(zip(keys, members)):
        if not isinstance(m, Mapping):
            raise ValueError("FACTORY_LAYER_BANK_INCOMPLETE")
        verify_factory_layer_row_v1(m)
        if (m.get("stage") != "B_PAIRED_RGB_NORMAL_MVADAPTER"
            or m.get("schema") != "RealSaS.RSSvNext.SourceQualifiedSDXLMVAdapterStageAB.v2"
            or m.get("admission_status") != "QUALIFIED_INDEPENDENT_NATIVE_3D_RENDER_NOT_GENERATED"
            or m.get("source_render_qualification_key") != member_key
            or m.get("semantic_level") != i or m.get("canonical_reference_count") != 1
            or any(m.get(k) is not True for k in (
                "canonical_reference_is_full_front", "source_3d_renders_independently_audited",
                "factory_source_face_roles_complete", "factory_full_valid_rgb_normal_alpha"))
            or any(v == "UNKNOWN" for v in m["factory_role_presence"].values())
            or type(m.get("factory_layer_bank_member_keys")) not in (list, tuple)
            or tuple(m["factory_layer_bank_member_keys"]) != tuple(keys)
            or any(not _sha(m.get(k)) for k in SHARED_FIELDS + LEVEL_FIELDS)
            or any(m.get(k) != row.get(k) for k in SHARED_FIELDS)
            or m["factory_role_presence"] != row["factory_role_presence"]):
            raise ValueError("FACTORY_LAYER_BANK_STATE_OR_AUTHORITY_DRIFT")
    expected = bank_digest(members)
    if any(m.get("factory_layer_bank_sha256") != expected for m in members):
        raise ValueError("FACTORY_LAYER_BANK_DIGEST_DRIFT")
    return expected
