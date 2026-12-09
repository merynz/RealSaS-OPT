"""Reference pose authority, shared by A/B sources and task checkpoints.

Legacy A-pose remains readable for regression, never as native-reference
authority. The source selection is actor-stable; render eligibility is a
separate independent review, not something a render producer may mint.
"""
from collections.abc import Mapping
from hashlib import sha256
import json

LEGACY_REFERENCE_POLICY = "SOURCE_ARBITRARY_POSE_TO_CANONICAL_A_POSE_V1"
NATIVE_REFERENCE_POLICY = "SOURCE_NATIVE_REFERENCE_V1"
DERIVED_REFERENCE_KIND = "SOURCE_DERIVED_REVIEWED_REFERENCE"
NATIVE_REFERENCE_KINDS = ("SOURCE_BIND_REST", "SOURCE_DECLARED_DEFAULT", DERIVED_REFERENCE_KIND)


def _pin(x):
    return type(x) is str and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def _digest(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def require_reference_policy_v8(policy):
    if policy not in (LEGACY_REFERENCE_POLICY, NATIVE_REFERENCE_POLICY):
        raise ValueError("REFERENCE_POSE_POLICY_DOMAIN")
    return policy


def require_manifest_reference_policy_v8(registry, manifest, *, expected=None):
    """One independently reviewed pose policy across all actor shards/stages.

    Absent manifest authority preserves the historical legacy ABI only.
    Native policy cannot be enabled by changing a source-row label.
    """
    if not isinstance(registry, Mapping) or not _pin(manifest):
        raise ValueError("REFERENCE_POSE_MANIFEST_DOMAIN")
    row = registry.get("factory_reference_pose_policy:" + manifest)
    if row is None:
        policy = LEGACY_REFERENCE_POLICY
    else:
        if (not isinstance(row, Mapping)
                or set(row) != {"schema", "dataset_manifest_sha256",
                               "reference_pose_policy", "neutral_eligibility_policy_sha256",
                               "independent_manifest_reference_policy_review"}
                or row.get("schema") != "BUSTED.ManifestReferencePosePolicy.v8"
                or row.get("dataset_manifest_sha256") != manifest
                or row.get("independent_manifest_reference_policy_review") is not True
                or not _pin(row.get("neutral_eligibility_policy_sha256"))):
            raise ValueError("REFERENCE_POSE_MANIFEST_REVIEW_HOLD")
        policy = require_reference_policy_v8(row.get("reference_pose_policy"))
    if expected is not None and policy != require_reference_policy_v8(expected):
        raise ValueError("REFERENCE_POSE_MANIFEST_POLICY_DRIFT")
    return policy


def reference_row_policy_v8(row, registry):
    """Verify native reference identity and image eligibility against registry."""
    if not isinstance(row, Mapping):
        raise ValueError("REFERENCE_POSE_ROW_DOMAIN")
    policy = require_reference_policy_v8(row.get("pose_policy", LEGACY_REFERENCE_POLICY))
    if policy == LEGACY_REFERENCE_POLICY:
        manifest = row.get("dataset_manifest_sha256")
        if _pin(manifest):
            require_manifest_reference_policy_v8(registry, manifest, expected=policy)
        if (row.get("canonical_pose_kind") != "A_POSE"
                or any(k in row for k in ("native_reference_selection_review_sha256",
                                          "native_reference_eligibility_review_sha256"))):
            raise ValueError("REFERENCE_POSE_LEGACY_DRIFT")
        return policy
    asset = row.get("source_asset_sha256")
    manifest = row.get("dataset_manifest_sha256")
    program = row.get("canonical_pose_program_sha256")
    state = row.get("canonical_pose_state_sha256")
    if not all(_pin(x) for x in (asset, manifest, program, state)):
        raise ValueError("REFERENCE_POSE_NATIVE_IDENTITY")
    review = registry.get("factory_native_reference_selection:" + asset)
    if not isinstance(review, Mapping):
        raise ValueError("REFERENCE_POSE_SELECTION_HOLD")
    selection = review.get("selection")
    if (not isinstance(selection, Mapping)
            or set(selection) != {"policy", "state_kind", "source_state_evidence_sha256"}
            or selection.get("policy") != policy
            or selection.get("state_kind") not in NATIVE_REFERENCE_KINDS
            or selection.get("state_kind") != row.get("canonical_pose_kind")
            or not _pin(selection.get("source_state_evidence_sha256"))
            or not _pin(review.get("anatomical_frame_sha256"))
            or any(review.get(k) != v for k, v in dict(
                schema="BUSTED.NativeReferenceSelection.v8", source_asset_sha256=asset,
                dataset_manifest_sha256=manifest, reference_program_sha256=program,
                reference_state_sha256=state, native_reference_independently_qualified=True,
                stable_actor_reference_independently_verified=True,
                source_state_kind_independently_verified=True).items())
            or row.get("native_reference_selection_review_sha256") != _digest(dict(review))):
        raise ValueError("REFERENCE_POSE_SELECTION_DRIFT")
    if selection["state_kind"]==DERIVED_REFERENCE_KIND and any(review.get(k) is not True for k in (
            "derived_reference_pose_independently_verified","source_graph_and_bind_preserved",
            "reference_attachment_configuration_independently_reviewed","reference_visual_inspection_completed")):
        raise ValueError("REFERENCE_POSE_DERIVED_INDEPENDENT_REVIEW_HOLD")
    require_manifest_reference_policy_v8(registry, manifest, expected=policy)
    manifest_policy = registry["factory_reference_pose_policy:" + manifest]
    eligibility = registry.get("factory_native_reference_image_eligibility:" + asset)
    if (not isinstance(eligibility, Mapping)
            or any(eligibility.get(k) != v for k, v in dict(
                schema="BUSTED.NativeReferenceImageEligibility.v8", source_asset_sha256=asset,
                dataset_manifest_sha256=manifest, reference_program_sha256=program,
                reference_state_sha256=state,
                native_reference_selection_review_sha256=_digest(dict(review)),
                neutral_eligibility_policy_sha256=manifest_policy["neutral_eligibility_policy_sha256"],
                visibility_independently_qualified=True,
                anatomy_independently_qualified=True,
                mechanics_independently_qualified=True,
                surface_quality_independently_qualified=True).items())
            or any(not _pin(eligibility.get(k)) for k in (
                "visibility_evidence_sha256", "anatomy_evidence_sha256",
                "mechanics_evidence_sha256", "surface_quality_review_sha256"))
            or row.get("native_reference_eligibility_review_sha256") != _digest(dict(eligibility))):
        raise ValueError("REFERENCE_POSE_IMAGE_ELIGIBILITY_HOLD")
    return policy


def reference_registry_policy_v8(registry, *, stage, manifest):
    """Do not fit a single task on mixed pose policies in one manifest."""
    policies = {reference_row_policy_v8(r, registry) for r in registry.values()
                if isinstance(r, Mapping) and r.get("stage") == stage
                and r.get("dataset_manifest_sha256") == manifest
                and r.get("split") in ("TRAIN", "VAL", "UNSEEN_TEST")}
    if len(policies) != 1:
        raise ValueError("REFERENCE_POSE_REGISTRY_MIXED_OR_EMPTY")
    return next(iter(policies))


def require_checkpoint_reference_policy_v8(fields, expected):
    expected = require_reference_policy_v8(expected)
    if fields.get("reference_pose_policy", LEGACY_REFERENCE_POLICY) != expected:
        raise ValueError("REFERENCE_POSE_CHECKPOINT_POLICY_DRIFT")
    return expected


def validate_native_reference_render_selection_v8(fields, *, asset, program):
    """Candidate only: bind F05 geometry recipe to F07 source selection."""
    keys = {"schema", "selection", "source_asset_sha256", "reference_state_sha256",
            "reference_program_sha256", "anatomical_frame_sha256"}
    if (not isinstance(fields, Mapping) or set(fields) != keys
            or fields.get("schema") != "BUSTED.NativeReferenceSelection.v8"
            or fields.get("source_asset_sha256") != asset
            or fields.get("reference_program_sha256") != program
            or not all(_pin(fields.get(k)) for k in keys - {"schema", "selection"})):
        raise ValueError("REFERENCE_POSE_RENDER_SELECTION_DRIFT")
    selection = fields["selection"]
    if (not isinstance(selection, Mapping)
            or set(selection) != {"policy", "state_kind", "source_state_evidence_sha256"}
            or selection["policy"] != NATIVE_REFERENCE_POLICY
            or selection["state_kind"] not in NATIVE_REFERENCE_KINDS
            or not _pin(selection["source_state_evidence_sha256"])):
        raise ValueError("REFERENCE_POSE_RENDER_SELECTION_DRIFT")
    return dict(fields, selection=dict(selection))


def reference_pose_policy_fields_v8(policy):
    """Preserve legacy receipt digest ABI; native always carries explicit policy."""
    return ({"reference_pose_policy": NATIVE_REFERENCE_POLICY}
            if require_reference_policy_v8(policy) == NATIVE_REFERENCE_POLICY else {})


def require_reference_export_pair_v8(a_export, b_export):
    a = require_reference_policy_v8(a_export.get("reference_pose_policy", LEGACY_REFERENCE_POLICY))
    b = require_reference_policy_v8(b_export.get("reference_pose_policy", LEGACY_REFERENCE_POLICY))
    if a != b:
        raise ValueError("REFERENCE_POSE_EXPORT_PAIR_DRIFT")
    return a
