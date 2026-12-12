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
                or set(row)-{"canonical_input_policy"} != {"schema", "dataset_manifest_sha256",
                               "reference_pose_policy", "neutral_eligibility_policy_sha256",
                               "independent_manifest_reference_policy_review"}
                or row.get("schema") != "BUSTED.ManifestReferencePosePolicy.v8"
                or row.get("dataset_manifest_sha256") != manifest
                or row.get("independent_manifest_reference_policy_review") is not True
                or not _pin(row.get("neutral_eligibility_policy_sha256"))):
            raise ValueError("REFERENCE_POSE_MANIFEST_REVIEW_HOLD")
        policy = require_reference_policy_v8(row.get("reference_pose_policy"))
        from .reference_framing_policy_v8 import LEGACY_INPUT_POLICY,require_reference_framing_v8
        framing=require_reference_framing_v8(row.get("canonical_input_policy",LEGACY_INPUT_POLICY))
        if framing!=LEGACY_INPUT_POLICY and policy!=NATIVE_REFERENCE_POLICY:
            raise ValueError("REFERENCE_POSE_MANIFEST_FRAMING_DRIFT")
    if expected is not None and policy != require_reference_policy_v8(expected):
        raise ValueError("REFERENCE_POSE_MANIFEST_POLICY_DRIFT")
    return policy


def native_manifest_framing_v8(registry,manifest):
    from .reference_framing_policy_v8 import LEGACY_INPUT_POLICY,require_reference_framing_v8
    require_manifest_reference_policy_v8(registry,manifest)
    return require_reference_framing_v8(registry.get("factory_reference_pose_policy:"+manifest,{}).get(
        "canonical_input_policy",LEGACY_INPUT_POLICY))


def require_native_visual_review_v8(registry,*,manifest,asset,program,state,selection_review_sha256):
    """Strict manifest authority: actual visual inspection, not render existence."""
    from .reference_framing_policy_v8 import SQUARE_INPUT_POLICY
    if native_manifest_framing_v8(registry,manifest)!=SQUARE_INPUT_POLICY:
        return None
    row=registry.get("factory_native_reference_visual:"+asset)
    expected=dict(schema="BUSTED.NativeReferenceVisualReview.v8",
        dataset_manifest_sha256=manifest,source_asset_sha256=asset,
        reference_program_sha256=program,reference_state_sha256=state,
        native_reference_selection_review_sha256=selection_review_sha256,
        original_actor_visually_inspected=True,reference_actor_visually_inspected=True,
        source_import_and_actor_scope_visually_verified=True)
    keys=("original_visual_evidence_sha256","reference_visual_evidence_sha256","inspection_review_sha256")
    if (not isinstance(row,Mapping) or set(row)!=set(expected)|set(keys)
            or any(row.get(k)!=v for k,v in expected.items())
            or any(not _pin(row.get(k)) for k in keys)):
        raise ValueError("REFERENCE_POSE_VISUAL_INSPECTION_HOLD")
    return _digest(dict(row))



GLOBAL_ORIENTATION_POLICY_V8 = "BUSTED_REVIEWED_WORLD_Y_UP_FRONT_NEG_Z_V1"

def require_native_global_orientation_review_v8(registry, row, visual_sha256):
    """Strict current native square input admission, not physical grounding.

    Keep the source pose and local mechanics. A proper reviewed global
    basis maps source up to +Y and source front (towards observer) to -Z.
    The independent registry must bind the same selected reference and
    visual evidence; a camera fit or anatomical frame alone is insufficient.
    """
    import math
    asset=row["source_asset_sha256"]
    review=registry.get("factory_native_reference_orientation:"+asset)
    expected=dict(schema="BUSTED.NativeReferenceOrientationReview.v8",
        policy=GLOBAL_ORIENTATION_POLICY_V8,
        dataset_manifest_sha256=row["dataset_manifest_sha256"],
        source_asset_sha256=asset,
        reference_program_sha256=row["canonical_pose_program_sha256"],
        reference_state_sha256=row["canonical_pose_state_sha256"],
        native_reference_selection_review_sha256=row["native_reference_selection_review_sha256"],
        native_reference_visual_review_sha256=visual_sha256,
        global_orientation_independently_verified=True,
        source_pose_preserved=True,nonroot_local_mechanics_preserved=True,
        reference_camera_basis_independently_verified=True)
    pins=("orientation_transport_evidence_sha256","reference_geometry_evidence_sha256",
          "reference_camera_basis_evidence_sha256")
    fields=set(expected)|set(pins)|{"source_up","source_front","support_relation"}
    if (not isinstance(review,Mapping) or set(review)!=fields
            or any(review.get(k)!=v for k,v in expected.items())
            or any(not _pin(review.get(k)) for k in pins)
            or review.get("support_relation") not in (
                "DISPLAY_SUPPORT_ONLY","AIRBORNE_OR_UNSUPPORTED","UNKNOWN")
            or row.get("native_reference_orientation_review_sha256")!=_digest(dict(review))):
        raise ValueError("REFERENCE_POSE_GLOBAL_ORIENTATION_HOLD")
    u,f=review["source_up"],review["source_front"]
    if (any(type(v) not in (list,tuple) or len(v)!=3
            or any(type(x) not in (int,float) or not math.isfinite(x) for x in v)
            for v in (u,f))
            or abs(sum(x*x for x in u)-1)>1e-9
            or abs(sum(x*x for x in f)-1)>1e-9
            or abs(sum(x*y for x,y in zip(u,f)))>1e-9):
        raise ValueError("REFERENCE_POSE_GLOBAL_ORIENTATION_BASIS_HOLD")
    return _digest(dict(review))


def reference_row_policy_v8(row, registry):
    """Verify native reference identity and image eligibility against registry."""
    if not isinstance(row, Mapping):
        raise ValueError("REFERENCE_POSE_ROW_DOMAIN")
    policy = require_reference_policy_v8(row.get("pose_policy", LEGACY_REFERENCE_POLICY))
    from .reference_framing_policy_v8 import LEGACY_INPUT_POLICY,require_reference_framing_v8
    framing=require_reference_framing_v8(row.get("canonical_input_policy",LEGACY_INPUT_POLICY))
    if policy == LEGACY_REFERENCE_POLICY:
        if framing!=LEGACY_INPUT_POLICY:
            raise ValueError("REFERENCE_POSE_LEGACY_FRAMING_DRIFT")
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
    if selection["state_kind"]==DERIVED_REFERENCE_KIND and (
            not _pin(review.get("derived_reference_evidence_sha256"))
            or any(review.get(k) is not True for k in (
                "derived_reference_pose_independently_verified","source_graph_and_bind_preserved",
                "reference_attachment_configuration_independently_reviewed","reference_visual_inspection_completed"))):
        raise ValueError("REFERENCE_POSE_DERIVED_INDEPENDENT_REVIEW_HOLD")
    require_manifest_reference_policy_v8(registry, manifest, expected=policy)
    if framing!=native_manifest_framing_v8(registry,manifest):
        raise ValueError("REFERENCE_POSE_MANIFEST_FRAMING_DRIFT")
    visual=require_native_visual_review_v8(registry,manifest=manifest,asset=asset,program=program,state=state,
        selection_review_sha256=_digest(dict(review)))
    if visual is not None and row.get("native_reference_visual_review_sha256")!=visual:
        raise ValueError("REFERENCE_POSE_VISUAL_REVIEW_JOIN_HOLD")
    # The current full-actor square ABI needs a separate orientation review.
    # Legacy input ABI remains readable for historical regressions.
    if visual is not None:
        require_native_global_orientation_review_v8(registry,row,visual)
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
    from .reference_framing_policy_v8 import LEGACY_INPUT_POLICY,require_checkpoint_framing_v8
    require_checkpoint_framing_v8(b_export,a_export.get("canonical_input_policy",LEGACY_INPUT_POLICY))
    return a
