"""Actor-stable native reference selection. No reposing or review minting."""
from hashlib import sha256
import json
import numpy as np

POLICY = "SOURCE_NATIVE_REFERENCE_V1"
KINDS = ("SOURCE_BIND_REST", "SOURCE_DECLARED_DEFAULT")


def _pin(x):
    return type(x) is str and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def _digest(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_native_reference_selection_v8(selection, edits):
    if (not isinstance(selection, dict) or set(selection) != {"policy", "state_kind", "source_state_evidence_sha256"}
            or selection["policy"] != POLICY or selection["state_kind"] not in KINDS
            or not _pin(selection["source_state_evidence_sha256"])):
        raise ValueError("FACTORY_NATIVE_REFERENCE_SELECTION_DOMAIN")
    if not isinstance(edits, (list, tuple)) or len(edits):
        raise ValueError("FACTORY_NATIVE_REFERENCE_REPOSING_HOLD")
    return dict(selection)


def native_reference_selection_fields_v8(selection, program, posed_global, inverse_bind):
    """Pin the actual existing reference program and verify a bind-rest claim.

    SOURCE_DECLARED_DEFAULT is not assumed to equal bind. The existing
    reference geometry owner still verifies rigid frames and independent XYZ.
    """
    selection = validate_native_reference_selection_v8(selection, program.get("edits"))
    keys = ("source_asset_sha256", "source_local_sha256", "default_world_sha256", "profile_sha256", "frame_sha256", "review_sha256")
    if (program.get("schema") != "BUSTED.NativeReferencePoseProgram.v1"
            or any(not _pin(program.get(k)) for k in keys)):
        raise ValueError("FACTORY_NATIVE_REFERENCE_PROGRAM_DOMAIN")
    ids = tuple(program["node_ids"]); palette = tuple(program["palette_node_ids"])
    w = np.asarray(posed_global, dtype=np.float64); b = np.asarray(inverse_bind, dtype=np.float64)
    if (not palette or len(set(palette)) != len(palette) or not set(palette) <= set(ids)
            or w.shape != b.shape or w.shape != (len(palette), 4, 4)
            or not np.isfinite(w).all() or not np.isfinite(b).all()
            or not np.array_equal(w[:, 3], np.broadcast_to([0., 0., 0., 1.], (len(w), 4)))
            or not np.array_equal(b[:, 3], np.broadcast_to([0., 0., 0., 1.], (len(b), 4)))):
        raise ValueError("FACTORY_NATIVE_REFERENCE_MATRIX_DOMAIN")
    error = float(np.max(np.abs(w @ b - np.eye(4))))
    if selection["state_kind"] == "SOURCE_BIND_REST" and error > 1e-5:
        raise ValueError("FACTORY_NATIVE_REFERENCE_NOT_BIND_REST")
    # Full source scene state, independent of palette permutation. No per-view
    # reference choice; actor-level registry pins this to one reviewed state.
    state = dict(source_asset_sha256=program["source_asset_sha256"], node_ids=list(ids),
                 parent_ids=list(program["parent_ids"]), source_local_sha256=program["source_local_sha256"],
                 default_world_sha256=program["default_world_sha256"])
    fields = dict(schema="BUSTED.NativeReferenceSelection.v8", selection=selection,
                  source_asset_sha256=program["source_asset_sha256"],
                  reference_state_sha256=_digest(state), reference_program_sha256=_digest(program),
                  anatomical_frame_sha256=program["frame_sha256"])
    return fields, dict(bind_action_max_abs=error, teacher_admission=False)


def require_native_reference_selection_v8(fields, *, manifest, registry):
    """External single-reference review, shared across every source view."""
    if not _pin(manifest):
        raise ValueError("FACTORY_NATIVE_REFERENCE_MANIFEST_DOMAIN")
    key = "factory_native_reference_selection:" + fields["source_asset_sha256"]
    expected = dict(fields, dataset_manifest_sha256=manifest,
                    native_reference_independently_qualified=True,
                    stable_actor_reference_independently_verified=True,
                    source_state_kind_independently_verified=True)
    if registry.get(key) != expected:
        raise ValueError("FACTORY_NATIVE_REFERENCE_SELECTION_NOT_ADMITTED")
    return _digest(expected)
