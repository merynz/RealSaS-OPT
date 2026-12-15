"""Pinned retained native actor preparation, using the existing F00/TRS owners.

This is the reusable file caller extracted from the executed Asuka owner court.
It does not import a new source, select a new pose, approve a review, or train.
Optional evidence is explicitly supplied or withheld, never a negative label.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def _need(ok, reason):
    if not ok:
        raise ValueError("FACTORY_RETAINED_NATIVE_" + reason)


def _json(path):
    return json.loads(Path(path).read_text())


def _pinned_json(path, expected):
    raw = Path(path).read_bytes()
    _need(isinstance(expected, str) and len(expected) == 64
          and sha256(raw).hexdigest() == expected, "EXTERNAL_FILE_PIN")
    return json.loads(raw)


def _npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def prepare_retained_native_actor_v1(*, config, f00_root, binder_path, trs_path,
        structural_path, structural_file_sha256, scope_plan_path, scope_plan_file_sha256,
        sample_face_ids, sample_barycentric, sample_mask,
        axis_role=None, appearance=None, slr=None):
    """Return current owner candidates; caller retains exact review authority.

    The externally pinned structural binding commits F00, binder, sample recipe,
    scope and source purpose. Optional binding file pins are independently provided.
    No file path or actor name substitutes for its exact source hash.
    """
    from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
    from .native_f00_snapshot_v1 import read_native_f00_snapshot_v1
    from .native_trs_record_v1 import (
        read_native_trs_record_v1, prepare_native_trs_geometry_payload_v1,
    )
    from .native_actor_trs_payload_candidate_v1 import prepare_native_actor_trs_payload_candidate_v1
    from .native_trs_structural_binding_candidate_v1 import verify_native_trs_structural_binding_candidate_v1

    st = _pinned_json(structural_path, structural_file_sha256)
    plan = _pinned_json(scope_plan_path, scope_plan_file_sha256)
    scope = plan["base"]["actor_scope_review"]
    pin = digest_json(st)
    _need(digest_json(scope) == st["scope_review_sha256"]
          and plan["base"]["source_asset_sha256"] == st["source_purpose"]["source_asset_sha256"]
          and st["teacher_admission"] is False and st["training_admission"] is False,
          "SCOPE_SOURCE_PIN")
    raw = read_native_f00_snapshot_v1(f00_root,
                                      expected_candidate_sha256=st["source_candidate_sha256"])
    rec = read_native_trs_record_v1(_json(binder_path), _npz(trs_path),
                                    expected_candidate_sha256=st["binder_sha256"])
    _need(rec.source_asset_sha256 == st["source_purpose"]["source_asset_sha256"]
          and rec.source_candidate_sha256 == raw["candidate_sha256"], "SOURCE_JOIN")
    full = prepare_native_trs_geometry_payload_v1(
        raw, rec, sample_face_ids=sample_face_ids, sample_barycentric=sample_barycentric,
        sample_mask=sample_mask)
    payload = prepare_native_actor_trs_payload_candidate_v1(
        raw, rec, full, review=scope, expected_review_sha256=st["scope_review_sha256"])
    policy = config.material_record_policy_v1()
    bound = verify_native_trs_structural_binding_candidate_v1(
        raw, rec, payload, policy=policy, identity=st, expected_binding_sha256=pin)
    candidates = dict(structural=bound)
    states = dict(structural="BOUND_CANDIDATE")
    errors = {}

    def optional(name, spec, call):
        if spec is None:
            states[name] = "WITHHELD_NO_PINNED_EVIDENCE"
            return
        try:
            value = call(spec)
            _need(value["teacher_admission"] is False, "OPTIONAL_AUTHORITY")
            candidates[name] = value
            states[name] = "BOUND_CANDIDATE"
        except Exception as e:
            states[name] = "HOLD_REVIEW_REQUIRED"
            errors[name] = dict(type=type(e).__name__, message=str(e))

    def axis_call(s):
        from .native_axis_positive_role_candidate_v1 import verify_native_axis_positive_role_candidate_v1
        ident = _pinned_json(s["binding"], s["binding_file_sha256"])
        return verify_native_axis_positive_role_candidate_v1(
            raw, rec, structural_binding=st, expected_structural_binding_sha256=pin,
            evidence=_json(s["evidence"]), identity=ident,
            expected_binding_sha256=digest_json(ident))

    def appearance_call(s):
        from .native_trs_appearance_binding_candidate_v1 import verify_native_trs_appearance_binding_candidate_v1
        ident = _pinned_json(s["binding"], s["binding_file_sha256"])
        return verify_native_trs_appearance_binding_candidate_v1(
            raw, rec, payload, policy=policy, structural_identity=st,
            expected_structural_binding_sha256=pin, identity=ident,
            expected_binding_sha256=digest_json(ident),
            expected_evidence_sha256=ident["measurement_evidence_sha256"],
            retained_scoped_samples=_npz(s["samples"]))

    def slr_call(s):
        from .native_trs_slr_role_binding_candidate_v1 import verify_native_trs_slr_role_binding_candidate_v1
        ident = _pinned_json(s["binding"], s["binding_file_sha256"])
        return verify_native_trs_slr_role_binding_candidate_v1(
            raw, rec, payload, policy=policy, structural_identity=st,
            expected_structural_binding_sha256=pin, identity=ident,
            expected_binding_sha256=digest_json(ident),
            carrier_review=_json(s["carrier"]), expected_carrier_review_sha256=ident["carrier_review_sha256"],
            role_review=_json(s["review"]), expected_role_review_sha256=ident["role_review_sha256"])

    optional("axis_role", axis_role, axis_call)
    optional("appearance", appearance, appearance_call)
    optional("slr_role", slr, slr_call)
    # A bound candidate is not a manual visual or independent mathematical review.
    # The caller can continue preparing other channels, but cannot promote an
    # incomplete actor to the teacher registry using this return value.
    report = dict(schema="BUSTED.FactoryRetainedNativeActorCandidate.v1",
        source_purpose=st["source_purpose"], f00_sha256=raw["candidate_sha256"],
        binder_sha256=rec.candidate_sha256, structural_sha256=pin,
        scope_review_sha256=st["scope_review_sha256"],
        candidate_bindings={k: v["binding_sha256"] for k, v in candidates.items()},
        channel_status=states, errors=errors,
        structural_bound_channels=list(st["channels"]),
        structural_withheld_channels=st["withheld_channels"],
        visual_review_status="REQUIRED_NOT_ISSUED_BY_PRODUCER",
        mathematical_review_status="OWNER_REPLAY_CANDIDATE_ONLY",
        raw_import_rechecked=False, teacher_admission=False, training_admission=False)
    return dict(report=report, raw=raw, record=rec, payload=payload, candidates=candidates)
