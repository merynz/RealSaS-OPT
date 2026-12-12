"""Candidate carrier transport must not manufacture semantic supervision."""
from copy import deepcopy

import numpy as np
import pytest

from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from tools.truth_foundry.native_carrier_review_v1 import (
    SCHEMA, raw_face_components_v1, compile_native_carrier_review_candidate_v1,
    bind_complete_native_carrier_review_candidate_v1,
)


def _fixture():
    # Two faces share an actual index; the third has coincident coordinates
    # but independent addresses and must remain a separate component.
    faces = np.array([[0, 1, 2], [2, 1, 3], [4, 5, 6]], dtype=np.int64)
    xyz = np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0],[0,0,0],[1,0,0],[0,1,0]],
                   dtype=np.float64)
    arrays = dict(faces=faces, bind_vertices=xyz, native_face_ids=np.arange(3),
                  native_vertex_rows=np.arange(7))
    ident = dict(schema="BUSTED.NativeSourceSceneCandidate.v8",
                 arrays={k:array_digest_v1(v) for k,v in arrays.items()})
    raw = dict(arrays=arrays, identity=ident, candidate_sha256=digest_json(ident),
               teacher_admission=False)
    review = dict(schema=SCHEMA, source_candidate_sha256=raw["candidate_sha256"],
                  binder_sha256="a"*64, ordered_faces_sha256=digest_json(faces.tolist()),
                  atlas_sha256="b"*64, teacher_admission=False,
                  ranges=[dict(start=0,end=2,group="body",evidence_sha256="c"*64,
                               reason="reviewed"),dict(start=2,end=3,group=None,
                               evidence_sha256="d"*64,reason="unresolved")])
    return raw, review


def _compile(raw, review):
    return compile_native_carrier_review_candidate_v1(
        raw, review=review, expected_review_sha256=digest_json(review))


def test_native_carrier_partial_review_preserves_hold():
    raw, review = _fixture()
    result = _compile(raw, review)
    assert result["face_component_ids"].tolist() == [0,0,1]
    assert result["face_layer_ids"].tolist() == [0,0,-1]
    assert result["reviewed_face_mask"].tolist() == [True,True,False]
    assert not result["full_review_candidate"]
    assert result["teacher_admission"] is False
    assert result["namespace"]["groups"] == ["body"]
    review["ranges"][1]["group"] = "equipment"
    result = _compile(raw, review)
    assert result["full_review_candidate"]
    assert result["face_layer_ids"].tolist() == [0,0,1]
    assert result["teacher_admission"] is False


def test_native_carrier_rejects_address_drift_and_component_splits():
    raw, review = _fixture()
    with pytest.raises(ValueError, match="REVIEW_PIN"):
        compile_native_carrier_review_candidate_v1(
            raw,review=review,expected_review_sha256="0"*64)
    for field in ("ordered_faces_sha256","source_candidate_sha256"):
        changed=deepcopy(review)
        changed[field]="0"*64
        with pytest.raises(ValueError,match="REVIEW_PIN"):
            _compile(raw,changed)
    changed=deepcopy(review)
    changed["ranges"][0]["end"]=1
    with pytest.raises(ValueError,match="RANGE_DOMAIN"):
        _compile(raw,changed)
    changed=deepcopy(review)
    first=changed["ranges"].pop(0)
    changed["ranges"]=[dict(first,end=1),dict(first,start=1,group=None)]+changed["ranges"]
    with pytest.raises(ValueError,match="CROSS_COMPONENT_REVIEW_HOLD"):
        _compile(raw,changed)
    with pytest.raises(ValueError,match="UNREFERENCED_VERTEX_HOLD"):
        raw_face_components_v1(raw["arrays"]["faces"],8)


def test_native_carrier_partial_does_not_dispatch_to_witness(monkeypatch):
    from tools.truth_foundry import native_trs_record_v1 as owner
    from types import SimpleNamespace
    raw, review = _fixture()
    monkeypatch.setattr(owner,"verify_native_trs_source_join_v1",lambda *a,**k:None)
    def unexpected(*a,**k):
        raise AssertionError("partial review reached witness")
    monkeypatch.setattr(owner,"prepare_native_trs_encoder_payload_v1",unexpected)
    with pytest.raises(ValueError,match="UNRESOLVED_REVIEW_HOLD"):
        bind_complete_native_carrier_review_candidate_v1(
            raw,SimpleNamespace(candidate_sha256=review["binder_sha256"]),
            review=review,expected_review_sha256=digest_json(review),
            sample_face_ids=None,sample_barycentric=None,sample_mask=None)
