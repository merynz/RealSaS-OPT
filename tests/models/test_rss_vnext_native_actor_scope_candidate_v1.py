"""Scope review is independent of skin and preserves source face addresses."""
from copy import deepcopy
import numpy as np
import pytest
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from tools.truth_foundry.native_actor_scope_candidate_v1 import (
    SCHEMA,compile_native_actor_scope_candidate_v1)


def _case():
    a=dict(faces=np.array([[0,1,2],[2,3,4]],dtype=np.int64),
           bind_vertices=np.zeros((5,3)),native_face_ids=np.arange(2),
           native_vertex_rows=np.arange(5))
    i=dict(schema="BUSTED.NativeSourceSceneCandidate.v8",
           arrays={k:array_digest_v1(v) for k,v in a.items()})
    raw=dict(identity=i,arrays=a,candidate_sha256=digest_json(i),teacher_admission=False)
    review=dict(schema=SCHEMA,source_candidate_sha256=raw["candidate_sha256"],
                ordered_faces_sha256=digest_json(a["faces"].tolist()),atlas_sha256="a"*64,
                ranges=[dict(start=0,end=1,scope="ACTOR",reason="reviewed",evidence_sha256="b"*64),
                        dict(start=1,end=2,scope="SCENE",reason="reviewed",evidence_sha256="c"*64)],
                teacher_admission=False)
    return raw,review


def _compile(raw,review):
    return compile_native_actor_scope_candidate_v1(raw,review=review,
        expected_review_sha256=digest_json(review))


def test_scope_preserves_rows_and_shared_vertex():
    raw,r=_case()
    a=_compile(raw,r)
    assert a["actor_face_ids"].tolist()==[0]
    assert a["scene_face_ids"].tolist()==[1]
    assert a["shared_actor_scene_vertex_ids"].tolist()==[2]
    assert a["complete_candidate"] and not a["teacher_admission"]
    r["ranges"][1]["scope"]="UNKNOWN"
    b=_compile(raw,r)
    assert not b["complete_candidate"]
    assert b["unknown_face_ids"].tolist()==[1]
    assert not len(b["scene_face_ids"])


def test_scope_rejects_unpinned_and_incomplete_ranges():
    raw,r=_case()
    with pytest.raises(ValueError,match="REVIEW_PIN"):
        compile_native_actor_scope_candidate_v1(raw,review=r,expected_review_sha256="0"*64)
    x=deepcopy(r);x["ranges"].pop()
    with pytest.raises(ValueError,match="RANGE_COVERAGE"):
        _compile(raw,x)
    x=deepcopy(r);x["ordered_faces_sha256"]="0"*64
    with pytest.raises(ValueError,match="REVIEW_PIN"):
        _compile(raw,x)
    x=deepcopy(r);x["ranges"][1]["start"]=0
    with pytest.raises(ValueError,match="RANGE_DOMAIN"):
        _compile(raw,x)
