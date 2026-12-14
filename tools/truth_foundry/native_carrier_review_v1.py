"""Source-only actor-local carrier review transport. No teacher authority."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from .native_reference_render_plan_v1 import array_digest_v1
from .native_source_gauge_v8 import _valid

SCHEMA = "BUSTED.NativeCarrierVisualReviewCandidate.v1"


def _need(ok, why):
    if not ok:
        raise ValueError("FACTORY_NATIVE_CARRIER_" + why)


def _sha(s):
    return type(s) is str and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def raw_face_components_v1(faces, vertex_count):
    """Raw shared-index connectivity, never a welded physical instance map."""
    f = np.asarray(faces)
    _need(type(vertex_count) is int and 3 <= vertex_count <= 262144
          and f.ndim == 2 and f.shape[1] == 3 and 0 < len(f) <= 524288
          and f.dtype.kind in "iu" and np.all((f >= 0) & (f < vertex_count))
          and np.all(f[:, 0] != f[:, 1]) and np.all(f[:, 1] != f[:, 2])
          and np.all(f[:, 0] != f[:, 2]), "FACE_DOMAIN")
    _need(np.all(np.bincount(f.ravel().astype(np.int64), minlength=vertex_count) > 0),
          "UNREFERENCED_VERTEX_HOLD")
    e = np.concatenate((f[:, [0, 1]], f[:, [0, 2]]))
    graph = coo_matrix((np.ones(len(e), dtype=np.int64), (e[:, 0], e[:, 1])),
                       shape=(vertex_count, vertex_count)).tocsr()
    n, vertex_component = connected_components(graph, directed=False)
    c = vertex_component[f[:, 0]]
    _need(np.all(vertex_component[f] == c[:, None]), "COMPONENT_REPLAY")
    ids, first = np.unique(c, return_index=True)
    _need(len(ids) == n, "COMPONENT_COVERAGE")
    remap = np.empty(n, dtype=np.int64)
    remap[ids[np.argsort(first)]] = np.arange(n, dtype=np.int64)
    return remap[c]


def compile_native_carrier_review_candidate_v1(raw_candidate, *, review, expected_review_sha256):
    """Compile explicit reviewed face ranges. HOLD remains -1, never a label.

    The namespace is actor-local visual carrier identity, not SLR, physical
    instance, attachment, or source-rights authority. No inferred groups.
    """
    a, i = _valid(raw_candidate)
    f = a["faces"]
    n, m = len(a["bind_vertices"]), len(f)
    fields = {"schema", "source_candidate_sha256", "binder_sha256", "ordered_faces_sha256",
              "atlas_sha256", "ranges", "teacher_admission"}
    _need(type(review) is dict and set(review) == fields and review["schema"] == SCHEMA
          and review["teacher_admission"] is False and _sha(expected_review_sha256)
          and digest_json(review) == expected_review_sha256
          and review["source_candidate_sha256"] == raw_candidate["candidate_sha256"]
          and _sha(review["binder_sha256"]) and _sha(review["atlas_sha256"])
          and review["ordered_faces_sha256"] == digest_json(f.tolist())
          and np.array_equal(a["native_face_ids"], np.arange(m))
          and np.array_equal(a["native_vertex_rows"], np.arange(n)), "REVIEW_PIN")
    rows = review["ranges"]
    _need(type(rows) is list and bool(rows), "RANGES")
    groups = []
    cursor = 0
    for row in rows:
        _need(type(row) is dict and set(row) == {"start", "end", "group", "evidence_sha256", "reason"}
              and type(row["start"]) is int and type(row["end"]) is int
              and row["start"] == cursor and cursor < row["end"] <= m
              and _sha(row["evidence_sha256"]) and type(row["reason"]) is str and bool(row["reason"].strip())
              and (row["group"] is None or (type(row["group"]) is str and bool(row["group"].strip()))),
              "RANGE_DOMAIN")
        cursor = row["end"]
        if row["group"] is not None and row["group"] not in groups:
            groups.append(row["group"])
    _need(cursor == m, "RANGE_COVERAGE")
    l = np.full(m, -1, dtype=np.int64)
    for row in rows:
        if row["group"] is not None:
            l[row["start"]:row["end"]] = groups.index(row["group"])
    c = raw_face_components_v1(f, n)
    nc = int(c.max()) + 1
    lo = np.full(nc, len(groups), dtype=np.int64)
    hi = np.full(nc, -1, dtype=np.int64)
    np.minimum.at(lo, c, l)
    np.maximum.at(hi, c, l)
    # A partial component is not silently expanded or split: review must
    # either cover that raw component consistently or retain it as HOLD.
    _need(np.array_equal(lo, hi), "CROSS_COMPONENT_REVIEW_HOLD")
    namespace = dict(schema="BUSTED.NativeCarrierCandidateNamespace.v1",
                     source_candidate_sha256=raw_candidate["candidate_sha256"],
                     binder_sha256=review["binder_sha256"], review_sha256=expected_review_sha256,
                     groups=groups, layer_sha256=array_digest_v1(l), component_sha256=array_digest_v1(c),
                     component_policy="RAW_INDEX_INCIDENCE_NOT_PHYSICAL_INSTANCE", teacher_admission=False)
    return dict(namespace=namespace, namespace_sha256=digest_json(namespace),
                face_layer_ids=l, face_component_ids=c, reviewed_face_mask=l >= 0,
                full_review_candidate=bool(np.all(l >= 0)), teacher_admission=False)


def bind_complete_native_carrier_review_candidate_v1(raw_candidate, record, *, review,
        expected_review_sha256, sample_face_ids, sample_barycentric, sample_mask):
    """Only a complete reviewed candidate may enter the existing TRS witness ABI."""
    from .native_trs_record_v1 import verify_native_trs_source_join_v1, prepare_native_trs_encoder_payload_v1
    verify_native_trs_source_join_v1(raw_candidate, record)
    _need(review.get("binder_sha256") == record.candidate_sha256, "BINDER_PIN")
    carrier = compile_native_carrier_review_candidate_v1(raw_candidate, review=review,
                                                       expected_review_sha256=expected_review_sha256)
    _need(carrier["full_review_candidate"], "UNRESOLVED_REVIEW_HOLD")
    return prepare_native_trs_encoder_payload_v1(raw_candidate, record,
        carrier_layer_ids=carrier["face_layer_ids"], carrier_component_ids=carrier["face_component_ids"],
        carrier_layer_namespace_sha256=carrier["namespace_sha256"], sample_face_ids=sample_face_ids,
        sample_barycentric=sample_barycentric, sample_mask=sample_mask)
