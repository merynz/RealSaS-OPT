"""Variable-cardinality source inventory. No native mesh modification.
A geometric leaf is a separately measured surface; a logical domain may own
many leaves. Semantics and mechanical membership are independent relations.
All inputs remain proposals until independent source and field courts admit them.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
import numpy as np

KINDS = {"OPEN", "CLOSED_CANDIDATE", "UNKNOWN", "CLOSED_QUALIFIED"}

@dataclass(frozen=True)
class Leaf:
    leaf_id: int
    face_ids: tuple[int, ...]
    native_shell_ids: tuple[int, ...]
    kind: str
    field_receipt: str | None = None

@dataclass(frozen=True)
class Domain:
    domain_id: int
    leaf_ids: tuple[int, ...]
    evidence_sha256: str

def digest_ok(h):
    return isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h)

def validate_inventory(face_shell, leaves, domains, *, selected_faces=None, native_face_ids=None):
    """Every selected native face exactly once; shell addresses unchanged.
    Splits require an explicit face partition. Logical grouping does not weld.
    Neither a closed candidate nor a logical group acquires SDF by grouping.
    """
    face_shell = np.asarray(face_shell)
    if face_shell.ndim != 1 or face_shell.dtype.kind not in "iu" or np.any(face_shell < 0):
        raise ValueError("DOMAIN_NATIVE_FACE_SHELL")
    addresses = np.arange(len(face_shell)) if native_face_ids is None else np.asarray(native_face_ids)
    if addresses.shape != face_shell.shape or addresses.dtype.kind not in "iu" or (addresses < 0).any() or len(np.unique(addresses)) != len(addresses):
        raise ValueError("DOMAIN_NATIVE_FACE_ADDRESS")
    shell_by_face = dict(zip(addresses.tolist(),face_shell.tolist()))
    selected = set(shell_by_face) if selected_faces is None else set(selected_faces)
    if not selected or any(type(i) is not int or i not in shell_by_face for i in selected):
        raise ValueError("DOMAIN_SELECTED_FACE_SCOPE")
    ids = set()
    covered = Counter()
    for leaf in leaves:
        if type(leaf.leaf_id) is not int or leaf.leaf_id < 0 or leaf.leaf_id in ids or leaf.kind not in KINDS:
            raise ValueError("DOMAIN_LEAF_ID_KIND")
        ids.add(leaf.leaf_id)
        if not leaf.face_ids or any(type(i) is not int or i not in selected for i in leaf.face_ids):
            raise ValueError("DOMAIN_LEAF_FACE_SCOPE")
        expected = {shell_by_face[i] for i in leaf.face_ids}
        if expected != set(leaf.native_shell_ids) or len(expected) != len(leaf.native_shell_ids):
            raise ValueError("DOMAIN_NATIVE_SHELL_LINEAGE")
        if leaf.kind == "CLOSED_QUALIFIED" and not digest_ok(leaf.field_receipt):
            raise ValueError("DOMAIN_SIGN_AUTHORITY_REQUIRED")
        if leaf.kind != "CLOSED_QUALIFIED" and leaf.field_receipt is not None:
            raise ValueError("DOMAIN_UNQUALIFIED_SIGN_RECEIPT")
        covered.update(leaf.face_ids)
    if set(covered) != selected or any(n != 1 for n in covered.values()):
        raise ValueError("DOMAIN_FACE_PARTITION")
    domain_ids = set()
    owners = Counter()
    for domain in domains:
        if (type(domain.domain_id) is not int or domain.domain_id < 0 or domain.domain_id in domain_ids
            or not domain.leaf_ids or not digest_ok(domain.evidence_sha256)):
            raise ValueError("DOMAIN_GROUP_EVIDENCE_REQUIRED")
        domain_ids.add(domain.domain_id)
        owners.update(domain.leaf_ids)
    if set(owners) != ids or any(n != 1 for n in owners.values()):
        raise ValueError("DOMAIN_LEAF_PARTITION")
    return {"faces":len(selected), "leaves":len(ids), "domains":len(domain_ids),
            "signed_candidates":sum(x.kind == "CLOSED_CANDIDATE" for x in leaves),
            "teacher_admission":False}

def field_batches(leaves, *, query_count, pair_budget):
    """Stream leaf/query slices; the budget controls memory, never cardinality.
    All pairs are visited exactly once. No silent truncation.
    """
    if type(query_count) is not int or query_count < 1 or type(pair_budget) is not int or pair_budget < 1:
        raise ValueError("DOMAIN_QUERY_BUDGET")
    for leaf in leaves:
        for start in range(0, query_count, pair_budget):
            yield leaf.leaf_id, slice(start, min(start + pair_budget, query_count))

def signed_mask(leaf, udf, sdf, mask, *, trusted_receipts):
    """Validate an independently supplied per-leaf field; no union SDF.
    A hash-shaped receipt is not itself admission; caller supplies trusted IDs.
    """
    u, s, m = np.asarray(udf), np.asarray(sdf), np.asarray(mask)
    if u.shape != s.shape or u.shape != m.shape or m.dtype != np.bool_:
        raise ValueError("DOMAIN_FIELD_SHAPE")
    if not np.isfinite(u).all() or (u < 0).any() or not np.isfinite(s[m]).all():
        raise ValueError("DOMAIN_FIELD_VALUE")
    if m.any():
        if leaf.kind != "CLOSED_QUALIFIED" or leaf.field_receipt not in trusted_receipts:
            raise ValueError("DOMAIN_SIGN_NOT_INDEPENDENT")
        if not np.allclose(np.abs(s[m]), u[m], atol=1e-5, rtol=1e-4) or not ((s[m]<0).any() and (s[m]>0).any()):
            raise ValueError("DOMAIN_SIGN_DISTANCE_OR_COVERAGE")
    elif leaf.kind == "CLOSED_QUALIFIED":
        raise ValueError("DOMAIN_SIGN_MISSING")
    return m.copy()
