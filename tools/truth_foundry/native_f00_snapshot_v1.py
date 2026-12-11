"""Immutable-byte F00 evidence capture and field-level determinism court.

A matching raw-source digest is not a matching derived candidate digest.
Never authorize replacement by a numerical comparison. Store complete raw
identity/arrays for subsequent factory stages rather than rerunning F00
under an unrecorded BLAS implementation.
"""
from collections.abc import Mapping
import json
from pathlib import Path
import numpy as np
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from .native_reference_render_plan_v1 import array_digest_v1
from .native_source_gauge_v8 import _valid


def seal_native_f00_snapshot_v1(candidate, directory):
    a,i=_valid(candidate)
    if candidate.get("teacher_admission") is not False:
        raise ValueError("F00_SNAPSHOT_AUTHORITY")
    p=Path(directory);p.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(p/"ARRAYS.npz",**a)
    (p/"IDENTITY.json").write_text(json.dumps(i,sort_keys=True,indent=2,allow_nan=False))
    rec=dict(schema="BUSTED.NativeF00Snapshot.v1",
        candidate_sha256=candidate["candidate_sha256"],
        source_asset_sha256=i["source_asset_sha256"],teacher_admission=False)
    (p/"RECEIPT.json").write_text(json.dumps(rec,sort_keys=True,indent=2))
    read_native_f00_snapshot_v1(p,expected_candidate_sha256=rec["candidate_sha256"])
    return rec


def read_native_f00_snapshot_v1(directory,*,expected_candidate_sha256):
    p=Path(directory)
    i=json.loads((p/"IDENTITY.json").read_text())
    rec=json.loads((p/"RECEIPT.json").read_text())
    expected=dict(schema="BUSTED.NativeF00Snapshot.v1",
        candidate_sha256=expected_candidate_sha256,
        source_asset_sha256=i["source_asset_sha256"],teacher_admission=False)
    if rec!=expected or digest_json(i)!=expected_candidate_sha256:
        raise ValueError("F00_SNAPSHOT_IDENTITY_DRIFT")
    with np.load(p/"ARRAYS.npz",allow_pickle=False) as f:
        a={k:f[k] for k in f.files}
    if set(a)!=set(i["arrays"]) or any(array_digest_v1(v)!=i["arrays"][k] for k,v in a.items()):
        raise ValueError("F00_SNAPSHOT_ARRAY_DRIFT")
    c=dict(identity=i,arrays=a,candidate_sha256=expected_candidate_sha256,
        teacher_admission=False,source_rights_qualified=False,family_split_approved=False,
        default_pose_independently_replayed=False,unsupported_vertices=int((~a["support"]).sum()))
    _valid(c)
    return c


def compare_native_f00_snapshots_v1(left,right):
    """Audit exact differences without inventing an equivalence receipt."""
    a,i=_valid(left);b,j=_valid(right)
    def changes(x,y,prefix=""):
        if isinstance(x,Mapping) and isinstance(y,Mapping):
            return [k for n in sorted(set(x)|set(y)) for k in (
                [prefix+n] if n not in x or n not in y else changes(x[n],y[n],prefix+n+"."))]
        if isinstance(x,list) and isinstance(y,list) and len(x)==len(y):
            return [k for n,(u,v) in enumerate(zip(x,y))
                    for k in changes(u,v,prefix+str(n)+".")]
        return [] if x==y else [prefix.rstrip(".")]
    rows={}
    for k in sorted(set(a)|set(b)):
        if k not in a or k not in b:
            rows[k]={"status":"FIELD_SET_DRIFT"};continue
        u,v=a[k],b[k]
        row=dict(dtype_equal=u.dtype==v.dtype,shape_equal=u.shape==v.shape,
            byte_equal=array_digest_v1(u)==array_digest_v1(v))
        if row["dtype_equal"] and row["shape_equal"]:
            row["value_equal"]=bool(np.array_equal(u,v))
            if u.dtype.kind=="f" and np.isfinite(u).all() and np.isfinite(v).all():
                row["max_abs_difference"]=float(np.max(np.abs(u.astype(np.float64)-v.astype(np.float64)),initial=0))
        rows[k]=row
    return dict(old_candidate_sha256=left["candidate_sha256"],
        new_candidate_sha256=right["candidate_sha256"],
        same_source_bytes=i["source_asset_sha256"]==j["source_asset_sha256"] and i["dependencies"]==j["dependencies"],
        identity_fields_changed=changes(i,j),arrays=rows,
        exact_identity_equal=left["candidate_sha256"]==right["candidate_sha256"],
        replacement_authorized=False,teacher_admission=False)
