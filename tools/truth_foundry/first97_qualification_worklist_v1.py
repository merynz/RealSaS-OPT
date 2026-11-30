"""Join First97 numeric field and native-family evidence, without issuing review authority."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
from .first97_scope_factory_v1 import _atomic_json,_json_digest
from .first97_admission_inventory_v1 import verify_family_v1,_frame_digest,FAMILIES,SCHEMA as INVENTORY_SCHEMA
from .native_surface_scope_v4 import sha,need
from .native_scope_review_materialization_v1 import digest

SCHEMA="BUSTED.First97QualificationWorklist.v1"

def join_inventory_v1(union,inventory):
    need(union.get("schema")=="BUSTED.First97ScopeUnionManifest.v1"
         and inventory.get("schema")==INVENTORY_SCHEMA
         and union.get("teacher_admission") is False
         and inventory.get("teacher_admission") is False
         and union.get("model_batch_bound") is False
         and inventory.get("model_batch_bound") is False,
         "QUALIFICATION_INPUT_AUTHORITY")
    a={x["scope"]:x for x in union["rows"]}
    b={x["scope"]:x for x in inventory["rows"]}
    need(len(a)==len(b)==len(union["rows"])==len(inventory["rows"])==98
         and set(a)==set(b) and len({r["record_id"] for r in b.values()})==97,
         "QUALIFICATION_ROSTER")
    for key in sorted(a):
        u,i=a[key],b[key]
        need(u["source_id"]==i["record_id"] and u["native_receipt_sha256"]==i["native_receipt_sha256"]
             and u["state"]=="NUMERIC_COMPLETE","QUALIFICATION_ACTOR_IDENTITY:"+key)
        yield u,i

def inspect_v1(u,i,inventory,baseline,recovery,allowed_roots):
    row=dict(scope=i["scope"],record_id=i["record_id"],source_id=i["source_id"],
        native_receipt_sha256=i["native_receipt_sha256"],source_asset_sha256=i["source_asset_sha256"],
        license_receipt_sha256=i["license_receipt_sha256"],families={},teacher_admission=False)
    folder=Path(u["factory_path"]).resolve()
    need(any(folder.is_relative_to(r) for r in allowed_roots),"QUALIFICATION_FACTORY_PATH")
    fp=folder/"FACTORY_RECEIPT.json";rp=folder/"fields"/"REPORT.json"
    need(sha(fp)==u["factory_receipt_sha256"],"QUALIFICATION_FACTORY_DRIFT")
    factory=json.loads(fp.read_text())
    need(sha(rp)==factory["files"]["fields/REPORT.json"] and factory["files"]["fields/SCOPED_FIELD_TARGETS.npz"]==u["archive_sha256"],
         "QUALIFICATION_FIELD_LINEAGE")
    field=json.loads(rp.read_text())
    need(field["native_receipt_sha256"]==i["native_receipt_sha256"] and field["source_asset_sha256"]==i["source_asset_sha256"]
         and field["teacher_admission"] is False and field["model_batch_bound"] is False,
         "QUALIFICATION_FIELD_SOURCE")
    # Only report hashes here: the union already validated archive bytes.
    # The actual admission binder MUST independently recheck archive bytes.
    review=field["review"]
    frame=_frame_digest({"frame":{"canonical_from_reference_yup":review["canonical_from_reference_yup"]}})
    excluded=field.get("degenerate_diagnostic_scope_ids",[])
    need(excluded==u["diagnostic_only_scope_ids"],"QUALIFICATION_DIAGNOSTIC_DRIFT")
    row.update(field_report_sha256=sha(rp),field_archive_sha256=u["archive_sha256"],
        canonical_frame_sha256=frame,native_component_inventory_sha256=digest(
            {k:review[k] for k in ("native_face_ids","face_scope_ids","scope_ids")}),
        diagnostic_only_scope_ids=excluded,canonical_collapse_scope_ids=u["canonical_collapse_scope_ids"],
        scope_count=len(review["scope_ids"]),unsigned_pairs=u["unsigned"]["verified_pairs"],
        signed_pairs=u["signed"]["verified_pairs"],review_requests=[
            "INDEPENDENT_CANONICAL_FRAME","INDEPENDENT_SCOPE_PARTITION",
            "INDEPENDENT_DOMAIN_AND_SIGN","PRODUCT_CONDITIONING_AND_SPLIT"])
    for stage in ("unsigned","signed"):
        entry=u[stage];p=Path(entry["path"]).resolve()
        need(any(p.is_relative_to(r) for r in allowed_roots) and sha(p)==entry["sha256"],
             "QUALIFICATION_REPLAY_RECEIPT_DRIFT:"+stage)
        row[stage+"_replay_receipt_sha256"]=entry["sha256"]
    for family in FAMILIES:
        try:
            report,arrays,h=verify_family_v1(inventory,i,family,baseline,recovery)
            need(_frame_digest(report)==frame,"QUALIFICATION_CROSS_FAMILY_FRAME")
            f=dict(state="NUMERIC_BYTES_AND_FRAME_VERIFIED",receipt_sha256=h)
            if arrays is not None:
                if family=="rig":f.update(joints=len(arrays["native_node_ids"]),role_supervision_admitted=False)
                if family=="surface":
                    known=arrays["slr_numeric_known"]
                    mask=arrays["trainer_mask"]
                    need(known.dtype==mask.dtype==np.bool_ and known.shape==mask.shape and not mask.any(),
                         "QUALIFICATION_SURFACE_AUTHORITY")
                    f.update(surface_samples=len(known),slr_numeric_samples=int(known.sum()),
                         skin_state=report["skin_state"])
            else:
                f["candidate_state"]=i["families"][family]["state"]
            row["families"][family]=f
        except (OSError,ValueError,TypeError,KeyError,IndexError) as exc:
            row["families"][family]=dict(state="HOLD",reason=str(exc))
    row["state"]="REVIEW_REQUIRED" if all(x["state"]=="NUMERIC_BYTES_AND_FRAME_VERIFIED" for x in row["families"].values()) else "FAMILY_HOLD"
    return row

def run(union_path,inventory_path,baseline,recovery,out,allowed_roots):
    union_path,inventory_path,baseline,recovery,out=map(lambda p:Path(p).resolve(),(union_path,inventory_path,baseline,recovery,out))
    allowed_roots=[Path(p).resolve() for p in allowed_roots]
    need(all(not out.is_relative_to(p) and not p.is_relative_to(out) for p in [baseline,recovery,*allowed_roots]),
         "QUALIFICATION_OUTPUT_OVERLAP")
    union=json.loads(union_path.read_text());inventory=json.loads(inventory_path.read_text())
    pairs=list(join_inventory_v1(union,inventory));out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for u,i in pairs:
        try:row=inspect_v1(u,i,inventory,baseline,recovery,allowed_roots)
        except (OSError,ValueError,TypeError,KeyError,IndexError) as exc:
            row=dict(scope=i["scope"],state="HOLD",reason=str(exc),teacher_admission=False)
        rows.append(row)
        report=dict(schema=SCHEMA,union_manifest_sha256=sha(union_path),inventory_sha256=sha(inventory_path),
            expected_actors=98,visited_actors=len(rows),states=dict(Counter(x["state"] for x in rows)),
            teacher_admission=False,model_batch_bound=False,training_started=False,rows=rows)
        _atomic_json(out/"WORKLIST.json",report)
        print(row["scope"],row["state"],row.get("reason",""),flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("union","inventory","baseline","recovery","out"):p.add_argument("--"+n,required=True)
    p.add_argument("--allowed-root",action="append",required=True)
    a=p.parse_args()
    run(a.union,a.inventory,a.baseline,a.recovery,a.out,a.allowed_root)
