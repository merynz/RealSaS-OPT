"""Join First97 numeric field and native-family evidence, without issuing review authority."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
from .first97_scope_factory_v1 import _atomic_json,_json_digest
from .first97_admission_inventory_v1 import verify_family_v1,_frame_digest,rig_abi_preflight_v1,FAMILIES,SCHEMA as INVENTORY_SCHEMA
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

def surface_abi_preflight_v1(arrays):
    """Report the actual NativeFaceLayerSamplesV1 numeric domain.

    This is not SLR authority. Keep source face IDs and all support
    separately; never turn unknown semantic labels into background.
    """
    a=arrays
    v,f,l,c,ids,b=(a[k] for k in ("vertices","faces","face_layer_ids",
        "face_component_ids","sample_face_ids","sample_barycentric"))
    need(v.ndim==2 and v.shape[1]==3 and len(v)>0 and v.dtype==np.float32
         and np.isfinite(v).all() and f.ndim==2 and f.shape[1]==3 and len(f)>0
         and f.dtype==np.int64 and f.min()>=0 and f.max()<len(v)
         and l.shape==c.shape==(len(f),) and l.dtype==c.dtype==np.int64
         and (l>=-1).all() and (c>=0).all()
         and ids.ndim==1 and len(ids)>0 and ids.dtype==np.int64
         and ids.min()>=0 and ids.max()<len(f) and b.shape==(len(ids),3)
         and b.dtype==v.dtype and np.isfinite(b).all()
         and (b>=-1e-7).all() and (b<=1+1e-7).all()
         and np.allclose(b.sum(1),1.,atol=1e-6,rtol=0),"QUALIFICATION_SURFACE_ABI")
    repeated=(f[:,0]==f[:,1])|(f[:,1]==f[:,2])|(f[:,2]==f[:,0])
    tri=v[f[ids]]
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=-1)
    positive=area>1e-11
    coverage=np.zeros(len(v),bool);coverage[f]=True
    def conflict(values):
        lo=np.full(len(v),np.iinfo(np.int64).max,np.int64);hi=np.full(len(v),-1,np.int64)
        np.minimum.at(lo,f.ravel(),np.repeat(values,3))
        np.maximum.at(hi,f.ravel(),np.repeat(values,3))
        return int((coverage&(lo!=hi)).sum())
    component_conflicts=conflict(c);layer_conflicts=conflict(l)
    reasons=[]
    if repeated.any():reasons.append("REPEATED_FACE_INDEX")
    if not positive.all():reasons.append("SAMPLE_AREA_THRESHOLD")
    if not coverage.all():reasons.append("VERTEX_COVERAGE")
    if component_conflicts:reasons.append("INDEXED_COMPONENT_CONFLICT")
    slr=positive&(l[ids]>=0)
    support=a.get("native_vertex_skin_numeric_known")
    skin_samples=0
    if support is not None:
        need(support.dtype==np.bool_ and support.shape==(len(v),),"QUALIFICATION_SKIN_SUPPORT")
        skin_samples=int((positive&support[f[ids]].all(1)).sum())
    return dict(geometry_witness_state="NUMERIC_ABI_CANDIDATE" if not reasons else "HOLD",
        geometry_witness_reasons=reasons,strict_layer_partition_candidate=not reasons and not layer_conflicts and bool((l>=0).all()),
        repeated_index_faces=int(repeated.sum()),sample_area_holds=int((~positive).sum()),
        uncovered_vertices=int((~coverage).sum()),component_conflict_vertices=component_conflicts,
        layer_conflict_vertices=layer_conflicts,positive_area_known_slr_samples=int(slr.sum()),
        positive_area_full_corner_skin_samples=skin_samples,
        slr_supervision_admitted=False,skin_supervision_admitted=False)


def qualification_state_v1(row):
    families=row["families"]
    if set(families)!=set(FAMILIES) or any(x["state"] not in (
        "NUMERIC_BYTES_AND_FRAME_VERIFIED","NOT_APPLICABLE_NO_NATIVE_SKIN_PALETTE")
        for x in families.values()):
        return "FAMILY_HOLD"
    if row.get("independent_native_replay",{}).get("numeric_replay_pass") is not True:
        return "NATIVE_REPLAY_HOLD"
    if families["surface"].get("surface_abi",{}).get("geometry_witness_state")!="NUMERIC_ABI_CANDIDATE":
        return "SURFACE_ABI_HOLD"
    return "REVIEW_REQUIRED"


def inspect_v1(u,i,inventory,baseline,recovery,allowed_roots,*,native_root=None,axis_policy=None,restored_root=None,restored_families=None):
    restored_families=restored_families or {}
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
            restored=restored_families.get(family)
            if restored is None:
                report,arrays,h=verify_family_v1(inventory,i,family,baseline,recovery)
            else:
                original=i["families"][family]
                need(original["origin"]=="baseline" and restored_root is not None
                     and restored["original_report_sha256"]==original["report_sha256"]
                     and restored["state"]=="RESTORED_NUMERIC_CANDIDATE","QUALIFICATION_RESTORE_LINEAGE")
                substituted={**i,"families":{**i["families"],family:{**original,"report_sha256":restored["report_sha256"]}}}
                report,arrays,h=verify_family_v1(inventory,substituted,family,restored_root,recovery)
                need(h==restored["receipt_sha256"],"QUALIFICATION_RESTORE_RECEIPT_DRIFT")
            candidate_state=i["families"][family]["state"]
            if family=="rig" and candidate_state=="NOT_APPLICABLE_NO_NATIVE_SKIN_PALETTE":
                need(arrays is None and report.get("reason")==candidate_state,
                     "QUALIFICATION_NO_RIG_RECEIPT")
                row["families"][family]=dict(state="NOT_APPLICABLE_NO_NATIVE_SKIN_PALETTE",
                    receipt_sha256=h,independent_no_palette_replay_required=True)
                continue
            need(_frame_digest(report)==frame,"QUALIFICATION_CROSS_FAMILY_FRAME")
            f=dict(state="NUMERIC_BYTES_AND_FRAME_VERIFIED",receipt_sha256=h)
            if arrays is not None:
                if family=="rig":
                    f.update(joints=len(arrays["native_node_ids"]),role_supervision_admitted=False)
                    if axis_policy is not None:
                        f["axis_numeric_preflight"]=rig_abi_preflight_v1(arrays,**axis_policy)
                    else:f["axis_numeric_preflight"]=dict(state="HOLD",reasons=["ACTUAL_MODEL_POLICY_REQUIRED"])
                if family=="surface":
                    known=arrays["slr_numeric_known"]
                    mask=arrays["trainer_mask"]
                    need(known.dtype==mask.dtype==np.bool_ and known.shape==mask.shape and not mask.any(),
                         "QUALIFICATION_SURFACE_AUTHORITY")
                    f.update(surface_samples=len(known),slr_numeric_samples=int(known.sum()),
                         skin_state=report["skin_state"],surface_abi=surface_abi_preflight_v1(arrays))
            else:
                f["candidate_state"]=i["families"][family]["state"]
            row["families"][family]=f
        except (OSError,ValueError,TypeError,KeyError,IndexError) as exc:
            row["families"][family]=dict(state="HOLD",reason=str(exc))
    if native_root is not None and all(x["state"] in ("NUMERIC_BYTES_AND_FRAME_VERIFIED","NOT_APPLICABLE_NO_NATIVE_SKIN_PALETTE") for x in row["families"].values()):
        from .independent_native_rig_surface_replay_v1 import replay_native_archive_v1
        def family_path(name):
            root=restored_root if name in restored_families else baseline if i["families"][name]["origin"]=="baseline" else recovery
            return Path(root)/name/i["scope"]
        rig=None if i["families"]["rig"]["state"]=="NOT_APPLICABLE_NO_NATIVE_SKIN_PALETTE" else family_path("rig")
        try:
            replay=replay_native_archive_v1(Path(native_root)/i["scope"],rig,family_path("surface"))
            need(replay["native_receipt_sha256"]==i["native_receipt_sha256"] and replay["source_asset_sha256"]==i["source_asset_sha256"] and replay["numeric_replay_pass"] is True,"QUALIFICATION_NATIVE_REPLAY_IDENTITY")
            row["independent_native_replay"]=replay
        except (OSError,ValueError,TypeError,KeyError,IndexError,np.linalg.LinAlgError) as exc:
            row["independent_native_replay"]=dict(numeric_replay_pass=False,reason=str(exc))
    else:
        row["independent_native_replay"]=dict(numeric_replay_pass=False,reason="NATIVE_REPLAY_NOT_EXECUTED")
    row["state"]=qualification_state_v1(row)
    row["axis_numeric_state"]=row["families"].get("rig",{}).get("axis_numeric_preflight",{}).get("state","NOT_APPLICABLE_OR_HOLD")
    return row

def run(union_path,inventory_path,baseline,recovery,out,allowed_roots,*,native_root=None,axis_policy=None):
    union_path,inventory_path,baseline,recovery,out=map(lambda p:Path(p).resolve(),(union_path,inventory_path,baseline,recovery,out))
    allowed_roots=[Path(p).resolve() for p in allowed_roots]
    need(all(not out.is_relative_to(p) and not p.is_relative_to(out) for p in [baseline,recovery,*allowed_roots,*([Path(native_root).resolve()] if native_root else [])]),
         "QUALIFICATION_OUTPUT_OVERLAP")
    union=json.loads(union_path.read_text());inventory=json.loads(inventory_path.read_text())
    pairs=list(join_inventory_v1(union,inventory));out.mkdir(parents=True,exist_ok=True)
    uh,ih=sha(union_path),sha(inventory_path)
    rows=[]
    for index,(u,i) in enumerate(pairs,1):
        print(f"QUALIFICATION_START {index}/98 {i['scope']}",flush=True)
        try:row=inspect_v1(u,i,inventory,baseline,recovery,allowed_roots,native_root=native_root,axis_policy=axis_policy)
        except (OSError,ValueError,TypeError,KeyError,IndexError) as exc:
            row=dict(scope=i["scope"],state="HOLD",reason=str(exc),teacher_admission=False)
        rows.append(row)
        report=dict(schema=SCHEMA,union_manifest_sha256=uh,inventory_sha256=ih,axis_policy=axis_policy,
            expected_actors=98,visited_actors=len(rows),states=dict(Counter(x["state"] for x in rows)),
            teacher_admission=False,model_batch_bound=False,training_started=False,rows=rows)
        _atomic_json(out/"WORKLIST.json",report)
        print(row["scope"],row["state"],row.get("reason",""),flush=True)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("union","inventory","baseline","recovery","out"):p.add_argument("--"+n,required=True)
    p.add_argument("--allowed-root",action="append",required=True)
    p.add_argument("--native-root")
    p.add_argument("--axis-policy")
    a=p.parse_args()
    run(a.union,a.inventory,a.baseline,a.recovery,a.out,a.allowed_root,native_root=a.native_root,axis_policy=json.loads(Path(a.axis_policy).read_text()) if a.axis_policy else None)
