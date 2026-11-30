"""Immutable native teacher candidate inventory and archive ABI preflight.

No review authority is granted by this module. The scope factory, semantic
review, live model configuration, split and training registries remain separate.
"""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import zipfile
import numpy as np
from .first97_component_census_v1 import plan_manifest_v1
from .first97_scope_factory_v1 import _atomic_json,_json_digest
from .native_surface_scope_v4 import sha,need,load
from .curator_training_rights_v1 import digest
from hashlib import sha256

SCHEMA="BUSTED.First97AdmissionCandidateInventory.v1"
FAMILIES=("frame","rig","surface")

def build_inventory_v1(plan_path,baseline_path,recovery_path,rights_zip,*,numeric_native_root=None):
    plan_path,baseline_path,recovery_path=map(Path,(plan_path,baseline_path,recovery_path))
    plan,base,rec=[json.loads(p.read_text()) for p in (plan_path,baseline_path,recovery_path)]
    manifest=plan_manifest_v1(plan); scopes={x["scope"]:x for x in manifest}
    need(len(manifest)==len(scopes)==98 and len({x["source_id"] for x in manifest})==97
         and all(x.get("native_receipt_sha256") for x in manifest),"INVENTORY_PINNED_POPULATION")
    need(base.get("schema")=="BUSTED.First97NativeTeacherFactory.v1"
         and base.get("processed_scopes")==98 and base.get("teacher_admission") is False
         and rec.get("schema")=="BUSTED.First97NativeTeacherHoldRecovery.v1"
         and rec.get("baseline_summary_sha256")==sha(baseline_path)
         and rec.get("teacher_admission") is False and rec.get("baseline_untouched") is True,
         "INVENTORY_BASELINE_RECOVERY")
    rights_verified=rights_zip is not None
    if rights_verified:
        with zipfile.ZipFile(rights_zip) as z:
            index_raw=z.read("SOURCE_RIGHTS_INDEX.json")
            index=json.loads(index_raw)
            approved=json.loads(z.read("APPROVED_SOURCES.json"))
            decision=json.loads(z.read("CURATOR_DECISION.json"))
            rights={x["record_id"]:x for x in index["rows"]}
            need(len(index["rows"])==len(rights)==len(approved)==97
                 and set(rights)=={x["source_id"] for x in manifest}
                 and decision.get("approved_sources_sha256")==digest(approved)
                 and decision.get("policy")=="CURATOR_REVIEWED_TRAINING_ONLY_V1"
                 and decision.get("commercial_training_approved") is True
                 and decision.get("explicit_noai_excluded") is True,"INVENTORY_RIGHTS_DOMAIN")
            for x in rights.values():
                sid=x["source_id"]
                need(sid=="src_"+x["source_asset_sha256"]
                     and x["state"]=="CURATOR_TRAINING_RIGHTS_APPROVED" and not x["known_conflicts"],
                     "INVENTORY_RIGHTS_SOURCE")
                raw=z.read("receipts/"+sid+"/license.json"); row=json.loads(raw)
                need(sha256(raw).hexdigest()==x["license_receipt_sha256"]
                     and row.get("source_id")==sid
                     and row.get("source_asset_sha256")==x["source_asset_sha256"]==approved[sid]
                     and row.get("curator_decision_sha256")==digest(decision)
                     and row.get("approved_sources_sha256")==digest(approved)
                     and row.get("decision")=="APPROVED_SOURCE_VERIFICATION"
                     and row.get("license_decision")=="COMMERCIAL_TRAINING_APPROVED"
                     and row.get("noai_review")=="NO_EXPLICIT_NOAI_CONFIRMED"
                     and row.get("motion_library_distribution_authorized") is False
                     and row.get("technical_teacher_admission") is False,"INVENTORY_RIGHTS_RECEIPT")
    else:
        # Numeric inspection only: native identities are pinned by the plan.
        # Do not manufacture license receipts or claim a new rights review.
        need(numeric_native_root is not None,"INVENTORY_NUMERIC_NATIVE_ROOT_REQUIRED")
        root=Path(numeric_native_root).resolve()
        rights={};index_raw=None
        for item in manifest:
            folder=root/item["scope"]
            path=folder/"RECEIPT.json"
            need(folder.resolve().is_relative_to(root) and not folder.is_symlink()
                 and not path.is_symlink() and sha(path)==item["native_receipt_sha256"],
                 "INVENTORY_NUMERIC_NATIVE_DRIFT")
            r=json.loads(path.read_text())
            h=r["source_sha256"];key=item["source_id"]
            need(isinstance(h,str) and len(h)==64 and all(c in "0123456789abcdef" for c in h)
                 and r.get("record_id")==key and r.get("variant")==item["expected_variant"]
                 and r.get("teacher_admission") is False and r.get("model_batch_bound") is False,
                 "INVENTORY_NUMERIC_NATIVE_IDENTITY")
            entry=dict(source_id="src_"+h,source_asset_sha256=h,license_receipt_sha256=None)
            need(rights.setdefault(key,entry)==entry,"INVENTORY_NUMERIC_SOURCE_DRIFT")
    recovered={(x["scope"],x["family"]):x for x in rec["rows"]}
    old={x["scope"]:x for x in base["rows"]}
    need(len(base["rows"])==len(old)==98 and set(old)==set(scopes)
         and len(rec["rows"])==len(recovered)==10,"INVENTORY_ROW_DOMAIN")
    rows=[];used=set()
    for scope,x in sorted(old.items()):
        item=scopes[scope]; a=rights[x["source_id"]]
        need(x["source_id"]==item["source_id"] and set(x["families"])==set(FAMILIES),
             "INVENTORY_SOURCE_IDENTITY")
        families={}
        for f,v in x["families"].items():
            key=(scope,f)
            if v["state"]=="HOLD":
                q=recovered[key]
                need(q["baseline_reason"]==v["reason"] and q["state"]=="NUMERIC_CANDIDATE",
                     "INVENTORY_RECOVERY_REASON")
                used.add(key);families[f]=dict(origin="recovery",state=q["state"],report_sha256=q["report_sha256"])
            else:
                need(key not in recovered and (v["state"]=="NUMERIC_CANDIDATE"
                     or (f=="rig" and v["state"]=="NOT_APPLICABLE_NO_NATIVE_SKIN_PALETTE")),
                     "INVENTORY_BASELINE_STATE")
                families[f]=dict(origin="baseline",state=v["state"],report_sha256=v.get("report_sha256"))
        rows.append(dict(scope=scope,record_id=x["source_id"],source_id=a["source_id"],
            source_asset_sha256=a["source_asset_sha256"],license_receipt_sha256=a["license_receipt_sha256"],
            native_receipt_sha256=item["native_receipt_sha256"],families=families))
    need(used==set(recovered),"INVENTORY_UNUSED_RECOVERY")
    return dict(schema=SCHEMA,baseline_summary_sha256=sha(baseline_path),
        recovery_summary_sha256=sha(recovery_path),plan_sha256=sha(plan_path),
        rights_index_sha256=sha256(index_raw).hexdigest() if rights_verified else None,
        rights_receipts_verified=rights_verified,expected_sources=97,expected_scopes=98,
        teacher_admission=False,model_batch_bound=False,split_assigned=False,
        all_archive_bytes_verified=False,rows=rows)

def _frame_digest(report):
    a=np.asarray(report["frame"]["canonical_from_reference_yup"],np.float64)
    need(a.shape==(4,4) and np.isfinite(a).all(),"INVENTORY_FRAME_DOMAIN")
    return sha256(json.dumps(a.tolist(),separators=(",",":"),allow_nan=False).encode()).hexdigest()

def verify_family_v1(inventory,row,family,baseline_root,recovery_root):
    e=row["families"][family]; origin=e["origin"]
    need(origin in ("baseline","recovery") and family in FAMILIES,"INVENTORY_FAMILY")
    root=Path(baseline_root if origin=="baseline" else recovery_root).resolve()
    folder=root/family/row["scope"]
    need(folder.resolve().is_relative_to(root) and not folder.is_symlink(),"INVENTORY_PATH")
    receipt_path=folder/("FACTORY_RECEIPT.json" if origin=="baseline" else "RECOVERY_RECEIPT.json")
    need(receipt_path.is_file() and not receipt_path.is_symlink(),"INVENTORY_RECEIPT_MISSING")
    receipt=json.loads(receipt_path.read_text()); identity=receipt["identity"]
    need(receipt.get("teacher_admission") is False
         and identity.get("native_receipt_sha256")==row["native_receipt_sha256"],"INVENTORY_RECEIPT_IDENTITY")
    if origin=="recovery":
        need(identity.get("baseline_summary_sha256")==inventory["baseline_summary_sha256"]
             and identity.get("scope")==row["scope"] and identity.get("family")==family,
             "INVENTORY_RECOVERY_RECEIPT")
    else:
        need(receipt.get("family")==family and receipt.get("state")==e["state"]
             and identity.get("source_asset_sha256")==row["source_asset_sha256"],
             "INVENTORY_BASELINE_RECEIPT")
    expected={"REPORT.json"}
    if e["state"]=="NUMERIC_CANDIDATE" and family!="frame":
        expected.add("NATIVE_RIG_TARGETS.npz" if family=="rig" else "NATIVE_SURFACE_TARGETS.npz")
    files=receipt["files"]
    need(set(files)==expected and (e["report_sha256"] is None or files["REPORT.json"]==e["report_sha256"])
         and all(not (folder/n).is_symlink() and sha(folder/n)==h for n,h in files.items()),
         "INVENTORY_ARCHIVE_HASH")
    report=json.loads((folder/"REPORT.json").read_text())
    need(report.get("source_asset_sha256")==row["source_asset_sha256"]
         and report.get("native_receipt_sha256")==row["native_receipt_sha256"]
         and report.get("teacher_admission") is False and report.get("model_batch_bound") is False,
         "INVENTORY_REPORT_IDENTITY")
    archive_name=next((n for n in expected if n.endswith(".npz")),None)
    if archive_name:
        need(report.get("targets_sha256")==files[archive_name],"INVENTORY_TARGET_HASH")
    return report, (load(folder/archive_name) if archive_name else None),sha(receipt_path)

def rig_abi_preflight_v1(arrays,*,max_pointer_entities,max_sequence_length,skin_tokens_per_joint,coord_min,coord_max):
    """Mirror the current scaffold's numeric domain without granting role or model authority."""
    nodes=arrays["native_node_ids"];n=len(nodes);p=arrays["parent_joint_index"]
    xyz=arrays["joint_xyz"].astype(np.float64);f=arrays["joint_rotation_candidate"].astype(np.float64)
    valid=arrays["joint_rotation_numeric_valid"];mask=arrays["joint_role_teacher_mask"]
    need(nodes.shape==(n,) and nodes.dtype.kind in "iu" and (nodes>=0).all()
         and len(np.unique(nodes))==n and p.shape==(n,) and p.dtype.kind=="i"
         and xyz.shape==(n,3) and np.isfinite(xyz).all()
         and f.shape==(n,6) and np.isfinite(f).all()
         and valid.dtype==np.bool_ and valid.shape==(n,)
         and mask.dtype==np.bool_ and mask.shape==(n,) and not mask.any(),"INVENTORY_RIG_ARRAY_DOMAIN")
    reasons=[]
    seq=8+n*(2+skin_tokens_per_joint)
    if n<2:reasons.append("JOINT_COUNT")
    if n>max_pointer_entities:reasons.append("POINTER_CAPACITY")
    if seq>max_sequence_length:reasons.append("SEQUENCE_CAPACITY")
    if n==0 or p[0]!=-1 or any(not 0<=j<i for i,j in enumerate(p[1:],1)):reasons.append("SINGLE_ROOT_PARENT_DOMAIN")
    if ((xyz<coord_min)|(xyz>coord_max)).any():reasons.append("COORDINATE_DOMAIN")
    a,b=f[:,:3],f[:,3:]
    if not (valid.all() and np.allclose(np.linalg.norm(a,axis=1),1,atol=2e-6,rtol=0)
            and np.allclose(np.linalg.norm(b,axis=1),1,atol=2e-6,rtol=0)
            and np.allclose((a*b).sum(1),0,atol=2e-6,rtol=0)):reasons.append("ROTATION_DOMAIN")
    return dict(state="NUMERIC_ABI_CANDIDATE" if not reasons else "HOLD",reasons=reasons,
        joints=n,required_sequence=seq,roots=int((p==-1).sum()),
        outside_coordinates=int(((xyz<coord_min)|(xyz>coord_max)).any(1).sum()),
        invalid_frames=int((~valid).sum()),role_supervision_admitted=False,teacher_admission=False)

def inspect_actor_v1(inventory,row,baseline_root,recovery_root,*,axis_policy):
    result=dict(scope=row["scope"],families={},teacher_admission=False)
    reports={};arrays={}
    for f in FAMILIES:
        try:
            report,a,receipt_hash=verify_family_v1(inventory,row,f,baseline_root,recovery_root)
            reports[f]=report;arrays[f]=a
            result["families"][f]=dict(state="ARCHIVE_BYTES_VERIFIED",receipt_sha256=receipt_hash)
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            result["families"][f]=dict(state="HOLD",reason=str(exc))
    if "frame" in reports:
        try:
            frame=_frame_digest(reports["frame"])
            need(frame==reports["frame"]["canonical_frame_sha256"],"INVENTORY_FRAME_DIGEST")
            result["canonical_frame_sha256"]=frame
        except (ValueError,KeyError,TypeError) as exc:
            result["families"]["frame"]=dict(state="HOLD",reason=str(exc))
    for f in ("rig","surface"):
        if arrays.get(f) is not None:
            try:
                need(_frame_digest(reports[f])==result.get("canonical_frame_sha256"),"INVENTORY_CROSS_FAMILY_FRAME")
                if f=="rig":result["axis_numeric_preflight"]=rig_abi_preflight_v1(arrays[f],**axis_policy)
                else:
                    a=arrays[f];known=a["slr_numeric_known"];mask=a["trainer_mask"]
                    need(known.dtype==np.bool_ and mask.dtype==np.bool_ and known.shape==mask.shape
                         and not mask.any(),"INVENTORY_SURFACE_AUTHORITY")
                    result["slr_numeric_samples"]=int(known.sum())
                    result["surface_samples"]=len(known)
                    skin=reports[f]["skin_state"]
                    result["mira_numeric_state"]=skin
                    if "native_vertex_skin_numeric_known" in a:
                        support=a["native_vertex_skin_numeric_known"]
                        result["mira_supported_vertices"]=int(support.sum())
                        result["mira_total_vertices"]=len(support)
                        result["mira_palette_matches_rig"]=bool(arrays.get("rig") is not None and
                            set(map(int,a["native_palette_nodes"]))==set(map(int,arrays["rig"]["native_node_ids"])))
            except (ValueError,KeyError,TypeError,IndexError) as exc:
                result["families"][f]=dict(state="HOLD",reason=str(exc))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","baseline-root","recovery-root","rights-zip","output"):
        p.add_argument("--"+name,required=True)
    p.add_argument("--axis-policy",help="Explicit actual model scaffold policy JSON; required for byte preflight.")
    a=p.parse_args()
    inv=build_inventory_v1(a.plan,Path(a.baseline_root)/"SUMMARY.json",Path(a.recovery_root)/"SUMMARY.json",a.rights_zip)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);_atomic_json(out/"INVENTORY.json",inv)
    if a.axis_policy:
        policy=json.loads(Path(a.axis_policy).read_text())
        results=[]
        for row in inv["rows"]:
            results.append(inspect_actor_v1(inv,row,a.baseline_root,a.recovery_root,axis_policy=policy))
            _atomic_json(out/"PREFLIGHT.json",dict(schema=SCHEMA,axis_policy=policy,rows=results,
                processed=len(results),teacher_admission=False,model_batch_bound=False))
            print(row["scope"],results[-1]["families"],flush=True)
if __name__=="__main__":
    main()
