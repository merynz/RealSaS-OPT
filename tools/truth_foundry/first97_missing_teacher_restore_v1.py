"""Restore only missing numeric family receipts from the pinned native inputs.

Separate output root and immutable original inventory; regenerated candidates
are new evidence, never counterfeit historical report bytes or admission.
"""
from __future__ import annotations
import argparse,json,tempfile,os
from collections import Counter
from pathlib import Path
from .first97_component_census_v1 import plan_manifest_v1
from .first97_scope_factory_v1 import _native_identity,_atomic_json
from .first97_native_teacher_factory_v1 import (
    taxonomy_v1,_frame,_rig_presence,_verify_inputs,OPERATORS,SCHEMA as FACTORY_SCHEMA)
from .first97_admission_inventory_v1 import verify_family_v1,SCHEMA as INVENTORY_SCHEMA
from .native_rig_teacher_materialization_v1 import materialize_native_rig_targets_v1
from .native_surface_teacher_materialization_v1 import materialize_native_surface_targets_v1
from .native_surface_scope_v4 import need,sha

SCHEMA="BUSTED.First97MissingTeacherRestore.v1"
FAMILIES=("frame","rig","surface")
INPUTS={
    "frame":("NATIVE_GEOMETRY.npz","CAMERAS.json"),
    "rig":("NATIVE_GEOMETRY.npz","NATIVE_SKIN.npz","ADDRESS_TABLE.json","CAMERAS.json","MECHANICAL_RECIPE.json","SOURCE_SCENE.json"),
    "surface":("NATIVE_GEOMETRY.npz","NATIVE_SKIN.npz","ADDRESS_TABLE.json","CAMERAS.json","MANUAL_FACE_POLICY.npz","SURFACE_FIELD.npz"),
}

def select_missing_v1(inventory,worklist):
    need(inventory.get("schema")==INVENTORY_SCHEMA and inventory.get("teacher_admission") is False
         and worklist.get("teacher_admission") is False
         and worklist.get("visited_actors")==98,"RESTORE_INPUT_AUTHORITY")
    i={r["scope"]:r for r in inventory["rows"]}
    w={r["scope"]:r for r in worklist["rows"]}
    need(len(i)==len(w)==len(inventory["rows"])==len(worklist["rows"])==98
         and set(i)==set(w),"RESTORE_ROSTER")
    selected=[]
    for scope in sorted(i):
        a,b=i[scope],w[scope]
        need(a["native_receipt_sha256"]==b.get("native_receipt_sha256")
             and a["source_asset_sha256"]==b.get("source_asset_sha256"),"RESTORE_ACTOR_IDENTITY")
        for family in FAMILIES:
            e=b["families"][family]
            if e.get("state")=="HOLD" and e.get("reason")=="INVENTORY_RECEIPT_MISSING":
                need(a["families"][family]["origin"]=="baseline","RESTORE_UNSUPPORTED_ORIGIN")
                selected.append((a,family))
    return selected

def restore_v1(plan_path,inventory_path,worklist_path,native_root,baseline,recovery,out):
    need(os.environ.get("GITHUB_ACTIONS")!="true","RESTORE_PRIVATE_WORKER_ONLY")
    plan_path,inventory_path,worklist_path,native,base,rec,out=map(
        lambda p:Path(p).resolve(),(plan_path,inventory_path,worklist_path,native_root,baseline,recovery,out))
    need(all(not out.is_relative_to(r) and not r.is_relative_to(out) for r in (native,base,rec,inventory_path.parent,worklist_path.parent)),
         "RESTORE_OUTPUT_OVERLAP")
    inv=json.loads(inventory_path.read_text());work=json.loads(worklist_path.read_text())
    ih,wh=sha(inventory_path),sha(worklist_path)
    need(work["inventory_sha256"]==ih and inv["plan_sha256"]==sha(plan_path)
         and inv["baseline_summary_sha256"]==sha(base/"SUMMARY.json")
         and inv["recovery_summary_sha256"]==sha(rec/"SUMMARY.json"),"RESTORE_INPUT_DRIFT")
    selected=select_missing_v1(inv,work)
    manifest={r["scope"]:r for r in plan_manifest_v1(json.loads(plan_path.read_text()))}
    tax,taxsha=taxonomy_v1()
    policy=dict(max_dense_skin_pairs=32_000_000,taxonomy_sha256=taxsha,
        operators={n:sha(Path(__file__).with_name(n)) for n in (*OPERATORS,Path(__file__).name)},
        original_inventory_sha256=ih,original_worklist_sha256=wh)
    out.mkdir(parents=True,exist_ok=True);rows=[]
    def publish():
        result=dict(schema=SCHEMA,inventory_sha256=ih,worklist_sha256=wh,policy=policy,
            expected_families=len(selected),processed_families=len(rows),
            states=dict(Counter(r["state"] for r in rows)),rows=rows,
            teacher_admission=False,model_batch_bound=False)
        _atomic_json(out/"SUMMARY.json",result)
        return result
    for idx,(actor,family) in enumerate(selected,1):
        scope=actor["scope"]; entry=actor["families"][family]
        r=dict(scope=scope,family=family,original_report_sha256=entry["report_sha256"])
        print(f"RESTORE_START {idx}/{len(selected)} {scope} {family}",flush=True)
        try:
            try:
                verify_family_v1(inv,actor,family,base,rec)
            except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
                need(str(exc)=="INVENTORY_RECEIPT_MISSING","RESTORE_ORIGINAL_CHANGED:"+str(exc))
            else:
                r["state"]="ORIGINAL_AVAILABLE";rows.append(r);publish();continue
            folder=native/scope
            _native_identity(manifest[scope],folder)
            receipt=json.loads((folder/"RECEIPT.json").read_text())
            need(sha(folder/"RECEIPT.json")==actor["native_receipt_sha256"]
                 and receipt["source_sha256"]==actor["source_asset_sha256"],"RESTORE_NATIVE_IDENTITY")
            target=out/family/scope;target.parent.mkdir(parents=True,exist_ok=True)
            need(not target.is_symlink(),"RESTORE_TARGET_SYMLINK")
            identity=dict(native_receipt_sha256=actor["native_receipt_sha256"],
                source_asset_sha256=actor["source_asset_sha256"],policy=policy)
            if not target.exists():
                _verify_inputs(folder,receipt,INPUTS[family])
                with tempfile.TemporaryDirectory(prefix=".restore-",dir=target.parent) as tmp:
                    stage=Path(tmp)/"result";state="NUMERIC_CANDIDATE"
                    if family=="frame":
                        stage.mkdir();_atomic_json(stage/"REPORT.json",_frame(folder,receipt))
                    elif family=="rig" and not _rig_presence(folder):
                        state="NOT_APPLICABLE_NO_NATIVE_SKIN_PALETTE";stage.mkdir()
                        _atomic_json(stage/"REPORT.json",dict(reason=state,source_asset_sha256=actor["source_asset_sha256"],
                            native_receipt_sha256=actor["native_receipt_sha256"],teacher_admission=False,model_batch_bound=False))
                    elif family=="rig":
                        materialize_native_rig_targets_v1(folder,stage,role_names=tax["ROLE_NAMES_V2"],role_parents=tax["ROLE_PARENTS_V2"])
                    else:
                        materialize_native_surface_targets_v1(folder,stage,max_dense_skin_pairs=policy["max_dense_skin_pairs"])
                    need(state==entry["state"],"RESTORE_CANDIDATE_STATE_DRIFT")
                    files={p.name:sha(p) for p in stage.iterdir() if p.is_file()}
                    _atomic_json(stage/"FACTORY_RECEIPT.json",dict(schema=FACTORY_SCHEMA,identity=identity,
                        family=family,state=state,files=files,teacher_admission=False))
                    stage.rename(target)
            saved=json.loads((target/"FACTORY_RECEIPT.json").read_text())
            need(saved["identity"]==identity,"RESTORE_EXISTING_PROVENANCE_DRIFT")
            h=saved["files"]["REPORT.json"]
            substitute={**actor,"families":{**actor["families"],family:{**entry,"report_sha256":h}}}
            _,_,rh=verify_family_v1(inv,substitute,family,out,rec)
            r.update(state="RESTORED_NUMERIC_CANDIDATE",report_sha256=h,receipt_sha256=rh,
                historical_report_byte_match=h==entry["report_sha256"])
        except (OSError,ValueError,KeyError,TypeError,IndexError,RuntimeError,MemoryError) as exc:
            r.update(state="HOLD",reason=str(exc))
        rows.append(r);publish();print(json.dumps(r,sort_keys=True),flush=True)
    return publish()


def requalify_restored_v1(*,inventory_path,worklist_path,union_path,native_root,baseline,recovery,restored_root,allowed_roots):
    """Reinspect only the restored actors. Prior PASS rows remain pinned evidence."""
    from .first97_qualification_worklist_v1 import inspect_v1,join_inventory_v1,SCHEMA as WORKLIST_SCHEMA
    from collections import defaultdict
    inv=json.loads(Path(inventory_path).read_text());prior=json.loads(Path(worklist_path).read_text())
    union=json.loads(Path(union_path).read_text())
    root=Path(restored_root).resolve()
    restore_path=root/"SUMMARY.json";restore=json.loads(restore_path.read_text())
    ih,wh,uh=map(sha,(inventory_path,worklist_path,union_path))
    need(restore["schema"]==SCHEMA and restore["inventory_sha256"]==ih and restore["worklist_sha256"]==wh
         and prior["inventory_sha256"]==ih and prior["union_manifest_sha256"]==uh
         and restore["teacher_admission"] is False and prior["teacher_admission"] is False,
         "RESTORE_REQUALIFY_LINEAGE")
    expected={(a["scope"],f) for a,f in select_missing_v1(inv,prior)}
    rr={(r["scope"],r["family"]):r for r in restore["rows"]}
    need(set(rr)==expected and len(rr)==len(restore["rows"])
         and restore["processed_families"]==len(expected),"RESTORE_REQUALIFY_COVERAGE")
    pairs=list(join_inventory_v1(union,inv))
    old={r["scope"]:r for r in prior["rows"]};targets={s for s,f in expected}
    by=defaultdict(dict)
    for (scope,family),r in rr.items():
        if r["state"]=="RESTORED_NUMERIC_CANDIDATE":
            saved=json.loads((root/family/scope/"FACTORY_RECEIPT.json").read_text())
            need(saved["identity"]["policy"]==restore["policy"] and
                 saved["files"]["REPORT.json"]==r["report_sha256"],"RESTORE_REQUALIFY_PROVENANCE")
            by[scope][family]=r
    rows=[];allowed=[Path(p).resolve() for p in allowed_roots]
    for u,i in pairs:
        scope=i["scope"]
        if scope not in targets:
            rows.append(old[scope]);continue
        print("REQUALIFY_RESTORED",scope,flush=True)
        try:
            row=inspect_v1(u,i,inv,baseline,recovery,allowed,native_root=native_root,
                axis_policy=prior["axis_policy"],restored_root=root,restored_families=by[scope])
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            row=dict(scope=scope,state="HOLD",reason=str(exc),teacher_admission=False)
        rows.append(row)
        _atomic_json(root/"REQUALIFIED_PROGRESS.json",dict(processed=len(rows),rows=rows,teacher_admission=False))
    final=dict(schema=WORKLIST_SCHEMA,union_manifest_sha256=uh,inventory_sha256=ih,
        prior_worklist_sha256=wh,restore_summary_sha256=sha(restore_path),axis_policy=prior["axis_policy"],
        expected_actors=98,visited_actors=len(rows),states=dict(Counter(r["state"] for r in rows)),
        teacher_admission=False,model_batch_bound=False,training_started=False,rows=rows)
    _atomic_json(root/"REQUALIFIED_WORKLIST.json",final)
    return final

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("plan","inventory","worklist","native-root","baseline","recovery","out"):
        p.add_argument("--"+n,required=True)
    p.add_argument("--union")
    p.add_argument("--allowed-root",action="append",default=[])
    a=p.parse_args()
    result=restore_v1(a.plan,a.inventory,a.worklist,a.native_root,a.baseline,a.recovery,a.out)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))
    if a.union:
        need(bool(a.allowed_root),"RESTORE_REQUALIFY_ALLOWED_ROOTS")
        final=requalify_restored_v1(inventory_path=a.inventory,worklist_path=a.worklist,union_path=a.union,
            native_root=a.native_root,baseline=a.baseline,recovery=a.recovery,restored_root=a.out,allowed_roots=a.allowed_root)
        print("REQUALIFIED",json.dumps(final["states"],sort_keys=True),flush=True)
