"""Targeted First97 native teacher HOLD recovery, preserving baseline outputs.

Caller supplies the exact baseline summary and pinned source plan. Never
promote candidates to admission and never rewrite baseline family folders.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from collections import Counter
from .first97_component_census_v1 import plan_manifest_v1
from .first97_scope_factory_v1 import _native_identity,_atomic_json
from .first97_native_teacher_factory_v1 import taxonomy_v1
from .native_rig_teacher_materialization_v1 import materialize_native_rig_targets_v1
from .native_surface_teacher_materialization_v1 import materialize_native_surface_targets_v1
from .native_surface_scope_v4 import sha,need

SCHEMA="BUSTED.First97NativeTeacherHoldRecovery.v1"
ALLOWED={"rig":{"NATIVE_RIG_ANCHOR_REVIEW","int() argument must be a string, a bytes-like object or a real number, not 'NoneType'"},
         "surface":{"NATIVE_REPLAY_MIXED_POLICY"}}

def run_v1(plan,native_root,baseline_root,output_root):
    import os,tempfile
    need(os.environ.get("GITHUB_ACTIONS")!="true","RECOVERY_PRIVATE_WORKER_ONLY")
    native,base,out=map(lambda p:Path(p).resolve(),(native_root,baseline_root,output_root))
    need(all(not a.is_relative_to(b) and not b.is_relative_to(a)
             for a,b in ((native,base),(native,out),(base,out))),"RECOVERY_ROOT_OVERLAP")
    summary_path=base/"SUMMARY.json";summary=json.loads(summary_path.read_text())
    rows=plan_manifest_v1(plan);manifest={r["scope"]:r for r in rows}
    need(len(rows)==len(manifest)==98 and len({r["source_id"] for r in rows})==97
         and all(r.get("native_receipt_sha256") for r in rows)
         and summary.get("schema")=="BUSTED.First97NativeTeacherFactory.v1"
         and summary.get("processed_scopes")==98 and summary.get("teacher_admission") is False,
         "RECOVERY_BASELINE_POPULATION")
    old_rows={r["scope"]:r for r in summary["rows"]}
    need(len(summary["rows"])==len(old_rows)==98 and set(old_rows)==set(manifest)
         and all(r["source_id"]==manifest[k]["source_id"] and set(r["families"])=={"frame","rig","surface"}
                 for k,r in old_rows.items()),"RECOVERY_BASELINE_IDENTITY")
    work=[]
    for scope,row in old_rows.items():
        for family,entry in row["families"].items():
            if entry["state"]=="HOLD" and entry.get("reason") in ALLOWED.get(family,set()):
                work.append((scope,family,entry["reason"]))
    need(len(work)==10 and Counter(f for _,f,_ in work)=={"rig":6,"surface":4},
         "RECOVERY_EXPECTED_HOLD_POPULATION")
    out.mkdir(parents=True,exist_ok=True)
    tax,taxsha=taxonomy_v1()
    provenance=dict(schema=SCHEMA,baseline_summary_sha256=sha(summary_path),
        taxonomy_sha256=taxsha,operators={n:sha(Path(__file__).with_name(n)) for n in (
            "first97_native_teacher_hold_recovery_v1.py","native_rig_teacher_materialization_v1.py",
            "native_teacher_replay_v3.py","native_surface_teacher_materialization_v1.py")})
    result=[]
    def publish():
        report={**provenance,"expected_recoveries":10,"processed":len(result),
            "states":dict(Counter(r["state"] for r in result)),"rows":result,
            "baseline_untouched":True,"teacher_admission":False,"model_batch_bound":False}
        _atomic_json(out/"SUMMARY.json",report);return report
    for scope,family,reason in sorted(work):
        row=dict(scope=scope,family=family,baseline_reason=reason)
        folder=native/scope;target=out/family/scope
        try:
            digest,_=_native_identity(manifest[scope],folder)
            identity={**provenance,"native_receipt_sha256":digest,"scope":scope,"family":family}
            target.parent.mkdir(parents=True,exist_ok=True)
            need(not target.is_symlink(),"RECOVERY_TARGET_SYMLINK")
            if target.exists():
                receipt=json.loads((target/"RECOVERY_RECEIPT.json").read_text())
                need(receipt.get("identity")==identity and receipt.get("teacher_admission") is False,
                     "RECOVERY_OUTPUT_IDENTITY")
                files=receipt["files"]
                expected={"REPORT.json","NATIVE_RIG_TARGETS.npz" if family=="rig" else "NATIVE_SURFACE_TARGETS.npz"}
                need(set(files)==expected and all(not (target/n).is_symlink() and sha(target/n)==h for n,h in files.items()),
                     "RECOVERY_OUTPUT_DRIFT")
            else:
                with tempfile.TemporaryDirectory(prefix=".recovery-",dir=target.parent) as tmp:
                    stage=Path(tmp)/"result"
                    if family=="rig":
                        report=materialize_native_rig_targets_v1(folder,stage,
                            role_names=tax["ROLE_NAMES_V2"],role_parents=tax["ROLE_PARENTS_V2"])
                    else:
                        report=materialize_native_surface_targets_v1(folder,stage)
                    need(report.get("native_receipt_sha256")==digest
                         and report.get("teacher_admission") is False and report.get("model_batch_bound") is False,
                         "RECOVERY_AUTHORITY")
                    files={p.name:sha(p) for p in stage.iterdir() if p.is_file()}
                    _atomic_json(stage/"RECOVERY_RECEIPT.json",dict(identity=identity,files=files,teacher_admission=False))
                    stage.rename(target)
            row.update(state="NUMERIC_CANDIDATE",report_sha256=files["REPORT.json"])
        except (OSError,ValueError,KeyError,TypeError,IndexError,MemoryError,RuntimeError) as exc:
            row.update(state="HOLD",reason=str(exc))
        result.append(row);publish();print(json.dumps(row,sort_keys=True),flush=True)
    return publish()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",required=True);p.add_argument("--native-root",required=True)
    p.add_argument("--baseline-root",required=True);p.add_argument("--output",required=True)
    a=p.parse_args()
    run_v1(json.loads(Path(a.plan).read_text()),a.native_root,a.baseline_root,a.output)
if __name__=="__main__":
    main()
