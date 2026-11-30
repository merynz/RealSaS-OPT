"""Publish an address-preserving numeric review overlay, never training admission."""
from __future__ import annotations
import argparse,json
from collections import Counter
from pathlib import Path
from .native_teacher_replay_v3 import need,sha
from .first97_scope_factory_v1 import _atomic_json
from .first97_qualification_worklist_v1 import SCHEMA as WORKLIST_SCHEMA

SCHEMA="BUSTED.First97NativeQualificationUnion.v1"
FIX_COMMIT="2da8dd0029975e387dbe12bbe62ff62f4376a365"

def no_authority(r):
    need(r.get("teacher_admission") is False and r.get("model_batch_bound") is False,
         "NATIVE_QUALIFICATION_AUTHORITY")

def merge_v1(prior,fixes,*,verify_derivative):
    no_authority(prior)
    rows=prior["rows"];old={r["scope"]:r for r in rows}
    need(prior["schema"]==WORKLIST_SCHEMA and len(rows)==len(old)==98
         and prior["visited_actors"]==98 and prior["training_started"] is False,
         "NATIVE_QUALIFICATION_ROSTER")
    pending={r["scope"] for r in rows if r["state"] in ("NATIVE_REPLAY_HOLD","SURFACE_ABI_HOLD")}
    need(len(pending)==5 and all(r["state"] in ("REVIEW_REQUIRED","NATIVE_REPLAY_HOLD","SURFACE_ABI_HOLD") for r in rows),
         "NATIVE_QUALIFICATION_PRIOR_HOLDS")
    by={r["scope"]:r for r in fixes}
    need(len(by)==len(fixes) and set(by)==pending,"NATIVE_QUALIFICATION_FIX_COVERAGE")
    result=[]
    for scope,r in old.items():
        if scope not in pending:
            need(r["independent_native_replay"]["numeric_replay_pass"] is True,
                 "NATIVE_QUALIFICATION_PRIOR_REPLAY")
            result.append(r);continue
        fixed=by[scope];no_authority(fixed);replay=fixed["replay"];no_authority(replay)
        need(replay["numeric_replay_pass"] is True and
             replay["native_receipt_sha256"]==r["native_receipt_sha256"] and
             replay["source_asset_sha256"]==r["source_asset_sha256"],
             "NATIVE_QUALIFICATION_REPLAY_IDENTITY")
        old_replay=r["independent_native_replay"]
        for key in ("rig_report_sha256","surface_report_sha256"):
            if key in old_replay:
                need(replay[key]==old_replay[key],"NATIVE_QUALIFICATION_REPLAY_REPORT_DRIFT")
        out={**r,"independent_native_replay":replay,"state":"REVIEW_REQUIRED",
             "prior_numeric_state":r["state"],"derived_evidence":{}}
        if r["families"]["surface"]["skin_state"]=="DENSE_SKIN_RESOURCE_HOLD":
            d=fixed["sparse_skin"];no_authority(d)
            need(replay["skin_storage"]=="SPARSE_NATIVE_NUMERIC_REPLAY"
                 and d["supported_vertices"]==replay["supported_vertices"]
                 and d["supported_samples"]==replay["supported_samples"]
                 and d["max_sample_weight_error"]==replay["max_skin_error"],
                 "NATIVE_QUALIFICATION_SPARSE_REPLAY")
            out["derived_evidence"]["sparse_skin"]=verify_derivative(scope,"sparse_skin",d,replay)
        if r["state"]=="SURFACE_ABI_HOLD":
            d=fixed["surface_view"];no_authority(d)
            need(d["surface_abi"]["geometry_witness_state"]=="NUMERIC_ABI_CANDIDATE"
                 and d["complete_surface_authority"] is False and
                 d["source_faces"]==replay["faces"] and
                 d["retained_faces"]+len(d["excluded_native_face_ids"])==d["source_faces"]
                 and d["retained_samples"]+d["excluded_samples"]==replay["samples"],
                 "NATIVE_QUALIFICATION_SURFACE_VIEW")
            out["derived_evidence"]["surface_view"]=verify_derivative(scope,"surface_view",d,replay)
        # The original ABI and storage state are historical evidence, not
        # rewritten. A derived view or CSR is not a qualified model input.
        result.append(out)
    return result

def run(prior_path,fix_root,out):
    prior_path,fix_root,out=map(lambda p:Path(p).resolve(),(prior_path,fix_root,out))
    need(out!=prior_path and not out.is_relative_to(fix_root),"NATIVE_QUALIFICATION_OUTPUT_OVERLAP")
    prior=json.loads(prior_path.read_text());summary=fix_root/"SUMMARY.json"
    fixes=json.loads(summary.read_text())
    hashes={}
    for r in fixes:
        scope=r["scope"]
        need(Path(scope).name==scope and scope not in (".",".."),"NATIVE_QUALIFICATION_SCOPE")
        p=fix_root/scope/"RESULT.json"
        need(p.resolve().is_relative_to(fix_root) and json.loads(p.read_text())==r,
             "NATIVE_QUALIFICATION_RESULT_DRIFT")
        hashes[scope]=sha(p)
    def verify(scope,kind,d,replay):
        folder=fix_root/scope/kind;report=folder/"REPORT.json"
        name={"sparse_skin":"NATIVE_SPARSE_SKIN.npz","surface_view":"SURFACE_WITNESS_VIEW.npz"}[kind]
        archive=folder/name
        need(folder.resolve().is_relative_to(fix_root) and json.loads(report.read_text())==d
             and sha(archive)==d["targets_sha256"]
             and d["native_receipt_sha256"]==replay["native_receipt_sha256"]
             and d["source_asset_sha256"]==replay["source_asset_sha256"]
             and d["surface_report_sha256"]==replay["surface_report_sha256"],
             "NATIVE_QUALIFICATION_DERIVATIVE_DRIFT")
        return dict(report_path=str(report),report_sha256=sha(report),archive_path=str(archive),
                    archive_sha256=d["targets_sha256"],numeric_candidate_only=True)
    rows=merge_v1(prior,fixes,verify_derivative=verify)
    result=dict(schema=SCHEMA,prior_worklist_sha256=sha(prior_path),targeted_summary_sha256=sha(summary),
        expected_fix_commit=FIX_COMMIT,targeted_result_sha256=hashes,
        expected_actors=98,visited_actors=len(rows),states=dict(Counter(r["state"] for r in rows)),
        native_replay_pass=sum(r["independent_native_replay"]["numeric_replay_pass"] is True for r in rows),
        axis_states=dict(Counter(r["axis_numeric_state"] for r in rows)),axis_policy=prior["axis_policy"],
        teacher_admission=False,model_batch_bound=False,training_started=False,rows=rows)
    _atomic_json(out,result);return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("prior","fix-root","out"):p.add_argument("--"+n,required=True)
    a=p.parse_args()
    r=run(a.prior,a.fix_root,a.out)
    print(json.dumps({k:v for k,v in r.items() if k not in ("rows","targeted_result_sha256")},indent=2))
