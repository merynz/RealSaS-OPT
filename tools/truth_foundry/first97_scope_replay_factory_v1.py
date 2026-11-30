"""Independent post-factory replay, with exact plan and resumable receipts.

Candidate factory output is immutable. A numeric PASS is not teacher
admission, signed-field proof, scope authority or product qualification.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .first97_component_census_v1 import plan_manifest_v1
from .first97_scope_factory_v1 import _native_identity,_atomic_json,_json_digest
from .native_scope_udf_replay_v1 import replay_archive_v1
from .native_surface_scope_v4 import sha,need

SCHEMA="BUSTED.First97ScopeReplayFactory.v1"
REPLAY_FILES=("FRAME_REVIEW.json","fields/REPORT.json","fields/SCOPED_FIELD_TARGETS.npz")


def run_v1(plan,native_root,factory_root,output_root,*,pair_budget=32768,
           max_triangle_pairs=200000000,replay=replay_archive_v1):
    manifest=plan_manifest_v1(plan)
    need(len(manifest)==98 and len({r["scope"] for r in manifest})==98
        and len({r["source_id"] for r in manifest})==97,"SCOPE_REPLAY_EXACT_POPULATION")
    native,factory,out=map(lambda p:Path(p).resolve(),(native_root,factory_root,output_root))
    need(all(not a.is_relative_to(b) and not b.is_relative_to(a)
             for a,b in ((native,factory),(native,out),(factory,out))),
         "SCOPE_REPLAY_ROOT_OVERLAP")
    need(type(pair_budget) is int and pair_budget>0 and
         type(max_triangle_pairs) is int and max_triangle_pairs>0,"SCOPE_REPLAY_BUDGET")
    policy=dict(pair_budget=pair_budget,max_triangle_pairs=max_triangle_pairs)
    operators={n:sha(Path(__file__).with_name(n)) for n in
        ("first97_scope_replay_factory_v1.py","native_scope_udf_replay_v1.py",
         "native_field_audit_v3.py","native_surface_scope_v4.py")}
    out.mkdir(parents=True,exist_ok=True);rows=[]
    def summary():
        passed=[r for r in rows if r["state"]=="NUMERIC_REPLAY_PASS"]
        complete={r["scope"] for r in passed}
        sources={r["source_id"] for r in manifest if all(
            m["scope"] in complete for m in manifest if m["source_id"]==r["source_id"])}
        return dict(schema=SCHEMA,plan_sha256=_json_digest(plan),policy=policy,
            expected_sources=97,expected_scopes=98,visited_scopes=len(rows),
            replayed_sources=len(sources),replayed_scopes=len(passed),
            verified_query_pairs=sum(r["verified_query_pairs"] for r in passed),
            teacher_admission=False,signed_field_admission=False,
            model_batch_bound=False,rows=rows)
    for item in manifest:
        scope=item["scope"];a=native/scope;f=factory/scope;target=out/(scope+".json")
        row=dict(source_id=item["source_id"],scope=scope)
        try:
            need(a.resolve().is_relative_to(native) and f.resolve().is_relative_to(factory)
                and not f.is_symlink() and not target.is_symlink(),"SCOPE_REPLAY_PATH")
            digest,inputs=_native_identity(item,a)
            receipt_path=f/"FACTORY_RECEIPT.json"
            need(receipt_path.is_file() and not receipt_path.is_symlink(),"SCOPE_REPLAY_FACTORY_MISSING")
            receipt=json.loads(receipt_path.read_text())
            need(receipt.get("schema")=="BUSTED.First97ScopeFactory.v1"
                and receipt.get("source_id")==item["source_id"] and receipt.get("scope")==scope
                and receipt.get("native_receipt_sha256")==digest
                and receipt.get("input_sha256")==inputs
                and receipt.get("teacher_admission") is False
                and receipt.get("model_batch_bound") is False,"SCOPE_REPLAY_FACTORY_IDENTITY")
            for name in REPLAY_FILES:
                path=f/name
                need(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(f)
                    and sha(path)==receipt["files"].get(name),"SCOPE_REPLAY_FACTORY_DRIFT:"+name)
            identity=dict(native_receipt_sha256=digest,factory_receipt_sha256=sha(receipt_path),
                operator_sha256=_json_digest(operators),policy=policy,source_id=item["source_id"],scope=scope)
            # A failed/partial replay is re-evaluated on the next run.
            # A changed operator or archive requires new evidence, not reuse.
            saved=json.loads(target.read_text()) if target.exists() else {}
            if (saved.get("identity")==identity and saved.get("result_sha256")==_json_digest(saved.get("result"))
                and saved.get("result",{}).get("all_unsigned_pairs_replayed") is True):
                result=saved["result"];publication="REUSED"
            else:
                result=replay(a,f/"fields",**policy);publication="NEW"
            need(result.get("schema")=="BUSTED.NativeScopeUnsignedReplay.v1"
                and result.get("native_receipt_sha256")==digest
                and result.get("archive_sha256")==receipt["files"]["fields/SCOPED_FIELD_TARGETS.npz"]
                and result.get("materialization_report_sha256")==receipt["files"]["fields/REPORT.json"]
                and result.get("teacher_admission") is False
                and result.get("signed_field_independently_verified") is False
                and result.get("model_batch_bound") is False,"SCOPE_REPLAY_RESULT_AUTHORITY")
            need(result.get("expected_query_pairs")==receipt["pairs"]
                and result.get("scope_count")==receipt["scope_count"]
                and type(result.get("verified_query_pairs")) is int
                and 0<=result["verified_query_pairs"]<=receipt["pairs"]
                and type(result.get("verified_scopes")) is int
                and 0<=result["verified_scopes"]<=receipt["scope_count"]
                and result.get("all_unsigned_pairs_replayed")==
                    (result["verified_query_pairs"]==receipt["pairs"] and
                     result["verified_scopes"]==receipt["scope_count"]),
                "SCOPE_REPLAY_RESULT_COVERAGE")
            if publication=="NEW":
                _atomic_json(target,dict(identity=identity,result=result,result_sha256=_json_digest(result)))
            row.update(state="NUMERIC_REPLAY_PASS" if result["all_unsigned_pairs_replayed"] else "REPLAY_HOLD",
                publication=publication,verified_query_pairs=result["verified_query_pairs"],
                expected_query_pairs=result["expected_query_pairs"],verified_scopes=result["verified_scopes"],
                replay_receipt_sha256=sha(target))
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            row.update(state="HOLD",reason=str(exc))
        rows.append(row)
        _atomic_json(out/"SUMMARY.json",summary())
        print(json.dumps(row,sort_keys=True),flush=True)
    return summary()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",required=True);p.add_argument("--native-root",required=True)
    p.add_argument("--factory-root",required=True);p.add_argument("--output",required=True)
    p.add_argument("--pair-budget",type=int,default=32768)
    p.add_argument("--max-triangle-pairs",type=int,default=200000000)
    a=p.parse_args()
    run_v1(json.loads(Path(a.plan).read_text()),a.native_root,a.factory_root,a.output,
        pair_budget=a.pair_budget,max_triangle_pairs=a.max_triangle_pairs)


if __name__=="__main__":
    main()
