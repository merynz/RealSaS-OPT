"""CPU-only First97 qualification entrypoint, no optimizer or admission issuance."""
import argparse,json
from pathlib import Path
from .first97_admission_inventory_v1 import build_inventory_v1
from .first97_scope_factory_v1 import _json_digest,_atomic_json
from .first97_qualification_worklist_v1 import run
from .native_surface_scope_v4 import need,sha
from collections import Counter

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","union","baseline","recovery","native-root","out"):
        p.add_argument("--"+name,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rights-zip")
    mode.add_argument("--numeric-only",action="store_true")
    p.add_argument("--allowed-root",action="append",required=True)
    a=p.parse_args()
    out=Path(a.out).resolve()
    roots=[Path(x).resolve() for x in (a.native_root,a.baseline,a.recovery,*a.allowed_root)]
    need(all(not out.is_relative_to(x) and not x.is_relative_to(out) for x in roots),"QUALIFICATION_OUTPUT_OVERLAP")
    plan=json.loads(Path(a.plan).read_text())
    union=json.loads(Path(a.union).read_text())
    need(union["plan_sha256"]==_json_digest(plan) and union["numeric_complete_actors"]==98
         and union["teacher_admission"] is False,"QUALIFICATION_UNION_PLAN_DRIFT")
    # Construct configuration ONLY. No model weights, downloads or CUDA.
    from models.rss_vnext.contracts import RSSvNextConfig
    cfg=RSSvNextConfig.for_busted_product_v2()
    axis=cfg.axis_config()
    policy=dict(max_pointer_entities=axis.max_pointer_entities,
        max_sequence_length=axis.max_sequence_length,skin_tokens_per_joint=cfg.skin_tokens_per_joint,
        coord_min=axis.coord_min,coord_max=axis.coord_max)
    out.mkdir(parents=True,exist_ok=True)
    print("ACTUAL_PRODUCT_AXIS_POLICY",json.dumps(policy),flush=True)
    inventory=build_inventory_v1(a.plan,Path(a.baseline)/"SUMMARY.json",Path(a.recovery)/"SUMMARY.json",a.rights_zip,numeric_native_root=a.native_root if a.numeric_only else None)
    _atomic_json(out/"INVENTORY.json",inventory)
    result=run(a.union,out/"INVENTORY.json",a.baseline,a.recovery,out/"worklist",a.allowed_root,
        native_root=a.native_root,axis_policy=policy)
    rows=result["rows"]
    axis_states=Counter(r.get("axis_numeric_state","NOT_INSPECTED") for r in rows)
    surface_states=Counter(r.get("families",{}).get("surface",{}).get("skin_state","NOT_INSPECTED") for r in rows)
    summary=dict(schema="BUSTED.First97CPUQualificationSummary.v1",worklist_sha256=sha(out/"worklist"/"WORKLIST.json"),
        visited_actors=len(rows),states=result["states"],axis_states=dict(axis_states),
        skin_states=dict(surface_states),axis_policy=policy,
        rights_receipts_verified=inventory["rights_receipts_verified"],numeric_only=a.numeric_only,
        native_replay_pass=sum(r.get("independent_native_replay",{}).get("numeric_replay_pass") is True for r in rows),
        teacher_admission=False,model_batch_bound=False,training_started=False)
    _atomic_json(out/"SUMMARY.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":main()
