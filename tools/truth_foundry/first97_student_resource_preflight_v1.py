"""Resource-only overlay on the sealed numeric union; never training authority."""
from __future__ import annotations
import argparse,json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from .first97_native_qualification_union_v1 import SCHEMA as UNION_SCHEMA,no_authority
from .first97_scope_factory_v1 import _atomic_json
from .native_teacher_replay_v3 import need,sha
from models.rss_vnext.humanoid_skin_capacity_v1 import plan_native_student_skin_workload_v1

SCHEMA="BUSTED.First97StudentResourcePreflight.v1"

def inspect_v1(union):
    no_authority(union)
    rows=union["rows"]
    need(union["schema"]==UNION_SCHEMA and union["training_started"] is False
         and len(rows)==len({r["scope"] for r in rows})==98
         and union["native_replay_pass"]==98,"STUDENT_RESOURCE_UNION")
    result=[]
    for r in rows:
        a=r["independent_native_replay"]
        no_authority(a)
        need(a["numeric_replay_pass"] is True and
             a["native_receipt_sha256"]==r["native_receipt_sha256"] and
             a["source_asset_sha256"]==r["source_asset_sha256"],
             "STUDENT_RESOURCE_REPLAY_IDENTITY")
        v,j,s=(a[k] for k in ("vertices","joints","supported_samples"))
        need(all(type(x) is int and x>=0 for x in (v,j,s)) and v>=3
             and s<=a["samples"],"STUDENT_RESOURCE_NUMERIC_COUNTS")
        holds=[]
        plan=None
        if j==0:
            holds.append("NO_NATIVE_SKIN_PALETTE")
        elif s==0:
            holds.append("NO_NUMERIC_SKIN_SAMPLES")
        else:
            # All supported samples, not a hidden subsampling decision.
            # Derived surface view may shrink these counts; do not claim
            # its actual output address cardinality until binder verifies it.
            plan=asdict(plan_native_student_skin_workload_v1(
                vertex_count=v,joint_count=j,output_vertex_upper_bound=(
                    min(v,3*s) if a.get("skin_storage")=="SPARSE_NATIVE_NUMERIC_REPLAY" else v),
                chain_count_upper_bound=j))
            holds.extend(plan["hold_reasons"])
        axis=r["axis_numeric_state"]
        if axis!="NUMERIC_ABI_CANDIDATE":
            holds.append("AXIS_NUMERIC_PREFLIGHT_HOLD")
        if r["state"]!="REVIEW_REQUIRED":
            holds.append("NATIVE_NUMERIC_REVIEW_HOLD")
        result.append(dict(scope=r["scope"],source_asset_sha256=r["source_asset_sha256"],
            native_receipt_sha256=r["native_receipt_sha256"],axis_numeric_state=axis,
            state="HOLD" if holds else "STATIC_REVIEW_CANDIDATE",
            hold_reasons=holds,workload=plan,teacher_admission=False,
            model_batch_bound=False,gpu_throughput_qualified=False))
    return result

def run(union_path,out_path):
    p,q=Path(union_path).resolve(),Path(out_path).resolve()
    need(p!=q,"STUDENT_RESOURCE_OUTPUT_OVERLAP")
    union=json.loads(p.read_text());rows=inspect_v1(union)
    result=dict(schema=SCHEMA,numeric_union_sha256=sha(p),visited_actors=len(rows),
        states=dict(Counter(r["state"] for r in rows)),
        hold_reasons=dict(Counter(h for r in rows for h in r["hold_reasons"])),
        teacher_admission=False,model_batch_bound=False,training_started=False,rows=rows)
    _atomic_json(q,result)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--union",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    r=run(a.union,a.out)
    print(json.dumps({k:v for k,v in r.items() if k!="rows"},indent=2))
