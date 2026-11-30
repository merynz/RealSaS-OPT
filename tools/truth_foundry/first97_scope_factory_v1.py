"""Resume-safe native scope candidate factory for the pinned First97 plan.

Only reads native receipt, geometry, skin, address and camera files. No
motion/render rerun, no source discovery, no teacher admission issuance.
Each actor is published atomically in a separate private output directory.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from .first97_component_census_v1 import plan_manifest_v1,_address,_digest
from .native_surface_scope_v4 import sha,need
from .native_scope_frame_review_v1 import inspect_native_actor_v1
from .scoped_field_teacher_materialization_v1 import materialize_native_actor_v1

SCHEMA="BUSTED.First97ScopeFactory.v1"
OPERATORS=("native_surface_scope_v4.py","component_distance_measure_v2.py",
    "native_field_audit_v3.py","native_scope_frame_review_v1.py",
    "closed_scope_embedding_review_v1.py","native_scope_boundary_evidence_v1.py",
    "scoped_field_teacher_materialization_v1.py",
    "first97_component_census_v1.py","first97_scope_factory_v1.py")
INPUTS=("NATIVE_GEOMETRY.npz","NATIVE_SKIN.npz","ADDRESS_TABLE.json","CAMERAS.json")

def _json_digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def _atomic_json(path,value):
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,prefix=".report-",delete=False) as f:
        name=Path(f.name)
        json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)
    name.replace(path)

def _native_identity(item,folder):
    need(folder.is_dir() and not folder.is_symlink(),"SCOPE_FACTORY_NATIVE_MISSING")
    receipt=folder/"RECEIPT.json"
    need(receipt.is_file() and not receipt.is_symlink(),"SCOPE_FACTORY_RECEIPT_MISSING")
    digest=sha(receipt);rec=json.loads(receipt.read_text())
    need(rec.get("schema") in ("BUSTED.First97NativeFoundryReceipt.v1","BUSTED.First97NativeFoundryReceipt.v2")
        and rec.get("record_id")==item["source_id"]
        and rec.get("variant")==item.get("expected_variant")
        and rec.get("manual_complete") is True
        and rec.get("teacher_admission") is False
        and rec.get("model_batch_bound") is False,"SCOPE_FACTORY_RECEIPT_IDENTITY")
    if item.get("native_receipt_sha256") is not None:
        need(digest==item["native_receipt_sha256"],"SCOPE_FACTORY_RECEIPT_DRIFT")
    else:
        need(all(_digest(item.get(k)) and rec.get(k)==item[k] for k in ("source_sha256","scene_sha256")),
             "SCOPE_FACTORY_PENDING_IDENTITY_HOLD")
    hashes={}
    for name in INPUTS:
        p=folder/name
        need(p.is_file() and not p.is_symlink(),"SCOPE_FACTORY_INPUT_MISSING:"+name)
        hashes[name]=sha(p)
        need(hashes[name]==rec["files"].get(name),"SCOPE_FACTORY_INPUT_DRIFT:"+name)
    return digest,hashes

def run_v1(plan,native_root,output_root,*,local_faces=16,global_probes=16,
        pair_budget=32768,max_output_pairs=2000000,
        inspect_actor=inspect_native_actor_v1,materialize=materialize_native_actor_v1,backend='cpu',legacy_cpu_root=None,legacy_checkout=None):
    need(backend in ('cpu','cuda'),'SCOPE_BACKEND')
    backend_args={} if backend=='cpu' else dict(backend=backend)
    if backend=='cuda':
        import torch
        need(torch.cuda.is_available(),'SCOPE_CUDA_REQUIRED')
    manifest=plan_manifest_v1(plan)
    need(len(manifest)==98 and len({x["scope"] for x in manifest})==98
        and len({x["source_id"] for x in manifest})==97,"SCOPE_FACTORY_EXACT_POPULATION")
    root=Path(native_root).resolve();out=Path(output_root).resolve()
    need(not out.is_relative_to(root) and not root.is_relative_to(out),"SCOPE_FACTORY_OUTPUT_DOMAIN")
    need(all(type(v) is int and v>0 for v in (local_faces,global_probes,pair_budget,max_output_pairs))
        and global_probes>=8,"SCOPE_FACTORY_BUDGET")
    policy=dict(local_faces=local_faces,global_probes=global_probes,pair_budget=pair_budget,
        max_output_pairs=max_output_pairs,seed=0)
    legacy_policy=dict(policy)
    if backend_args:policy.update(backend_args)
    operators=OPERATORS+ (('component_distance_cuda_v1.py','scope_geometry_tensor_v1.py','scope_intersection_tensor_v1.py','scope_cpu_resume_bridge_v1.py') if backend=='cuda' else ())
    operator_hash=_json_digest({**{name:sha(Path(__file__).with_name(name)) for name in operators},
        "compiler_intersection":sha(Path(__file__).resolve().parents[2]/"compiler/realsas_compiler_core/dynamic_geometry_integrity_v2.py")})
    legacy=None;legacy_hash=None
    if legacy_cpu_root is not None or legacy_checkout is not None:
        from .scope_cpu_resume_bridge_v1 import legacy_operator_hash_v1
        need(backend=='cuda' and legacy_cpu_root is not None and legacy_checkout is not None,'SCOPE_IMPORT_CONFIG')
        legacy=Path(legacy_cpu_root).resolve()
        need(legacy.is_dir() and all(not a.is_relative_to(b) and not b.is_relative_to(a)
            for a,b in ((legacy,out),(legacy,root))),'SCOPE_IMPORT_ROOT_OVERLAP')
        legacy_hash=legacy_operator_hash_v1(legacy_checkout,OPERATORS)
    out.mkdir(parents=True,exist_ok=True);rows=[]
    def summary():
        measured=[x for x in rows if x["state"]=="MEASURED_CANDIDATES"]
        return dict(schema=SCHEMA,expected_sources=97,expected_scopes=98,
            visited_scopes=len(rows),measured_scopes=len(measured),
            measured_sources=len({r["source_id"] for r in measured if all(
                other["scope"] in {m["scope"] for m in measured}
                for other in manifest if other["source_id"]==r["source_id"])}),
            operator_sha256=operator_hash,plan_sha256=_json_digest(plan),
            policy=policy,legacy_cpu_operator_sha256=legacy_hash,teacher_admission=False,model_batch_bound=False,rows=rows)
    for item in manifest:
        scope=item["scope"];folder=root/scope;target=out/scope
        row=dict(source_id=item["source_id"],scope=scope)
        try:
            need(_address(scope) and folder.resolve().is_relative_to(root) and not target.is_symlink(),
                 "SCOPE_FACTORY_PATH")
            digest,hashes=_native_identity(item,folder)
            key=dict(schema=SCHEMA,native_receipt_sha256=digest,input_sha256=hashes,
                operator_sha256=operator_hash,policy=policy,source_id=item["source_id"],scope=scope)
            old_key=dict(key,operator_sha256=legacy_hash,policy=legacy_policy)
            imported=False
            if legacy is not None and not target.exists() and (legacy/scope).is_dir():
                from .scope_cpu_resume_bridge_v1 import import_candidate_v1
                try:
                    receipt=import_candidate_v1(legacy/scope,target,old_key)
                    imported=True
                except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
                    row['legacy_import_rejection']=str(exc)
            if target.exists():
                stored=json.loads((target/"FACTORY_RECEIPT.json").read_text())
                if legacy_hash is not None and stored.get('operator_sha256')==legacy_hash:
                    from .scope_cpu_resume_bridge_v1 import validate_candidate_v1
                    receipt=validate_candidate_v1(target,old_key)
                    state='IMPORTED_CPU' if imported else 'REUSED_CPU'
                else:
                    need(all(stored.get(k)==v for k,v in key.items()),"SCOPE_FACTORY_STALE_OUTPUT_HOLD")
                    for name in ("FRAME_REVIEW.json","fields/REPORT.json","fields/SCOPED_FIELD_TARGETS.npz"):
                        need(sha(target/name)==stored["files"].get(name),"SCOPE_FACTORY_OUTPUT_DRIFT")
                    state="REUSED"
                    receipt=stored
            else:
                with tempfile.TemporaryDirectory(prefix=".scope-",dir=out) as tmp:
                    stage=Path(tmp)/"result";stage.mkdir()
                    review=inspect_actor(folder,sign_probe_faces=local_faces,pair_budget=pair_budget,**backend_args)
                    need(review.get("native_receipt_sha256")==digest and review.get("teacher_admission") is False
                        and review.get("model_batch_bound") is False,"SCOPE_FACTORY_REVIEW_AUTHORITY")
                    candidate=review["review_candidate"]
                    need(candidate.get("inventory_complete") is False,"SCOPE_FACTORY_STOP_AUTHORITY")
                    _atomic_json(stage/"FRAME_REVIEW.json",review)
                    field=materialize(folder,candidate,stage/"fields",**policy)
                    need(field.get("teacher_admission") is False and field.get("model_batch_bound") is False
                        and field.get("native_receipt_sha256")==digest,"SCOPE_FACTORY_FIELD_AUTHORITY")
                    receipt=dict(**key,files={name:sha(stage/name) for name in
                        ("FRAME_REVIEW.json","fields/REPORT.json","fields/SCOPED_FIELD_TARGETS.npz")},
                        scope_count=field["scope_count"],pairs=field["pairs"],
                        signed_candidate_pairs=sum(x["signed_pairs"] for x in field["rows"]),
                        teacher_admission=False,model_batch_bound=False)
                    _atomic_json(stage/"FACTORY_RECEIPT.json",receipt)
                    stage.rename(target)
                state="NEW"
            need(receipt.get("teacher_admission") is False and receipt.get("model_batch_bound") is False,
                 "SCOPE_FACTORY_RECEIPT_AUTHORITY")
            row.update(state="MEASURED_CANDIDATES",publication=state,
                native_receipt_sha256=digest,producer_operator_sha256=receipt["operator_sha256"],
                producer_backend=receipt["policy"].get("backend","cpu"),scope_count=receipt["scope_count"],
                pairs=receipt["pairs"],signed_candidate_pairs=receipt["signed_candidate_pairs"])
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            row.update(state="HOLD",reason=str(exc))
        rows.append(row)
        _atomic_json(out/"SUMMARY.json",summary())
        print(json.dumps(row,sort_keys=True),flush=True)
    return summary()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",required=True);p.add_argument("--native-root",required=True)
    p.add_argument("--output",required=True);p.add_argument("--local-faces",type=int,default=16)
    p.add_argument("--global-probes",type=int,default=16);p.add_argument("--pair-budget",type=int,default=32768)
    p.add_argument("--max-output-pairs",type=int,default=2000000)
    p.add_argument('--backend',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--legacy-cpu-root');p.add_argument('--legacy-checkout')
    a=p.parse_args()
    run_v1(json.loads(Path(a.plan).read_text()),a.native_root,a.output,local_faces=a.local_faces,
        global_probes=a.global_probes,pair_budget=a.pair_budget,max_output_pairs=a.max_output_pairs,backend=a.backend,legacy_cpu_root=a.legacy_cpu_root,legacy_checkout=a.legacy_checkout)
if __name__=="__main__":
    main()
