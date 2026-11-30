"""Prepare existing First97 A/B input/target candidates in one bounded pass.

No new rendering features, source mutation, approval, or training. One real
posed pair per actor is enough for initial batch preparation, not final
canonicalization quality. Stage B is retained independently when A is held.
"""
from __future__ import annotations
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import numpy as np
from .first97_unified_family_resolver_v1 import resolve_family,resolution_pins
from . import first97_stage_b_render_candidate_v1 as b
from . import first97_stage_a_posed_candidate_v1 as a

SCHEMA="BUSTED.First97StageABRenderBatch.v1"

def need(ok,reason):
    if not ok:raise ValueError("STAGE_AB_RENDER_BATCH_"+reason)

def write(path,value):
    path.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n")

def hashes(root):
    result={}
    for p in sorted(root.rglob("*")):
        need(not p.is_symlink(),"SYMLINK")
        if p.is_file() and p!=root/"SEAL.json":result[p.relative_to(root).as_posix()]=b.digest(p)
    return result

def publish(root,stage,arrays,report):
    root.mkdir()
    path=root/("STAGE_A_POSED_CANDIDATE.npz" if stage=="A" else "STAGE_B_RENDER_CANDIDATE.npz")
    np.savez_compressed(path,**arrays)
    report["artifact_sha256"]=b.digest(path);write(root/"REPORT.json",report)
    return b.digest(root/"REPORT.json")

def clip_addresses(root,receipt,limit=16):
    """Bounded deterministic, interleaved native clip samples, no synthetic pose."""
    clips=[]
    for clip in sorted(receipt["clips"],key=lambda c:c["clip"]):
        i=clip["clip"];name=f"clips/{i:04d}/TIMES.npz"
        if name not in receipt["files"] or clip["samples"]<3:continue
        with np.load(b.pin(root,name,receipt["files"]),allow_pickle=False) as z:times=z["times_seconds"]
        need(times.shape==(clip["samples"],) and np.isfinite(times).all(),"CLIP_TIMES")
        clips.append((i,len(times)))
    seen=set()
    for numerator,denominator in ((1,3),(1,2),(2,3),(1,6),(5,6)):
        for i,n in clips:
            at=min(n-1,n*numerator//denominator);chunk=(at//8)*8
            address=(i,chunk,at-chunk)
            if address in seen or f"clips/{i:04d}/{chunk:06d}.npz" not in receipt["files"]:continue
            seen.add(address)
            yield address
            if len(seen)>=limit:return

def clip_address(root,receipt):
    for address in clip_addresses(root,receipt):return address
    raise ValueError("STAGE_AB_RENDER_BATCH_NO_NATIVE_CLIP")

def build_stage_a(manifest,native_root,scope,stage_b,stage_b_sha,root,receipt):
    attempts=[]
    retryable={"STAGE_B_NATIVE_POSE_IS_REFERENCE","STAGE_B_NATIVE_POSE_IMAGE_UNCHANGED","STAGE_B_NATIVE_POSE_OUTSIDE_SOURCE_CAMERA","STAGE_B_NATIVE_POSE_CAMERA_REFIT","STAGE_B_NATIVE_POSE_EMPTY"}
    for clip,chunk,index in clip_addresses(root,receipt):
        try:
            arr,rep=a.build(manifest,native_root,scope,stage_b,stage_b_sha,clip,chunk,index)
        except ValueError as e:
            if str(e) not in retryable:raise
            attempts.append(dict(clip=clip,chunk=chunk,row=index,reason=str(e)))
            continue
        rep["previous_pose_attempts"]=attempts
        return arr,rep
    raise ValueError("STAGE_AB_RENDER_BATCH_NO_VALID_NATIVE_POSE:"+json.dumps(attempts,sort_keys=True))

def run(*,manifest,native_root,baseline,recovery,output,scopes):
    manifest,native_root,baseline,recovery,output=map(lambda p:Path(p).resolve(),(manifest,native_root,baseline,recovery,output))
    need(all(not output.is_relative_to(p) and not p.is_relative_to(output) for p in (manifest,native_root,baseline,recovery)),"OUTPUT_OVERLAP")
    m=json.loads(manifest.read_text());by={r["scope"]:r for r in m["rows"]}
    need(len(by)==len(m["rows"])==98 and len({x["source_id"] for x in by.values()})==97,"POPULATION")
    need(scopes and len(scopes)==len(set(scopes)) and set(scopes)<=set(by),"SCOPES")
    bs=baseline/"SUMMARY.json";rs=recovery/"SUMMARY.json"
    br=json.loads(bs.read_text());rr=json.loads(rs.read_text())
    bi={r["scope"]:r for r in br["rows"]};ri={(r["scope"],r["family"]):r for r in rr["rows"]}
    need(len(bi)==len(br["rows"])==98 and set(bi)==set(by) and rr["baseline_summary_sha256"]==b.digest(bs)
        and rr["baseline_untouched"] is True and rr["teacher_admission"] is False,"FRAME_SUMMARY")
    identity=dict(schema=SCHEMA,manifest_sha256=b.digest(manifest),baseline_sha256=b.digest(bs),recovery_sha256=b.digest(rs),
                  operators={Path(x.__file__).name:b.digest(x.__file__) for x in (a,b)},
                  worker_sha256=b.digest(__file__),**resolution_pins(baseline,recovery,output),numpy_version=np.__version__,teacher_admission=False,model_batch_bound=False,training_started=False)
    output.mkdir(parents=True,exist_ok=True)
    plan=output/"PLAN.json"
    if plan.exists():need(json.loads(plan.read_text())==identity,"PLAN_DRIFT")
    else:write(plan,identity)
    rows=[]
    for scope in scopes:
        need(Path(scope).name==scope and scope not in (".",".."),"SCOPE_PATH")
        target=output/scope
        if target.exists():
            seal=json.loads((target/"SEAL.json").read_text())
            need(seal["identity"]==identity and seal["scope"]==scope and seal["files"]==hashes(target),"SEALED_ARTIFACT_DRIFT")
            row=json.loads((target/"REPORT.json").read_text())
        else:
            row=dict(scope=scope,source_id=by[scope]["source_id"],stage_a="HOLD",stage_b="HOLD",teacher_admission=False,model_batch_bound=False,training_started=False)
            with tempfile.TemporaryDirectory(prefix=".publish-",dir=output) as tmp:
                stage=Path(tmp)/"actor";stage.mkdir()
                try:
                    folder,frame_hash,origin=resolve_family(baseline,recovery,scope,"frame")
                    frame=folder/"REPORT.json"
                    print("STAGEAB_SCOPE_START",scope,origin,flush=True)
                    arr,rep=b.build(manifest,native_root,scope,frame,frame_hash)
                    row["stage_b_report_sha256"]=publish(stage/"B","B",arr,rep)
                    row["stage_b"]="NUMERIC_CANDIDATE"
                    del arr
                    root=native_root/"actors"/scope
                    receipt=json.loads(b.pin(root,"RECEIPT.json",{"RECEIPT.json":by[scope]["native_receipt_sha256"]}).read_text())
                    arr,rep=build_stage_a(manifest,native_root,scope,stage/"B",row["stage_b_report_sha256"],root,receipt)
                    row["stage_a_report_sha256"]=publish(stage/"A","A",arr,rep)
                    row["stage_a"]="NUMERIC_CANDIDATE"
                    del arr
                except (ValueError,KeyError,IndexError,TypeError,OSError,RuntimeError,MemoryError) as exc:
                    row["hold_reason"]=str(exc)
                write(stage/"REPORT.json",row);write(stage/"SEAL.json",dict(identity=identity,scope=scope,files=hashes(stage)))
                stage.rename(target)
        rows.append(row);print(json.dumps(row,sort_keys=True),flush=True)
    result=dict(**identity,processed_scopes=len(rows),stage_a_states=dict(Counter(x["stage_a"] for x in rows)),stage_b_states=dict(Counter(x["stage_b"] for x in rows)),rows=rows)
    raw=(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    path=output/("RUN_"+sha256(raw).hexdigest()+".json")
    if path.exists():need(path.read_bytes()==raw,"RUN_DRIFT")
    else:
        with path.open("xb") as f:f.write(raw)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","native-root","baseline","recovery","output"):p.add_argument("--"+name,type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument("--scope",action="append");g.add_argument("--all",action="store_true")
    args=vars(p.parse_args());scopes=args.pop("scope");all_scopes=args.pop("all")
    if all_scopes:scopes=sorted(r["scope"] for r in json.loads(args["manifest"].read_text())["rows"])
    run(**args,scopes=scopes)

if __name__=="__main__":main()
