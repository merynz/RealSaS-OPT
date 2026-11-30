"""Private cohort scope + native surface replay, resumable and fail-closed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from .native_surface_scope_v4 import build, sha, need, INPUTS
from .native_teacher_replay_batch_v3 import run as replay_batch
from .native_field_audit_v3 import audit_actor
from . import native_field_audit_v3, component_distance_measure_v2


def run(native_root,gate,output):
    native_root,gate,output=map(lambda x:Path(x).resolve(),(native_root,gate,output))
    need(os.environ.get('GITHUB_ACTIONS')!='true','SCOPE_PRIVATE_WORKER_ONLY')
    need(not output.is_relative_to(native_root),'SCOPE_OUTPUT_INSIDE_NATIVE')
    gate_sha=sha(gate);inventory=json.loads(gate.read_text())
    need(inventory['teacher_admission']==0 and inventory['training_started'] is False,'SCOPE_GATE_AUTHORITY')
    output.mkdir(parents=True,exist_ok=True)
    replay=replay_batch(native_root,gate,output/'replay')
    replay_by={r['scope']:r for r in replay['rows']}
    rows=[];seen=set()
    audit_root=output/'global_audit';audit_root.mkdir(exist_ok=True)
    for row in inventory['rows']:
        scope=row['scope']
        need(isinstance(scope,str) and Path(scope).name==scope and scope not in ('','.','..') and scope not in seen,'SCOPE_GATE_ADDRESS')
        seen.add(scope)
        rr=replay_by[scope]
        if row.get('receipt_valid') is not True:
            rows.append(dict(scope=scope,state='NATIVE_HOLD',replay=rr));continue
        try:
            actor=(native_root/'actors'/scope).resolve()
            need(actor.is_relative_to(native_root/'actors'),'SCOPE_PATH_ESCAPE')
            receipt=json.loads((actor/'RECEIPT.json').read_text())
            need(receipt['record_id']==row['record_id'] and receipt.get('variant')==row.get('variant'),'SCOPE_ACTOR_ID')
            identity=dict(receipt=sha(actor/'RECEIPT.json'),operator=sha(Path(__file__).with_name('native_surface_scope_v4.py')))
            key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
            dest=output/'scopes'/key;dest.parent.mkdir(exist_ok=True)
            def verify():
                report=json.loads((dest/'REPORT.json').read_text())
                need(report['identity']==identity and report['teacher_admission'] is False and report['scope_sha256']==sha(dest/'SCOPES.npz'),'SCOPE_CACHE_DRIFT')
                for name in INPUTS:
                    p=actor/name
                    need(p.resolve().is_relative_to(actor) and sha(p)==receipt['files'].get(name),'SCOPE_CACHE_PARENT_DRIFT')
                return report
            if dest.exists():report=verify();reused=True
            else:
                arrays,report=build(actor)
                with tempfile.TemporaryDirectory(prefix='.scope-',dir=dest.parent) as tmp:
                    stage=Path(tmp)/'result';stage.mkdir()
                    np.savez_compressed(stage/'SCOPES.npz',**arrays)
                    report.update(identity=identity,scope_sha256=sha(stage/'SCOPES.npz'))
                    (stage/'REPORT.json').write_text(json.dumps(report,indent=2,sort_keys=True))
                    try:stage.rename(dest)
                    except OSError:
                        if not dest.is_dir():raise
                    report=verify()
                reused=False
            rows.append(dict(scope=scope,state='SCOPE_CANDIDATE_READY',scope_key=key,reused=reused,
                             native_shells=report['native_shells'],scope_candidates=report['scope_candidates'],
                             selected_faces=report['selected_faces'],seam_counts=report['seam_counts'],
                             ambiguous_geometric_edges=report['ambiguous_geometric_edges'],replay=rr))
        except (ValueError,KeyError,OSError,TypeError,IndexError) as exc:
            rows.append(dict(scope=scope,state='SCOPE_HOLD',reason=type(exc).__name__+': '+str(exc),replay=rr))
        try:
            # Separate numeric evidence from scope/skin readiness. No model,
            # signed-domain or component count requirement for global UDF.
            actor=(native_root/'actors'/scope).resolve()
            need(actor.is_relative_to(native_root/'actors'),'GLOBAL_AUDIT_PATH')
            receipt=json.loads((actor/'RECEIPT.json').read_text())
            need(receipt['record_id']==row['record_id'] and receipt.get('variant')==row.get('variant'),'GLOBAL_AUDIT_ACTOR')
            aid=dict(receipt=sha(actor/'RECEIPT.json'),
                     audit_operator=sha(native_field_audit_v3.__file__),
                     distance_operator=sha(component_distance_measure_v2.__file__))
            for name in ('NATIVE_GEOMETRY.npz','SURFACE_FIELD.npz'):
                p=actor/name
                need(p.resolve().is_relative_to(actor) and sha(p)==receipt['files'].get(name),'GLOBAL_AUDIT_PARENT_DRIFT')
            key=hashlib.sha256(json.dumps(aid,sort_keys=True).encode()).hexdigest()
            file=audit_root/(key+'.json')
            if file.exists():
                ar=json.loads(file.read_text())
                need(ar['identity']==aid and ar['report']['teacher_admission'] is False
                     and ar['report']['native_receipt_sha256']==aid['receipt'],'GLOBAL_AUDIT_CACHE_DRIFT')
            else:
                ar=dict(identity=aid,report=audit_actor(actor))
                fd,p=tempfile.mkstemp(prefix='.audit-',dir=audit_root)
                with os.fdopen(fd,'w') as fh:json.dump(ar,fh,indent=2)
                os.replace(p,file)
            rows[-1]['global_udf']=dict(state='GLOBAL_UDF_NUMERIC_READY',audit_key=key,
                                        metrics=ar['report']['global_udf'])
        except (ValueError,KeyError,OSError,TypeError,IndexError) as exc:
            rows[-1]['global_udf']=dict(state='GLOBAL_UDF_HOLD',reason=type(exc).__name__+': '+str(exc))
        print(json.dumps({k:v for k,v in rows[-1].items() if k!='replay'}),flush=True)
    need(sha(gate)==gate_sha,'SCOPE_GATE_DRIFT')
    report=dict(schema='BUSTED.NativeScopeAndReplayBatch.v4',gate_sha256=gate_sha,
                expected_sources=inventory['expected_sources'],native_verified_sources=inventory['native_verified_sources'],
                scope_ready=sum(r['state']=='SCOPE_CANDIDATE_READY' for r in rows),
                replay_ready=replay['replay_ready'],
                global_udf_ready=sum(r.get('global_udf',{}).get('state')=='GLOBAL_UDF_NUMERIC_READY' for r in rows),
                teacher_admission=0,training_started=False,rows=rows)
    fd,p=tempfile.mkstemp(prefix='.report-',dir=output)
    with os.fdopen(fd,'w') as f:json.dump(report,f,indent=2)
    os.replace(p,output/'BATCH_REPORT.json')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('native_root');p.add_argument('gate');p.add_argument('output');a=p.parse_args()
    r=run(a.native_root,a.gate,a.output)
    print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
