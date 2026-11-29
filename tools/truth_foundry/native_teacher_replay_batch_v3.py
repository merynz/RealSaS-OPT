"""Private, resumable batch replay of existing native receipt-verified assets."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import tempfile
import numpy as np
from .native_teacher_replay_v3 import replay, sha, need, INPUTS


def run(native_root, gate, output):
    native_root,gate,output = map(lambda p:Path(p).resolve(),(native_root,gate,output))
    need(os.environ.get('GITHUB_ACTIONS')!='true','REPLAY_PRIVATE_WORKER_ONLY')
    need(not output.is_relative_to(native_root),'REPLAY_OUTPUT_INSIDE_NATIVE')
    gate_sha = sha(gate)
    inventory=json.loads(gate.read_text())
    need(inventory['teacher_admission']==0 and inventory['training_started'] is False,'REPLAY_NATIVE_GATE')
    output.mkdir(parents=True,exist_ok=True)
    rows=[]; seen=set()
    for row in inventory['rows']:
        scope=row['scope']
        need(isinstance(scope,str) and Path(scope).name==scope and scope not in ('','.','..') and scope not in seen,'REPLAY_SCOPE')
        seen.add(scope)
        if row.get('receipt_valid') is not True:
            rows.append(dict(scope=scope,state='NATIVE_HOLD')); continue
        try:
            actor=(native_root/'actors'/scope).resolve()
            need(actor.is_relative_to(native_root/'actors'),'REPLAY_ACTOR_ESCAPE')
            receipt=json.loads((actor/'RECEIPT.json').read_text())
            need(receipt['record_id']==row['record_id'] and receipt.get('variant')==row.get('variant'),'REPLAY_ACTOR_ID')
            identity=dict(receipt=sha(actor/'RECEIPT.json'),operator=sha(Path(__file__).with_name('native_teacher_replay_v3.py')))
            key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
            dest=output/key
            def verify():
                report=json.loads((dest/'REPORT.json').read_text())
                need(report['identity']==identity and report['teacher_admission'] is False and report['output_sha256']==sha(dest/'SAMPLES.npz'),'REPLAY_CACHE_DRIFT')
                for name in INPUTS:
                    p=actor/name
                    need(p.resolve().is_relative_to(actor) and sha(p)==receipt['files'].get(name),'REPLAY_NATIVE_CACHE_PARENT_DRIFT')
                return report
            if dest.exists():
                report=verify(); reused=True
            else:
                arrays,report=replay(actor)
                with tempfile.TemporaryDirectory(prefix='.replay-',dir=output) as tmp:
                    stage=Path(tmp)/'result';stage.mkdir()
                    np.savez_compressed(stage/'SAMPLES.npz',**arrays)
                    report.update(identity=identity,output_sha256=sha(stage/'SAMPLES.npz'))
                    (stage/'REPORT.json').write_text(json.dumps(report,indent=2,sort_keys=True))
                    try: stage.rename(dest)
                    except OSError:
                        if not dest.is_dir(): raise
                    report=verify()
                reused=False
            rows.append(dict(scope=scope,state='NATIVE_TARGET_REPLAY_READY',cache_key=key,reused=reused,
                             samples=report['samples'],skin_known_samples=report['skin_known_samples'],
                             unknown_slr_samples=report['unknown_slr_samples'],indexed_shells=report['indexed_shells'],
                             policy_layout=report['policy_layout'],
                             stored_component_disagreement_samples=report['stored_component_disagreement_samples']))
        except (ValueError,KeyError,OSError,TypeError,IndexError) as exc:
            rows.append(dict(scope=scope,state='REPLAY_HOLD',reason=type(exc).__name__+': '+str(exc)))
    need(sha(gate)==gate_sha,'REPLAY_GATE_DRIFT')
    report=dict(schema='BUSTED.NativeTeacherReplayBatch.v3',gate_sha256=gate_sha,
                expected_sources=inventory['expected_sources'],attempted=len(rows),
                replay_ready=sum(r['state']=='NATIVE_TARGET_REPLAY_READY' for r in rows),
                teacher_admission=0,training_started=False,rows=rows)
    fd,p=tempfile.mkstemp(prefix='.report-',dir=output)
    with os.fdopen(fd,'w') as f: json.dump(report,f,indent=2)
    os.replace(p,output/'BATCH_REPORT.json')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('native_root'); p.add_argument('gate');p.add_argument('output')
    a=p.parse_args()
    print(json.dumps(run(a.native_root,a.gate,a.output),indent=2))
