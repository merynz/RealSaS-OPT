"""Append-only compact First97 appearance candidates, with local replay scratch.

No global admission, model batch binding, source mutation or training.
One worker per output root. Existing sealed results are checked, never replaced.
Replay hit payloads are intentionally ephemeral; native inputs and replay receipts
remain sufficient to rerun the pinned operator, not to reopen deleted hit arrays.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
if __package__:
    from .first97_unified_family_resolver_v1 import resolve_family,resolution_pins
    from . import first97_appearance_batch_v1 as batch
    from . import first97_direct_surface_color_candidate_v1 as direct
else:
    from first97_unified_family_resolver_v1 import resolve_family,resolution_pins
    import first97_appearance_batch_v1 as batch
    import first97_direct_surface_color_candidate_v1 as direct

SCHEMA = 'BUSTED.First97AppearanceCompactBatch.v1'
sha, need, write = batch.sha, batch.need, batch.write


def file_hashes(root):
    files = {}
    for p in sorted(root.rglob('*')):
        need(not p.is_symlink(), 'COMPACT_SYMLINK')
        if p.is_file() and p != root/'SEAL.json':
            files[p.relative_to(root).as_posix()] = sha(p)
    return files


def run(manifest, native_root, baseline, recovery, output, scratch, *, scopes, budget=65536):
    need(os.environ.get('GITHUB_ACTIONS') != 'true', 'COMPACT_PRIVATE_WORKER')
    manifest,native_root,baseline,recovery,output,scratch = [Path(p).resolve() for p in (manifest,native_root,baseline,recovery,output,scratch)]
    roots = (manifest,native_root,baseline,recovery)
    need(all(not a.is_relative_to(b) and not b.is_relative_to(a) for a in (output,scratch) for b in roots) and not output.is_relative_to(scratch) and not scratch.is_relative_to(output),'COMPACT_ROOT_OVERLAP')
    need(type(budget) is int and 1<=budget<=65536, 'COMPACT_BUDGET')
    m=json.loads(manifest.read_text()); by={r['scope']:r for r in m['rows']}
    need(len(by)==len(m['rows'])==98 and len({r['source_id'] for r in by.values()})==97,'COMPACT_POPULATION')
    need(bool(scopes) and len(scopes)==len(set(scopes)) and set(scopes)<=set(by),'COMPACT_SCOPE_SELECTION')
    base=baseline/'SUMMARY.json'; rec=recovery/'SUMMARY.json'
    b=json.loads(base.read_text()); br={x['scope']:x for x in b['rows']}; rr=json.loads(rec.read_text())
    need(len(br)==len(b['rows'])==98 and set(br)==set(by) and all(br[k]['source_id']==v['source_id'] for k,v in by.items()) and rr['baseline_summary_sha256']==sha(base) and rr['baseline_untouched'] is True and rr['teacher_admission'] is False and rr['model_batch_bound'] is False,'COMPACT_FAMILY_POPULATION')
    operators=[batch,batch.binder,batch.material,batch.inventory,direct]
    identity=dict(schema=SCHEMA,manifest_sha256=sha(manifest),factory_summary_sha256=sha(base),recovery_summary_sha256=sha(rec),budget=budget,worker_sha256=sha(__file__),operators={Path(x.__file__).name:sha(x.__file__) for x in operators},numpy_version=np.__version__,replay_retention='RECEIPTS_ONLY_REPLAY_ARRAYS_EPHEMERAL',**resolution_pins(baseline,recovery,output,scratch))
    output.mkdir(parents=True,exist_ok=True); scratch.mkdir(parents=True,exist_ok=True)
    plan=output/'PLAN.json'
    if plan.exists(): need(json.loads(plan.read_text())==identity,'COMPACT_PLAN_DRIFT')
    else:
        with plan.open('x') as f: json.dump(identity,f,indent=2,sort_keys=True,allow_nan=False)
    rows=[]
    for scope in scopes:
        need(Path(scope).name==scope and scope not in ('.','..'),'COMPACT_SCOPE_PATH')
        target=output/scope
        try:
            need(not target.is_symlink(),'COMPACT_TARGET_SYMLINK')
            if target.exists():
                seal=json.loads((target/'SEAL.json').read_text())
                need(seal['identity']==identity and seal['scope']==scope and seal['teacher_admission'] is False and seal['files']==file_hashes(target),'COMPACT_SEAL_DRIFT')
                report=json.loads((target/'REPORT.json').read_text())
            else:
                with tempfile.TemporaryDirectory(prefix='appearance-',dir=scratch) as tmp, tempfile.TemporaryDirectory(prefix='.publish-',dir=output) as pub:
                    work=Path(tmp)/'batch'; stage=Path(pub)/'actor'; stage.mkdir()
                    print('APPEARANCE_SCOPE_START',scope,flush=True)
                    result=batch.run(manifest,native_root,baseline,recovery,work,scopes=[scope],budget=budget)
                    row=result['rows'][0]; need(row['state']!='HOLD','COMPACT_REPLAY_HOLD:'+row.get('reason',''))
                    witness=work/scope; wr=json.loads((witness/'REPORT.json').read_text())
                    wseal=json.loads((witness/'SEAL.json').read_text()); need(wseal['files']==file_hashes(witness),'COMPACT_WITNESS_DRIFT')
                    dest=stage/'multiview'; dest.mkdir()
                    for name in ('REPORT.json','BASE_COLOR_SURFACE_CANDIDATE.npz'):
                        shutil.copyfile(witness/name,dest/name)
                    receipts=dest/'replay_receipts'; receipts.mkdir()
                    for p in sorted((witness/'replays').glob('AZ*/REPLAY_RECEIPT.json')):
                        shutil.copyfile(p,receipts/(p.parent.name+'.json'))
                    write(dest/'EPHEMERAL_REPLAY_SEAL.json',wseal)
                    folders={family:resolve_family(baseline,recovery,scope,family)[0] for family in ('frame','surface')}
                    dr=None; direct_hold=None
                    try:
                        a,dr=direct.build(native_root/'actors'/scope,manifest,scope,folders['frame']/'REPORT.json',folders['surface']/'REPORT.json',folders['surface']/'NATIVE_SURFACE_TARGETS.npz',witness,sha(witness/'REPORT.json'),budget=budget)
                        dd=stage/'direct';dd.mkdir(); artifact=dd/'DIRECT_SURFACE_COLOR_CANDIDATE.npz';np.savez_compressed(artifact,**a)
                        dr['artifact_sha256']=sha(artifact);write(dd/'REPORT.json',dr)
                    except (OSError,ValueError,KeyError,TypeError,IndexError,RuntimeError,MemoryError) as e:
                        direct_hold=str(e)
                    state='NUMERIC_CANDIDATE' if wr['state']=='NUMERIC_CANDIDATE' and dr is not None and dr['query_count']>0 and dr['sampled_faces']==dr['selected_faces'] and dr['exact_conflicting_groups']==0 else 'PARTIAL_OR_HOLD'
                    report=dict(schema=SCHEMA,scope=scope,source_id=by[scope]['source_id'],state=state,views=wr['view_count'],multiview_queries=wr['query_count'],multiview_report_sha256=sha(dest/'REPORT.json'),direct_queries=dr['query_count'] if dr else 0,direct_report_sha256=sha(stage/'direct'/'REPORT.json') if dr else None,direct_hold=direct_hold,selected_faces=wr['selected_surface_faces'],direct_sampled_faces=dr['sampled_faces'] if dr else 0,teacher_admission=False,model_batch_bound=False,training_started=False)
                    write(stage/'REPORT.json',report);write(stage/'SEAL.json',dict(identity=identity,scope=scope,files=file_hashes(stage),teacher_admission=False))
                    stage.rename(target)
            rows.append(dict(**report,report_sha256=sha(target/'REPORT.json')))
        except (OSError,ValueError,KeyError,TypeError,IndexError,RuntimeError,MemoryError) as e:
            rows.append(dict(scope=scope,source_id=by[scope]['source_id'],state='HOLD',reason=str(e)))
        print(json.dumps(rows[-1],sort_keys=True),flush=True)
    summary=dict(**identity,processed_scopes=len(rows),processed_sources=len({x['source_id'] for x in rows}),states=dict(Counter(x['state'] for x in rows)),rows=rows,teacher_admission=False,model_batch_bound=False,training_started=False)
    # Content-addressed run report, never overwrite earlier report.
    body=(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n').encode(); path=output/('RUN_'+hashlib.sha256(body).hexdigest()+'.json')
    if path.exists(): need(path.read_bytes()==body,'COMPACT_RUN_DRIFT')
    else:
        with path.open('xb') as f:f.write(body)
    print('RUN_REPORT',path,flush=True)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','native-root','baseline','recovery','output','scratch'):p.add_argument('--'+name,type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--scope',action='append');group.add_argument('--all',action='store_true')
    p.add_argument('--budget',type=int,default=65536);a=p.parse_args()
    scopes=sorted(r['scope'] for r in json.loads(a.manifest.read_text())['rows']) if a.all else a.scope
    run(a.manifest,a.native_root,a.baseline,a.recovery,a.output,a.scratch,scopes=scopes,budget=a.budget)

if __name__=='__main__':main()
