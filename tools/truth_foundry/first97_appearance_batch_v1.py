"""Read-only native appearance population worker; publish numeric candidates only."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import tempfile
from collections import Counter
import numpy as np

if __package__:
    from .first97_unified_family_resolver_v1 import resolve_family,resolution_pins
    from . import first97_base_color_surface_candidate_v1 as binder
    from . import first97_base_color_replay_v1 as material
    from . import first97_appearance_inventory_v1 as inventory
else:
    from first97_unified_family_resolver_v1 import resolve_family,resolution_pins
    import first97_base_color_surface_candidate_v1 as binder
    import first97_base_color_replay_v1 as material
    import first97_appearance_inventory_v1 as inventory

ANGLES = tuple(range(0,360,45))
SCHEMA = 'BUSTED.First97AppearanceBatch.v1'
sha, need = binder.sha, binder.need


def write(path, data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')


def run(manifest, native_root, baseline, recovery, output, scopes=(), budget=65536):
    need(os.environ.get('GITHUB_ACTIONS') != 'true','PRIVATE_WORKER_ONLY')
    manifest,native_root,baseline,recovery,output = [Path(p).resolve() for p in (manifest,native_root,baseline,recovery,output)]
    need(all(not output.is_relative_to(p) and not p.is_relative_to(output) for p in (native_root,baseline,recovery,manifest)), 'OUTPUT_OVERLAP')
    need(type(budget) is int and 1<=budget<=65536,'BUDGET')
    m=json.loads(manifest.read_text()); rows=m['rows']; by={r['scope']:r for r in rows}
    need(len(rows)==len(by)==m['expected_actors']==98 and len({r['source_id'] for r in rows})==m['expected_sources']==97,'POPULATION')
    base=baseline/'SUMMARY.json'; rec=recovery/'SUMMARY.json'
    b=json.loads(base.read_text()); r=json.loads(rec.read_text()); br={x['scope']:x for x in b['rows']}
    need(len(br)==len(b['rows'])==98 and set(br)==set(by) and all(br[k]['source_id']==v['source_id'] for k,v in by.items()),'BASELINE_POPULATION')
    need(r['baseline_summary_sha256']==sha(base) and r['baseline_untouched'] is True and r['teacher_admission'] is False and r['model_batch_bound'] is False,'RECOVERY_IDENTITY')
    need(set(scopes)<=set(by),'UNKNOWN_SCOPE')
    identity=dict(schema=SCHEMA,manifest_sha256=sha(manifest),factory_summary_sha256=sha(base),recovery_summary_sha256=sha(rec),budget=budget,angles=list(ANGLES),operators={Path(x.__file__).name:sha(x.__file__) for x in (binder,material,inventory)},worker_sha256=sha(__file__),**resolution_pins(baseline,recovery,output))
    output.mkdir(parents=True,exist_ok=True); pin=output/'PLAN.json'
    if pin.exists(): need(json.loads(pin.read_text())==identity,'PLAN_DRIFT')
    else: write(pin,identity)
    results=[]
    for scope,row in sorted(by.items()):
        if scopes and scope not in scopes: continue
        need(Path(scope).name==scope and scope not in ('.','..'),'SCOPE_PATH')
        actor=native_root/'actors'/scope; dst=output/scope
        try:
            need(not dst.is_symlink(),'OUTPUT_SYMLINK')
            if dst.exists():
                seal=json.loads((dst/'SEAL.json').read_text())
                need(seal['identity']==identity and seal['scope']==scope and seal['teacher_admission'] is False,'SEAL_DRIFT')
                files={str(p.relative_to(dst)):sha(p) for p in dst.rglob('*') if p.is_file() and p.name!='SEAL.json'}
                need(files==seal['files'],'OUTPUT_HASH_DRIFT')
                report=json.loads((dst/'REPORT.json').read_text())
            else:
                with tempfile.TemporaryDirectory(prefix='.appearance-',dir=output) as tmp:
                    stage=Path(tmp)/'result'; stage.mkdir(); replay_dir=stage/'replays'; replay_dir.mkdir()
                    nr=binder.read(actor/'RECEIPT.json',row['native_receipt_sha256']); cam=binder.read(actor/'CAMERAS.json',nr['files']['CAMERAS.json'])
                    need(tuple(cam['view_angles'])==ANGLES and len(cam['camera_13'])==8,'CAMERA_CENSUS')
                    resolved={family:resolve_family(baseline,recovery,scope,family) for family in ('frame','surface')}
                    folders={family:x[0] for family,x in resolved.items()}
                    replays=[]; holds=[]; hit_total=hit_valid=0
                    for angle,camera in zip(ANGLES,cam['camera_13']):
                        try:
                            print('APPEARANCE_VIEW_START',scope,angle,flush=True)
                            report,arrays=material.replay(actor,nr,angle,camera)
                            print('APPEARANCE_VIEW_END',scope,angle,report['replay_valid_hits'],flush=True)
                            p=replay_dir/f'AZ{angle:03d}'; p.mkdir(); artifact=p/'BASE_COLOR_HIT_REPLAY.npz'; np.savez_compressed(artifact,**arrays)
                            report.update(scope=scope,source_id=row['source_id'],archive_sha256=row['archive_sha256'],source_sha256=nr['source_sha256'],native_receipt_sha256=row['native_receipt_sha256'],manifest_sha256=identity['manifest_sha256'],reference_pose=nr['reference_pose'],camera_sha256=nr['files']['CAMERAS.json'],artifact_sha256=sha(artifact))
                            write(p/'REPLAY_RECEIPT.json',report); replays.append((p,sha(p/'REPLAY_RECEIPT.json')))
                            hit_total+=report['hit_count']; hit_valid+=report['replay_valid_hits']
                            del arrays
                        except (OSError,ValueError,KeyError,TypeError,IndexError,RuntimeError) as e:
                            holds.append(dict(angle=angle,reason=str(e)))
                    need(bool(replays),'NO_REPLAY_VIEWS:'+json.dumps(holds))
                    arrays,report=binder.bind(manifest,actor,base,folders['frame'],folders['surface'],replays,scope,budget,recovery_summary=rec)
                    report['family_origins']={family:x[2] for family,x in resolved.items()}
                    artifact=stage/'BASE_COLOR_SURFACE_CANDIDATE.npz'; np.savez_compressed(artifact,**arrays)
                    report.update(artifact_sha256=sha(artifact),view_holds=holds,view_count=len(replays),replay_total_hits=hit_total,replay_valid_hits=hit_valid,state='NUMERIC_CANDIDATE' if len(replays)==8 and hit_valid==hit_total and report['query_count']>0 else 'PARTIAL_OR_HOLD')
                    write(stage/'REPORT.json',report)
                    files={str(p.relative_to(stage)):sha(p) for p in stage.rglob('*') if p.is_file()}
                    write(stage/'SEAL.json',dict(identity=identity,scope=scope,files=files,teacher_admission=False)); stage.rename(dst)
            results.append(dict(scope=scope,source_id=row['source_id'],state=report['state'],views=report['view_count'],queries=report['query_count'],report_sha256=sha(dst/'REPORT.json')))
        except (OSError,ValueError,KeyError,TypeError,IndexError,RuntimeError,MemoryError) as e:
            results.append(dict(scope=scope,source_id=row['source_id'],state='HOLD',reason=str(e)))
        print(json.dumps(results[-1]),flush=True)
    return dict(**identity,processed_scopes=len(results),processed_sources=len({x['source_id'] for x in results}),states=dict(Counter(x['state'] for x in results)),rows=results,teacher_admission=False,model_batch_bound=False,training_started=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','native-root','baseline','recovery','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--scope',action='append',default=[]); p.add_argument('--budget',type=int,default=65536)
    a=p.parse_args(); report=run(a.manifest,a.native_root,a.baseline,a.recovery,a.output,a.scope,a.budget)
    with tempfile.NamedTemporaryFile(prefix='.summary-',dir=a.output,delete=False) as f: path=Path(f.name)
    write(path,report); os.replace(path,a.output/'LAST_RUN_SUMMARY.json')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))


if __name__=='__main__': main()
