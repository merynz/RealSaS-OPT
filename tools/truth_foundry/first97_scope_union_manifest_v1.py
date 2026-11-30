"""Bind immutable First97 factory and replay receipts across pinned runs.
No admission. Recompute only missing or invalid cached replay evidence.
"""
import argparse,json,subprocess
from hashlib import sha256
from pathlib import Path
from .first97_scope_factory_v1 import _native_identity,_atomic_json,_json_digest,OPERATORS,SCHEMA
from .first97_component_census_v1 import plan_manifest_v1
from .scope_cpu_resume_bridge_v1 import validate_candidate_v1,FILES
from .native_surface_scope_v4 import sha,need
from .native_scope_udf_replay_v1 import replay_archive_v1
from .native_scope_signed_replay_v1 import replay_archive_sign_v1

CPU='a7bc2af34c1ec0ee281cea484c752481b3274563'
AMALIA='00853371b93c9ebd726ea4bd955e23dd6fcdfb6e'
RATIONAL='71d1b023fc2ce29cb1e51e9316940b3cd6e3f803'
FINAL='368ce84de8adf69bc1403f8478913ebcdf03bd13'
RATIONAL_ACTORS={'legacy__dragonian','legacy__helene','legacy__omegamon'}
FINAL_ACTORS={'legacy__grimmjow','legacy__succubus'}
EXTRA=('component_distance_cuda_v1.py','scope_geometry_tensor_v1.py','scope_intersection_tensor_v1.py','scope_cpu_resume_bridge_v1.py')
UOPS=('first97_scope_replay_factory_v1.py','native_scope_udf_replay_v1.py','native_field_audit_v3.py','native_surface_scope_v4.py')
SOPS=('native_scope_signed_replay_v1.py','native_scope_udf_replay_v1.py','native_surface_scope_v4.py','native_scope_frame_review_v1.py')

def run(plan,native,cpu,cuda,out,checkout):
    native,cpu,cuda,out,checkout=map(lambda x:Path(x).resolve(),(native,cpu,cuda,out,checkout))
    need(all(not out.is_relative_to(x) and not x.is_relative_to(out) for x in (native,cpu,cuda)), 'UNION_OUTPUT_OVERLAP')
    out.mkdir(parents=True,exist_ok=True)
    (out/'replay').mkdir(exist_ok=True)
    manifest=plan_manifest_v1(plan)
    need(len(manifest)==98 and len({m['scope'] for m in manifest})==98 and len({m['source_id'] for m in manifest})==97,'UNION_ROSTER')
    def git(*args):
        return subprocess.check_output(['git','-C',str(checkout),*args])
    current=git('rev-parse','HEAD').decode().strip()
    def digest(commit,names,compiler=False):
        paths={n:'tools/truth_foundry/'+n for n in names}
        if compiler:paths['compiler_intersection']='compiler/realsas_compiler_core/dynamic_geometry_integrity_v2.py'
        return _json_digest({n:sha256(git('show',commit+':'+p)).hexdigest() for n,p in paths.items()})
    factory_hash={c:digest(c,OPERATORS+(EXTRA if c!=CPU else ()),True) for c in (CPU,AMALIA,FINAL)}
    old_operators={'unsigned':digest(CPU,UOPS),'signed':digest(CPU,SOPS)}
    policy=dict(local_faces=16,global_probes=16,pair_budget=32768,max_output_pairs=2000000,seed=0)
    rp=dict(pair_budget=32768,max_triangle_pairs=200000000)
    def read(p):return json.loads(p.read_text())
    def validate(result,stage,receipt):
        need(all(result.get(k)==v for k,v in dict(native_receipt_sha256=receipt['native_receipt_sha256'],archive_sha256=receipt['files'][FILES[2]],materialization_report_sha256=receipt['files'][FILES[1]],teacher_admission=False,model_batch_bound=False).items()),'UNION_REPLAY_LINEAGE')
        if stage=='unsigned':
            need(result.get('schema')=='BUSTED.NativeScopeUnsignedReplay.v1' and result.get('all_unsigned_pairs_replayed') is True and result.get('verified_scopes')==result.get('scope_count')==receipt['scope_count'] and result.get('verified_query_pairs')==result.get('expected_query_pairs')==receipt['pairs'],'UNION_UNSIGNED_HOLD')
        else:
            need(result.get('schema')=='BUSTED.NativeScopeSignedReplay.v1' and result.get('signed_field_admission') is False and result.get('expected_signed_pairs')==result.get('verified_signed_pairs')==receipt['signed_candidate_pairs'] and result.get('verified_closed_candidates')==result.get('closed_candidates') and result.get('all_closed_candidates_replayed')==(result['closed_candidates']>0),'UNION_SIGNED_HOLD')
        need(not any('HOLD' in r.get('state','') for r in result['rows']),'UNION_REPLAY_ROW_HOLD')
    rows=[]
    for item in manifest:
        scope=item['scope']; actor=native/scope
        row=dict(scope=scope,source_id=item['source_id'],teacher_admission=False)
        try:
            c=AMALIA if scope=='legacy__amalia' else FINAL if scope in FINAL_ACTORS else CPU
            folder=(cuda/'targeted_repair_v1'/scope if c==AMALIA else cuda/'targeted_final_repair_v1'/scope/scope if c==FINAL else cpu/'factory'/scope)
            nh,inputs=_native_identity(item,actor)
            expected=dict(schema=SCHEMA,source_id=item['source_id'],scope=scope,native_receipt_sha256=nh,input_sha256=inputs,operator_sha256=factory_hash[c],policy=dict(policy,backend='cuda') if c!=CPU else policy)
            receipt=validate_candidate_v1(folder,expected)
            fh=sha(folder/'FACTORY_RECEIPT.json')
            field=read(folder/FILES[1]);frame=read(folder/FILES[0])
            row.update(factory_commit=c,factory_path=str(folder),factory_receipt_sha256=fh,archive_sha256=receipt['files'][FILES[2]],native_receipt_sha256=nh,scope_count=receipt['scope_count'],diagnostic_only_scope_ids=field.get('degenerate_diagnostic_scope_ids',[]),canonical_collapse_scope_ids=[r['scope_id'] for r in frame['rows'] if r.get('status')=='CANONICAL_FP32_COLLAPSE_SIGN_HOLD'])
            for stage,fn in (('unsigned',replay_archive_v1),('signed',replay_archive_sign_v1)):
                if c!=CPU:
                    p=folder.parent/(stage+'.json'); replay_commit=c
                    mode='targeted'
                elif stage=='unsigned' and scope in RATIONAL_ACTORS:
                    p=cuda/'targeted_rational_replay_v1'/(scope+'.unsigned.json');replay_commit=RATIONAL;mode='rational'
                else:
                    p=cpu/(stage+'_replay')/(scope+'.json');replay_commit=CPU;mode='legacy'
                try:
                    raw=read(p)
                    if mode=='rational':
                        need(raw['factory_receipt_sha256']==fh and raw['replay_commit']==RATIONAL,'UNION_RATIONAL_RECEIPT')
                        result=raw['result']
                    elif mode=='legacy':
                        if stage=='unsigned':
                            ident=raw['identity'];result=raw['result']
                            need(raw['result_sha256']==_json_digest(result),'UNION_UNSIGNED_HASH')
                        else:
                            meta=read(p.with_name(scope+'.meta.json'));ident=meta['identity'];result=raw
                            need(meta['result_sha256']==sha(p),'UNION_SIGNED_HASH')
                        need(ident['factory_receipt_sha256']==fh and ident['native_receipt_sha256']==nh and ident['operator_sha256']==old_operators[stage] and ident['policy']==rp,'UNION_LEGACY_PROVENANCE')
                    else:result=raw
                    validate(result,stage,receipt)
                except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
                    print(scope,stage,'REPLAY_REFRESH',str(exc),flush=True)
                    result=fn(actor,folder/'fields',**rp)
                    p=out/'replay'/(scope+'.'+stage+'.json')
                    replay_commit=current;mode='recomputed'
                    _atomic_json(p,dict(replay_commit=current,factory_receipt_sha256=fh,result=result))
                    validate(result,stage,receipt)
                row[stage]=dict(path=str(p),sha256=sha(p),commit=replay_commit,mode=mode,verified_pairs=result['verified_query_pairs'] if stage=='unsigned' else result['verified_signed_pairs'])
                if stage=='signed':row['closed_candidates']=result['closed_candidates']
            row['state']='NUMERIC_COMPLETE'
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            row.update(state='HOLD',reason=str(exc))
        rows.append(row)
        print(scope,row['state'],row.get('reason',''),flush=True)
    passed=[r for r in rows if r['state']=='NUMERIC_COMPLETE']
    result=dict(schema='BUSTED.First97ScopeUnionManifest.v1',plan_sha256=_json_digest(plan),manifest_commit=current,expected_sources=97,expected_actors=98,numeric_complete_actors=len(passed),signed_pass_actors=sum(r['closed_candidates']>0 for r in passed),no_signed_candidates=sum(r['closed_candidates']==0 for r in passed),unsigned_verified_pairs=sum(r['unsigned']['verified_pairs'] for r in passed),signed_verified_pairs=sum(r['signed']['verified_pairs'] for r in passed),teacher_admission=False,model_batch_bound=False,training_started=False,rows=rows)
    _atomic_json(out/'MANIFEST.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('plan','native','cpu','cuda','out','checkout'):p.add_argument('--'+name,required=True)
    a=p.parse_args()
    run(json.loads(Path(a.plan).read_text()),a.native,a.cpu,a.cuda,a.out,a.checkout)
