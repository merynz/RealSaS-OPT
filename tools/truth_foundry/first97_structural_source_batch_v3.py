"""First97 source-side binding preparation, exact native addresses, CPU only.
No admission issuance, split approval, source mutations or generated conditioning.
Reads only sealed scope list and exact fixed roots; resumable immutable packets.
"""
from pathlib import Path
from hashlib import sha256, file_digest
from collections import Counter
import argparse,json,os,tempfile
import numpy as np
from scipy.sparse import coo_matrix,csr_matrix
from scipy.spatial.transform import Rotation

SCHEMA='BUSTED.First97StructuralSourceAssembly.v2'
MODEL='82dc6f41ba3f585860e51b7ebaad17b7cd536e67'
BASE='BUSTED_FIRST97_QUALIFICATION_UNION_44ea40f'
UNION_SHA='64517b781bc2cff44c4ffc6586b2dd30eaac9baad76a365ae07f29b708678e69'
OVERLAY_PINS={
    'FIRST97_RIGHTS_QUALIFICATION_OVERLAY.json':'232f8456e505a56b1ca938be121c2319c82bc0566d13ee738aa4c0bd0457879f',
    'FIRST97_VISUAL_FRAME_TRIAGE.json':'4d81b06ce7200ee16d0db1f06a4ac7bb982438037ba7bfefd42960e9fb7b8477',
    'FIRST97_RECOVERY_VISUAL_REVIEW_V1.json':'dec08b1965eebf1c25ac6ffa8c1744e0e65a4b65a66f6118ba3d8e47963d0151',
}

def need(x,msg):
    if not bool(x):raise ValueError(msg)
def sha(p):
    with Path(p).open('rb') as f:return file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def arr(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def atomic(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n');os.replace(q,p)
def maxabs(a):return float(np.max(np.abs(a),initial=0.))
def err(a,b):return maxabs(a-b)
def sparse_err(a,b):return maxabs((a-b).data)
def frame_sha(frame):return sha256(json.dumps(frame.tolist(),separators=(',',':'),allow_nan=False).encode()).hexdigest()
def addresses(reference,values):
    reference=np.asarray(reference);values=np.asarray(values);order=np.argsort(reference);sorted_=reference[order];idx=np.searchsorted(sorted_,values)
    need(len(reference)>0 and len(np.unique(reference))==len(reference) and (idx<len(reference)).all(),'ADDRESS_RANGE')
    need(np.array_equal(sorted_[idx],values),'ADDRESS_MISSING');return order[idx]
def verify_file(root,name,expected):
    p=Path(root)/name;need(p.is_file() and sha(p)==expected,'FILE_HASH:'+name);return p
def family(root,row,kind):
    h=row['independent_native_replay'].get(kind+'_report_sha256')
    if not h:return None
    for p in (root/'BUSTED_FIRST97_MISSING_TEACHER_RESTORE_e882f72'/kind/row['scope'],root/'BUSTED_FIRST97_NATIVE_TEACHER_EXECUTION_ec312c9_fd1fe0e1975a/native_teachers'/kind/row['scope'],root/'BUSTED_FIRST97_NATIVE_TEACHER_HOLD_RECOVERY_bc95426_e988c2e5ce33/recovered_families'/kind/row['scope']):
        if (p/'REPORT.json').is_file() and sha(p/'REPORT.json')==h:return p
    raise ValueError('PINNED_FAMILY_NOT_FOUND:'+kind)
def checked_family(folder,kind,row):
    rp=verify_file(folder,'REPORT.json',row['independent_native_replay'][kind+'_report_sha256']);r=read(rp)
    need(r['native_receipt_sha256']==row['native_receipt_sha256'] and r['source_asset_sha256']==row['source_asset_sha256'] and r['teacher_admission'] is False and r['model_batch_bound'] is False,'FAMILY_LINEAGE:'+kind)
    return r,arr(verify_file(folder,'NATIVE_'+kind.upper()+'_TARGETS.npz',r['targets_sha256']))
def world_replay(scene,n,r,g,frame):
    nodes=scene['nodes'];parent={}
    for i,node in enumerate(nodes):
        for c in node.get('children',[]):
            need(c not in parent,'MULTIPLE_GLTF_PARENTS');parent[c]=i
    worlds={};visiting=set()
    def world(i):
        if i in worlds:return worlds[i]
        need(i not in visiting and 0<=i<len(nodes),'GLTF_GRAPH');visiting.add(i);node=nodes[i]
        if 'matrix' in node:m=np.asarray(node['matrix'],np.float64).reshape(4,4).T
        else:
            m=np.eye(4);m[:3,:3]=Rotation.from_quat(node.get('rotation',[0,0,0,1])).as_matrix()@np.diag(node.get('scale',[1,1,1]));m[:3,3]=node.get('translation',[0,0,0])
        worlds[i]=(world(parent[i]) if i in parent else np.eye(4))@m;visiting.remove(i);return worlds[i]
    actual=np.stack([world(int(i)) for i in n]);index={int(x):i for i,x in enumerate(n)};parents=[]
    for node in n:
        a=parent.get(int(node),-1);seen=set()
        while a!=-1 and a not in index:
            need(a not in seen,'GLTF_ANCESTRY_CYCLE');seen.add(a);a=parent.get(a,-1)
        parents.append(index[a] if a!=-1 else -1)
    need(np.array_equal(parents,r['parent_joint_index']) and all(-1<=p<i for i,p in enumerate(parents)),'CAUSAL_GRAPH')
    can=frame@g['source_to_reference']@actual
    we=err(actual,r['joint_world_gltf']);ce=err(can,r['joint_world_canonical']);pe=err(can[:,:3,3],r['joint_xyz'])
    need(we<1e-8 and ce<1e-8 and pe<1e-6,'RIG_WORLD_REPLAY')
    known=r['joint_rotation_numeric_valid'];need(known.dtype==np.bool_ and known.shape==n.shape and not r['joint_role_teacher_mask'].any(),'RIG_LABEL_AUTHORITY')
    u,sv,vh=np.linalg.svd(can[:,:3,:3]);basis=u@vh;rotation=r['joint_rotation_candidate'];expected=np.concatenate([basis[:,:,0],basis[:,:,1]],1)
    re=err(expected[known],rotation[known]);need(np.all(np.linalg.det(basis[known])>0) and re<1e-6 and (rotation[~known]==0).all(),'RIG_FRAME_REPLAY')
    return dict(world_max_abs=we,canonical_world_max_abs=ce,pivot_max_abs=pe,rotation_max_abs=re,known_frames=int(known.sum()),unknown_frames=int((~known).sum()),roots=parents.count(-1))
def sparse_native_skin(g,s,table,t,n):
    # Never allocate global V*J. Native primitive source rows -> palette columns.
    vr=t['native_vertex_rows'];palette=t['native_palette_nodes'];j=len(n);v=len(vr)
    need(len(palette)==j and np.array_equal(np.sort(palette),np.sort(n)),'PALETTE_BIJECTION')
    need(len(np.unique(vr))==v and (vr>=0).all() and (vr<len(g['vertices_reference_yup'])).all(),'VERTEX_ROWS')
    inv=np.full(len(g['vertices_reference_yup']),-1,np.int64);inv[vr]=np.arange(v);seen=np.zeros(v,bool);rows=[];cols=[];weights=[]
    for rec in table:
        start,count=rec['vertex_start'],rec['vertex_count'];local=inv[start:start+count];take=np.flatnonzero(local>=0)
        if not len(take):continue
        need(not seen[local[take]].any(),'VERTEX_PRIMITIVE_OVERLAP');seen[local[take]]=True
        if rec.get('skin') in (None,-1):continue
        prefix=rec['prefix'];ix=s[prefix+'_joint_native_nodes'];w=s[prefix+'_weight_normalized'];li=s[prefix+'_joint_skin_local'];pal=s[prefix+'_palette_native_nodes']
        need(ix.shape==w.shape==li.shape and ix.ndim==2 and len(ix)==count and np.isfinite(w).all() and (w>=0).all(),'NATIVE_WEIGHT_DOMAIN')
        a,b=np.where(w[take]>0);actual_nodes=ix[take[a],b];ll=li[take[a],b]
        need((ll>=0).all() and (ll<len(pal)).all() and np.array_equal(pal[ll],actual_nodes),'PRIMITIVE_PALETTE_DRIFT')
        rows.append(local[take[a]]);cols.append(addresses(palette,actual_nodes));weights.append(w[take[a],b].astype(np.float64))
    need(seen.all(),'VERTEX_PRIMITIVE_COVERAGE')
    if rows:mat=coo_matrix((np.concatenate(weights),(np.concatenate(rows),np.concatenate(cols))),shape=(v,j)).tocsr()
    else:mat=csr_matrix((v,j),dtype=np.float64)
    mat.sum_duplicates();mat.eliminate_zeros();mat.sort_indices();support=np.diff(mat.indptr)>0;mass=np.asarray(mat.sum(1)).ravel()
    need(np.allclose(mass[support],1.,atol=1e-6,rtol=0),'NATIVE_SIMPLEX')
    expected=t.get('native_vertex_skin_numeric_known');need(expected is not None and np.array_equal(support,expected),'VERTEX_SUPPORT_DRIFT')
    vertex_err=None
    # Dense candidate may already be absent for large rigs. Compare chunked
    # when it exists, otherwise bind direct raw native palette evidence.
    if 'native_skin_palette_order' in t:
        dense=t['native_skin_palette_order'];need(dense.shape==(v,j),'DENSE_CANDIDATE_SHAPE');vertex_err=0.
        for i in range(0,v,512):vertex_err=max(vertex_err,err(mat[i:i+512].toarray(),dense[i:i+512]))
        need(vertex_err<1e-6,'VERTEX_WEIGHT_DRIFT')
    return mat,support,vertex_err

def assemble(row,rights,native,rig,surface,out,visual_state,rig_lookup_error=None):
    root=Path(native);out=Path(out);receipt=read(verify_file(root,'RECEIPT.json',row['native_receipt_sha256']))
    need(receipt['source_sha256']==row['source_asset_sha256'] and receipt['teacher_admission'] is False and rights['source_rights_independently_verified'] is True and rights['native_receipt_sha256']==row['native_receipt_sha256'],'SOURCE_LINEAGE')
    def raw(name):return verify_file(root,name,receipt['files'][name])
    g=arr(raw('NATIVE_GEOMETRY.npz'));sr,t=checked_family(surface,'surface',row);frame=np.asarray(sr['frame']['canonical_from_reference_yup'],np.float64)
    need(frame.shape==(4,4) and np.isfinite(frame).all() and frame_sha(frame)==row['canonical_frame_sha256'],'CANONICAL_FRAME_DRIFT')
    vr=t['native_vertex_rows'];faces=t['faces'];vertices=t['vertices'];ids=t['native_face_ids'];b=t['sample_barycentric']
    # NativeSurface teacher ABI: sample_face_ids are LOCAL surface rows.
    # Structural packet consumer ABI: sample_face_ids are NATIVE face IDs.
    sample_rows=t['sample_face_ids']
    need(sample_rows.ndim==1 and sample_rows.dtype.kind in 'iu' and len(sample_rows)==len(b) and (sample_rows>=0).all() and (sample_rows<len(ids)).all(),'SAMPLE_LOCAL_FACE_DOMAIN')
    sample_rows=sample_rows.astype(np.int64,copy=False)
    need(not t['trainer_mask'].any() and faces.ndim==2 and faces.shape[1]==3 and len(faces)==len(ids) and len(vr)==len(vertices) and (faces>=0).all() and (faces<len(vr)).all() and np.array_equal(np.sort(ids),np.sort(g['selected_face_ids'])),'SURFACE_DOMAIN')
    native_f=addresses(g['native_face_ids'],ids);need(np.array_equal(vr[faces],g['triangles'][native_f]),'FACE_VERTEX_ADDRESS_DRIFT')
    xyz=g['vertices_reference_yup'][vr]@frame[:3,:3].T+frame[:3,3];ve=err(vertices,xyz);need(ve<1e-6,'CANONICAL_VERTEX_DRIFT')
    tri=faces[sample_rows];need(b.shape==(len(tri),3) and np.isfinite(b).all() and (b>=0).all() and np.allclose(b.sum(1),1,atol=1e-6,rtol=0),'BARYCENTRIC_DOMAIN')
    xe=err(np.einsum('na,nad->nd',b,vertices[tri]),t['sample_xyz']);need(xe<1e-6,'SAMPLE_XYZ_DRIFT')
    payload={k:t[k] for k in ('vertices','faces','native_vertex_rows','native_face_ids','face_layer_ids','face_component_ids','sample_face_ids','sample_barycentric','sample_xyz','slr_numeric_known')}
    payload['sample_face_ids']=ids[sample_rows].astype(np.int64)
    payload['sample_local_face_rows']=sample_rows.astype(np.int64)
    metrics=dict(vertex_max_abs=ve,sample_xyz_max_abs=xe,samples=len(b),vertices=len(vr),faces=len(ids),slr_numeric_known=int(t['slr_numeric_known'].sum()))
    holds={}
    state='GEOMETRY_NUMERIC_READY'
    metrics.update(joints=0,skin_supported_vertices=0,skin_supported_samples=0)
    if rig is None:
        if rig_lookup_error or len(t.get('native_palette_nodes',[])):
            holds['rig']=rig_lookup_error or 'RIG_MISSING_WITH_PALETTE'
            state='GEOMETRY_READY_RIG_HOLD'
        else:state='GEOMETRY_ONLY_NO_NATIVE_PALETTE'
    else:
        try:
            rr,r=checked_family(rig,'rig',row);need(frame_sha(np.asarray(rr['frame']['canonical_from_reference_yup'],np.float64))==row['canonical_frame_sha256'],'RIG_SURFACE_FRAME_DRIFT');n=r['native_node_ids']
            metrics.update(world_replay(read(raw('SOURCE_SCENE.json')),n,r,g,frame))
            payload.update(axis_native_nodes=n.astype(np.int64),parent_joint_index=r['parent_joint_index'],joint_xyz=r['joint_xyz'],joint_rotation_candidate=r['joint_rotation_candidate'],joint_rotation_numeric_valid=r['joint_rotation_numeric_valid'])
            metrics['joints']=len(n)
        except (ValueError,OSError,KeyError,TypeError,IndexError) as exc:
            holds['rig']=str(exc);state='GEOMETRY_READY_RIG_HOLD'
        else:
            try:
                palette=t['native_palette_nodes'];perm=r['palette_order_to_joint_index'];need(np.array_equal(n[perm],palette),'AXIS_PALETTE_ORDER_DRIFT')
                mat,support,vertex_error=sparse_native_skin(g,arr(raw('NATIVE_SKIN.npz')),read(raw('ADDRESS_TABLE.json')),t,n)
                ip=t['sample_skin_indptr'];node=t['sample_skin_native_node'];w=t['sample_skin_weight'];known=t['skin_numeric_known'];need(ip.shape==(len(b)+1,) and ip[0]==0 and ip[-1]==len(node)==len(w) and (np.diff(ip)>=0).all() and np.isfinite(w).all() and (w>=0).all(),'SAMPLE_CSR_DOMAIN')
                observed=coo_matrix((w.astype(np.float64),(np.repeat(np.arange(len(b)),np.diff(ip)),addresses(palette,node))),shape=(len(b),len(n))).tocsr();expected=sum((mat[tri[:,k]].multiply(b[:,k,None]) for k in range(3)),csr_matrix(observed.shape)).tocsr()
                numeric=(support[tri]|(b==0)).all(1);full=support[tri].all(1);need(np.array_equal(known,numeric),'SAMPLE_SUPPORT_DRIFT');se=sparse_err(expected[numeric],observed[numeric]);need(se<1e-6,'SAMPLE_SKIN_DRIFT')
                payload.update(indptr=mat.indptr.astype(np.int64),columns=mat.indices.astype(np.int64),weights=mat.data.astype(np.float32),support=support,native_palette_nodes=palette.astype(np.int64),axis_native_nodes=n.astype(np.int64),native_sample_skin_numeric_known=known,sample_full_corner_support=full,parent_joint_index=r['parent_joint_index'],joint_xyz=r['joint_xyz'],joint_rotation_candidate=r['joint_rotation_candidate'],joint_rotation_numeric_valid=r['joint_rotation_numeric_valid'])
                state='SOURCE_NUMERIC_REPLAY_READY' if full.any() else 'RIG_AND_GEOMETRY_ONLY_NO_FULL_SKIN_SAMPLE';metrics.update(joints=len(n),skin_supported_vertices=int(support.sum()),skin_supported_samples=int(full.sum()),skin_nnz=int(mat.nnz),vertex_skin_max_abs=vertex_error,sample_skin_max_abs=se,global_student_pairs=len(vr)*len(n),global_student_capacity_hold=len(vr)*len(n)>32_000_000)
            except (ValueError,OSError,KeyError,TypeError,IndexError) as exc:
                holds['skin']=str(exc);state='GEOMETRY_RIG_READY_SKIN_HOLD'
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='.source-') as tmp:
        p=Path(tmp)/'packet';p.mkdir();np.savez_compressed(p/'STRUCTURAL_SOURCE.npz',**payload)
        report=dict(schema=SCHEMA,model_commit=MODEL,scope=row['scope'],source_asset_sha256=row['source_asset_sha256'],native_receipt_sha256=row['native_receipt_sha256'],canonical_frame_sha256=row['canonical_frame_sha256'],rights_receipt_sha256=rights['license_receipt_sha256'],surface_report_sha256=row['independent_native_replay']['surface_report_sha256'],rig_report_sha256=row['independent_native_replay'].get('rig_report_sha256'),operator_sha256=sha(__file__),archive_sha256=sha(p/'STRUCTURAL_SOURCE.npz'),state=state,visual_state=visual_state,metrics=metrics,holds=holds,source_geometry_loss_only=True,canonical_semantic_frame_admission=False,slr_semantic_admission=False,role_admission=False,fsq_admission=False,source_pose_admission=False,teacher_admission=False,model_batch_bound=False,training_started=False)
        atomic(p/'REPORT.json',report);p.rename(out)
    return report

def run(root,base,out,scopes=None):
    root=Path(root);base=Path(base);out=Path(out);u=base/'FIRST97_NATIVE_QUALIFICATION_UNION_44ea40f.json';need(sha(u)==UNION_SHA,'UNION_PIN');union=read(u);rights,triage,visual=[read(verify_file(base,n,h)) for n,h in OVERLAY_PINS.items()]
    need(rights['numeric_union_sha256']==sha(u) and triage['numeric_union_sha256']==sha(u),'OVERLAY_PIN');rows=union['rows'];by={r['scope']:r for r in rights['rows']};v={r['scope']:r for r in visual['rows']};tv={r['scope']:r for r in triage['rows']};need(len(rows)==len(by)==len(tv)==98 and len({r['source_asset_sha256'] for r in rows})==97 and set(by)==set(tv)=={r['scope'] for r in rows},'ROSTER')
    selected=set(scopes or by);need(selected<=set(by),'SCOPE_SELECTION');results=[];out.mkdir(parents=True,exist_ok=True)
    for row in rows:
        scope=row['scope'];rec=dict(scope=scope,source_asset_sha256=row['source_asset_sha256'],retained=True)
        if scope not in selected:rec.update(state='NOT_VISITED_THIS_RUN')
        else:
            try:
                vs=v.get(scope,{}).get('review_state',tv[scope]['visual_state']);dest=out/'packets'/scope
                if dest.exists():
                    rep=read(dest/'REPORT.json');need(rep['schema']==SCHEMA and rep['operator_sha256']==sha(__file__) and rep['scope']==scope and rep['native_receipt_sha256']==row['native_receipt_sha256'] and rep['source_asset_sha256']==row['source_asset_sha256'] and rep['canonical_frame_sha256']==row['canonical_frame_sha256'] and rep['rights_receipt_sha256']==by[scope]['license_receipt_sha256'] and rep['surface_report_sha256']==row['independent_native_replay']['surface_report_sha256'] and rep['rig_report_sha256']==row['independent_native_replay'].get('rig_report_sha256') and rep['visual_state']==vs and rep['teacher_admission'] is False and rep['model_batch_bound'] is False and rep['training_started'] is False and sha(dest/'STRUCTURAL_SOURCE.npz')==rep['archive_sha256'],'RESUME_DRIFT')
                else:
                    rig_error=None
                    try:rig=family(root,row,'rig')
                    except (ValueError,OSError,KeyError) as exc:rig=None;rig_error=str(exc)
                    rep=assemble(row,by[scope],root/'BUSTED_FIRST97_NATIVE_TRUTH_v1/actors'/scope,rig,family(root,row,'surface'),dest,vs,rig_error)
                rec.update(state=rep['state'],report_sha256=sha(dest/'REPORT.json'),metrics=rep['metrics'],holds=rep['holds'],visual_state=rep['visual_state'])
            except (ValueError,OSError,KeyError,TypeError,IndexError) as exc:rec.update(state='HOLD',reason=str(exc))
            print(scope,rec['state'],rec.get('reason',''),flush=True)
        results.append(rec);atomic(out/'PROGRESS.json',dict(schema=SCHEMA,rows=results,retained_scopes=98,teacher_admission=False,model_batch_bound=False,training_started=False))
    summary=dict(schema=SCHEMA,model_commit=MODEL,retained_scopes=98,retained_sources=97,visited=len(selected),states=dict(Counter(r['state'] for r in results)),rows=results,teacher_admission=False,model_batch_bound=False,training_started=False);atomic(out/'SUMMARY.json',summary);print(summary['states']);return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/content/drive/MyDrive'));p.add_argument('--base',type=Path);p.add_argument('--output',type=Path);p.add_argument('--scope',action='append');a=p.parse_args();base=a.base or a.root/BASE;run(a.root,base,a.output or base/'STRUCTURAL_SOURCE_BATCH_V3',a.scope)
