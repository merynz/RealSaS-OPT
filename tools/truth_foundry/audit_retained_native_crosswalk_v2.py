"""Read-only historical-to-current native address court. No scope or teacher promotion.

Inputs are retained First97 packet, current TRS record and structural binding,
plus independently pinned identity crosswalk and current manifest. All source
and current arrays are checked before computing the explicit primitive-order
address bridge. Current TESSA integer target producer runs unmodified.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import torch
from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1,native_material_record_targets_v1

OWNER_BLOB='6f1fd670f73166b7d44712d6ad440e1874bbe729'
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def file_sha(p): return sha(p.read_bytes())
def canonical(o): return json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(o): return sha(canonical(o))
def array_digest(x):
    x=np.ascontiguousarray(x)
    return sha(digest(dict(dtype=x.dtype.str,shape=list(x.shape))).encode()+x.tobytes())
def tensor_digest(t):
    t=t.detach().contiguous().cpu()
    return sha(canonical(dict(dtype=str(t.dtype),shape=list(t.shape)))+b'\0'+(b'' if not t.numel() else t.reshape(-1).view(torch.uint8).numpy().tobytes()))
def read(p): return json.loads(p.read_text())
def npz(p):
    with np.load(p,allow_pickle=False) as a:return {k:a[k] for k in a.files}

def audit(directory,crosswalk,current_pins,out):
    r=read(directory/'RECEIPT.json'); b=read(directory/'STRUCTURAL_BINDING.json');i=read(directory/'BINDER_IDENTITY.json'); key=b['source_purpose']['actor_key']; mp=current_pins['pins'][key]
    old=[x for x in crosswalk['first97_scope_inventory'] if x['record']==r['record_id'] and x['native_receipt_sha256']==file_sha(directory/'RECEIPT.json')]
    new=[x for x in crosswalk['pilot_crosswalk'] if x['pilot_actor']==key];require(len(old)==1 and len(new)==1,'HISTORICAL_SCOPE_IDENTITY')
    old,new=old[0],new[0]
    require(r['source_sha256']==old['archive_sha256']==new['archive_sha256'] and r['scene_sha256']==old['scene_sha256']==new['scene_sha256']==i['source_asset_sha256']==b['source_purpose']['source_asset_sha256'],'SOURCE_IDENTITY')
    require(digest(i)==b['binder_sha256']==mp['binder'] and i['source_candidate_sha256']==b['source_candidate_sha256']==mp['f00']==new['source_candidate_sha256'],'CURRENT_BINDER_PIN')
    require(b['scope_review_sha256']==mp['scope_review_sha256'] and all(x.get('teacher_admission') is False for x in (r,b,i)) and b['training_admission'] is False,'SCOPE_OR_AUTHORITY')
    for n in ('NATIVE_GEOMETRY.npz','NATIVE_SKIN.npz','ADDRESS_TABLE.json'):require(file_sha(directory/n)==r['files'][n],'SOURCE_MEMBER:'+n)
    g=npz(directory/'NATIVE_GEOMETRY.npz');s=npz(directory/'NATIVE_SKIN.npz');t=npz(directory/'TRS_TARGETS.npz');require(set(t)==set(i['arrays']) and all(array_digest(v)==i['arrays'][k] for k,v in t.items()),'CURRENT_ARRAY_PIN')
    require(np.array_equal(t['node_ids'],i['source_graph']['axis_nodes']) and np.array_equal(t['parents'],i['source_graph']['axis_parents']),'CURRENT_GRAPH_PIN')
    n=len(t['bind_vertices']);nf=len(t['faces']);j=len(t['node_ids']);require(n==len(g['vertices_gltf'])==mp['actor_vertices'] and nf==len(g['triangles'])==mp['actor_faces'],'FULL_DOMAIN_REQUIRED')
    require(np.array_equal(t['native_vertex_rows'],np.arange(n)) and np.array_equal(t['native_face_ids'],np.arange(nf)) and np.array_equal(g['native_face_ids'],np.arange(nf)),'NONTRIVIAL_ADDRESS_DOMAIN_HOLD')
    ri=mp['reference_index']
    require(type(ri) is int and 0<=ri<len(i['state_ids']) and i['state_ids'][0]=='default' and r['reference_pose']=='native_default','REFERENCE_STATE_REVIEW_REQUIRED')
    require(i.get('reference_state_index',0)==ri and i.get('reference_state_id','default')==i['state_ids'][ri] and np.array_equal(t['reference_xyz'],t['posed_xyz'][ri]),'REFERENCE_ROW_DRIFT')
    if ri:
        e=read(directory/'SOURCE_STATE_EVIDENCE.json')
        require(digest(e)==i['reference_state_evidence_sha256'] and e['source_candidate_sha256']==i['source_candidate_sha256'] and e['independent_evaluator_sha256']==i['independent_evaluator_sha256'] and e['selected_source_state_index']==ri and e['selected_source_state_id']==i['state_ids'][ri] and e['selected_xyz_sha256']==i['selected_independent_xyz_sha256'] and e['selected_world_sha256']==i['selected_source_world_sha256'] and e['teacher_admission'] is False,'SELECTED_STATE_EVIDENCE_DRIFT')
    else:
        require(i.get('reference_state_evidence_sha256') is None,'DEFAULT_STATE_EVIDENCE_DRIFT')
    a=sorted(read(directory/'ADDRESS_TABLE.json'),key=lambda q:(q['node'],q['primitive']));v=[];f=[];fo=[];parts=[]
    require(len({(q['node'],q['primitive']) for q in a})==len(a),'DUPLICATE_PRIMITIVE')
    for owner,q in enumerate(a):
        v.extend(range(q['vertex_start'],q['vertex_start']+q['vertex_count']));f.extend(range(q['face_start'],q['face_start']+q['face_count']));fo.extend([owner]*q['face_count']);parts.append((q,len(v)-q['vertex_count']))
    v=np.asarray(v,dtype=np.int64);f=np.asarray(f,dtype=np.int64)
    require(np.array_equal(np.sort(v),np.arange(n)) and np.array_equal(np.sort(f),np.arange(nf)),'OLD_ADDRESS_PARTITION')
    require(np.array_equal(np.argsort(v)[g['triangles'][f]],t['faces']) and np.array_equal(fo,t['primitive_owner']),'PRIMITIVE_OR_CORNER_DRIFT')
    R=np.asarray(i['frame_rotation']);o=np.asarray(i['frame_origin']);scale=i['frame_scale'];ref=(g['vertices_gltf'][v]-o)@R/scale
    require(np.allclose(R.T@R,np.eye(3),rtol=0,atol=1e-7) and np.linalg.det(R)>0 and scale>0,'FRAME')
    error=np.linalg.norm(ref-t['posed_xyz'][0],axis=1);require(error.max()<=2e-6,'DEFAULT_STATE_FRAME_REPLAY_HOLD')
    pose_delta=np.linalg.norm(t['reference_xyz']-t['posed_xyz'][0],axis=1)
    by={int(k):q for q,k in enumerate(t['node_ids'])};parent=dict(zip(g['native_node_ids'].tolist(),g['native_parent_ids'].tolist()));expected=[]
    for k in t['node_ids']:
        require(int(k) in parent,'GRAPH_SOURCE_NODE');p=parent[int(k)];seen=set()
        while p!=-1 and p not in by:
            require(p in parent and p not in seen,'GRAPH_SOURCE_PARENT');seen.add(p);p=parent[p]
        expected.append(-1 if p==-1 else by[p])
    require(np.array_equal(expected,t['parents']),'GRAPH_ANCESTRY_DRIFT')
    ptr=t['indptr'];cols=t['columns'];ws=t['weights'];rows=np.repeat(np.arange(n),np.diff(ptr));require(ptr.shape==(n+1,) and ptr[0]==0 and ptr[-1]==len(cols)==len(ws) and np.all(np.diff(ptr)>0) and np.all((cols>=0)&(cols<j)) and np.all(ws>0) and np.isfinite(ws).all(),'CURRENT_CSR')
    require(len(np.unique(rows*j+cols))==len(cols),'DUPLICATE_CSR')
    target=np.zeros((n,j),np.float64);target[rows,cols]=ws;raw=np.zeros_like(target);norm=np.zeros_like(target);rigid=0
    for q,start in parts:
        count=q['vertex_count'];sl=slice(start,start+count);p=q['prefix']
        if q['skin'] is None:
            require(q['node'] in by,'RIGID_CARRIER_ADDRESS');raw[sl,by[q['node']]]=norm[sl,by[q['node']]]=1;rigid+=count
        else:
            z=s[p+'_joint_native_nodes'];w=s[p+'_weight_raw_decoded'];wn=s[p+'_weight_normalized'];require(z.shape==w.shape==wn.shape and len(z)==count,'SOURCE_SKIN_SHAPE')
            for k in range(z.shape[1]):
                mask=w[:,k]>0;rr=start+np.flatnonzero(mask);cc=np.array([by[int(x)] for x in z[mask,k]],dtype=np.int64);np.add.at(raw,(rr,cc),w[mask,k]);np.add.at(norm,(rr,cc),wn[mask,k])
    require(np.array_equal(raw,target),'RAW_SKIN_DRIFT')
    ch=b['channels'];require(tensor_digest(torch.from_numpy(target).float())==mp['full_skin']==ch['mira_native_skin']['target']['skin_sha256'],'CURRENT_SKIN_HASH')
    tensor=lambda k:torch.from_numpy(t[k]);face=tensor('faces');policy=ch['tessa_record']['target']['policy'];pol=MaterialRecordPolicyV1(tuple(policy['cell_origin']),policy['cell_spacing'],policy['max_vertices'],policy['coordinate_space'])
    top=native_material_record_targets_v1(tensor('reference_xyz').float(),face,policy=pol)
    hashes={k:tensor_digest(getattr(top,k)) for k in ch['tessa_record']['target']['arrays']};require(hashes==ch['tessa_record']['target']['arrays'],'TESSA_INTEGER_OWNER_DRIFT')
    require(torch.equal(top.restore_faces(),face),'TESSA_FACE_ROUNDTRIP')
    # Every source corner and legacy mask follows the exact native address, not xyz.
    old_corner=torch.from_numpy((3*f[:,None]+np.arange(3)).astype(np.int64));require(torch.equal(top.restore_corners(top.encode_corners(old_corner)),old_corner),'CORNER_ID_REPLAY')
    ax=ch['axis_native_graph']['target'];require(array_digest(t['node_ids'])==ax['node_ids_sha256'] and array_digest(t['parents'])==ax['parents_sha256'],'AXIS_HASH')
    af=ch['affine_bind']['target'];require(tensor_digest(tensor('bind_vertices'))==af['bind_xyz_sha256'] and tensor_digest(tensor('bind_parameters'))==af['bind_parameters_sha256'],'AFFINE_HASH')
    rr=ch['native_reference_trs']['target'];require(rr['reference_state_id']==i['state_ids'][mp['reference_index']],'REFERENCE_STATE');ri=mp['reference_index'];rh={k:tensor_digest(tensor(k)[ri] if k in ('translation','rotation6d','logscale') else tensor(k)) for k in rr['arrays']};require(rh==rr['arrays'],'REFERENCE_HASH')
    motion=ch['native_authored_pose']['target'];require(all(i['arrays'][k]==h for k,h in motion['source_bank_arrays'].items()) and motion['state_ids']==[k for k in i['state_ids'][1:] if k!=rr['reference_state_id']] and array_digest(t['native_vertex_rows'])==motion['native_vertex_rows_sha256'],'MOTION_HASH')
    require(tensor_digest(face)==ch['mira_native_skin']['target']['faces_sha256'] and tensor_digest(tensor('bind_vertices').float())==ch['mira_native_skin']['target']['bind_xyz_sha256'],'SKIN_GEOMETRY_HASH')
    selected=np.isin(f,g['selected_face_ids']);require(not g['trainer_mask'].any(),'LEGACY_TRAINER_MASK')
    out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/(key+'_ADDRESS_BRIDGE.npz'),current_to_first97_vertex=v,current_to_first97_face=f,current_to_first97_corner=old_corner.numpy(),source_node_ids=t['node_ids'],source_parents=t['parents'],old_scope_membership=selected,old_slr_candidate=g['slr_candidate'][f],old_reference_state_id=np.asarray("default"),current_reference_state_id=np.asarray(i["state_ids"][ri]),old_image_state_matches_current_reference=np.asarray(ri==0),teacher_mask=np.zeros(nf,bool))
    return dict(actor=key,name=r['name'],source_sha256=r['source_sha256'],scene_sha256=r['scene_sha256'],old_receipt_sha256=file_sha(directory/'RECEIPT.json'),current_binder_sha256=digest(i),current_binding_identity_sha256=digest(b),input_sha256={p.name:file_sha(p) for p in sorted(directory.iterdir()) if p.is_file()},current_array_hashes_verified=len(t),vertices=n,faces=nf,corners=nf*3,raw_skin_entries=len(ws),source_nodes=len(parent),current_actions=j,exact_parent_rows=j,rigid_lowered_vertices=rigid,raw_weights_max_abs=float(np.max(abs(raw-target))),normalized_weights_max_abs=float(np.max(abs(norm-target))),default_state_max_l2=float(error.max()),default_state_rms_l2=float(np.sqrt(np.mean(error**2))),current_reference_index=ri,current_reference_id=i['state_ids'][ri],reference_default_displacement_max_l2=float(pose_delta.max()),reference_default_displacement_rms_l2=float(np.sqrt(np.mean(pose_delta**2))),old_image_state_matches_current_reference=bool(ri==0),old_selected_faces=int(selected.sum()),outside_old_selected_faces=int((~selected).sum()),legacy_slr_counts={str(k):int((g['slr_candidate']==k).sum()) for k in np.unique(g['slr_candidate'])},tessa_integer_target_hashes=hashes,tessa_records=len(top.record_cells),cross_record_faces=int(top.cross_record.sum()),max_record_size=int(top.counts.max()),reference_target_hashes_verified=len(rh),component_witness_not_rebuilt=True,sample_mask_not_rebuilt=True,full_binding_not_reexecuted=True,scope_equivalence_not_asserted=True,selected_state_source_replay_not_reexecuted=bool(ri),semantic_transport_authorized=False,teacher_admission=False,training_admission=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('input_root',type=Path);p.add_argument('output',type=Path);p.add_argument('--crosswalk-sha256',required=True);p.add_argument('--current-pins-sha256',required=True);a=p.parse_args();root=a.input_root.resolve();a.output=a.output.resolve()
    require(not a.output.is_relative_to(root),'OUTPUT_INSIDE_INPUT')
    require(file_sha(root/'CROSSWALK_AUDIT.json')==a.crosswalk_sha256 and file_sha(root/'CURRENT_PINS.json')==a.current_pins_sha256,'EXTERNAL_INVENTORY_PIN')
    import models.rss_vnext.material_record_address_v1 as owner
    raw=Path(owner.__file__).read_bytes();require(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==OWNER_BLOB,'OWNER_BLOB_DRIFT')
    rows=[]
    for directory in sorted(root.iterdir()):
        if directory.is_dir():
            try:rows.append(audit(directory,read(root/'CROSSWALK_AUDIT.json'),read(root/'CURRENT_PINS.json'),a.output))
            except Exception as e:rows.append(dict(actor_directory=directory.name,state='HOLD',reason=type(e).__name__+': '+str(e),teacher_admission=False))
    result=dict(schema='BUSTED.RetainedNativeAddressAudit.v2',owner_blob=OWNER_BLOB,input_inventory_sha256=a.crosswalk_sha256,current_pins_sha256=a.current_pins_sha256,rows=rows,teacher_admission=False)
    require(bool(rows),'EMPTY_ACTOR_SET')
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'AUDIT.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    if any(x.get('state')=='HOLD' for x in rows): raise SystemExit(1)
if __name__=='__main__':main()
