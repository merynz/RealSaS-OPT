"""Independent source-address replay, without teacher or model admission.

Use original native bytes and separate materialized archives. A successful
numeric replay is not a semantic frame, role, SLR or generated-state review.
"""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

def require(ok, reason):
    if not ok: raise ValueError(reason)

def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()

def read_npz(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k] for k in z.files}
def replay_native_archive_v1(native, rig, surface):
    native,surface=map(Path,(native,surface))
    rig=Path(rig) if rig is not None else None
    receipt=json.loads((native/'RECEIPT.json').read_text())
    for name in ('NATIVE_GEOMETRY.npz','NATIVE_SKIN.npz','ADDRESS_TABLE.json','SURFACE_FIELD.npz','CAMERAS.json'):
        require(digest(native/name)==receipt['files'][name],'NATIVE_HASH:'+name)
    g=read_npz(native/'NATIVE_GEOMETRY.npz'); s=read_npz(native/'NATIVE_SKIN.npz'); q=read_npz(native/'SURFACE_FIELD.npz')
    paths=[(surface,'NATIVE_SURFACE_TARGETS.npz')]
    if rig is not None:paths.insert(0,(rig,'NATIVE_RIG_TARGETS.npz'))
    reports=[json.loads((p/'REPORT.json').read_text()) for p,_ in paths]
    for (p,name),r in zip(paths,reports):
        require(r['native_receipt_sha256']==digest(native/'RECEIPT.json') and r['source_asset_sha256']==receipt['source_sha256'] and r['targets_sha256']==digest(p/name) and r['teacher_admission'] is False and r['model_batch_bound'] is False,'REPORT_IDENTITY')
    a=read_npz(rig/'NATIVE_RIG_TARGETS.npz') if rig is not None else None; b=read_npz(surface/'NATIVE_SURFACE_TARGETS.npz')
    cam=json.loads((native/'CAMERAS.json').read_text()); t=np.eye(4);t[:3,:3]*=cam['display_scale'];t[:3,3]=-np.asarray(cam['display_center'])*cam['display_scale']
    require(all(np.array_equal(np.asarray(r['frame']['canonical_from_reference_yup']),t) for r in reports),'FRAME_DRIFT')
    selected=np.isin(g['native_face_ids'],g['selected_face_ids']); sf=g['triangles'][selected]; used=b['native_vertex_rows']; f=b['faces']; ids=b['sample_face_ids']; bary=b['sample_barycentric']
    require(np.array_equal(b['native_face_ids'],g['native_face_ids'][selected]) and np.array_equal(used[f],sf) and np.array_equal(np.unique(sf),used),'FACE_ADDRESS_DRIFT')
    require(np.array_equal(b['face_layer_ids'],g['slr_candidate'][selected]) and np.array_equal(b['face_component_ids'],g['indexed_component'][selected]),'FACE_LABEL_DRIFT')
    require(np.array_equal(b['native_face_ids'][ids],q['surface_face']) and np.array_equal(bary,q['surface_barycentric'].astype(np.float32)),'SAMPLE_ADDRESS_DRIFT')
    v=(g['vertices_reference_yup'][used]@t[:3,:3].T+t[:3,3]).astype(np.float32)
    xyz=(v[f[ids]]*bary[:,:,None]).sum(1)
    require(np.array_equal(v,b['vertices']) and np.allclose(xyz,b['sample_xyz'],atol=2e-6,rtol=0) and np.array_equal(b['slr_numeric_known'],b['face_layer_ids'][ids]>=0) and not b['trainer_mask'].any(),'SAMPLE_VALUE_DRIFT')
    addresses=json.loads((native/'ADDRESS_TABLE.json').read_text())
    palettes=[s[x['prefix']+'_palette_native_nodes'] for x in addresses if x.get('skin') not in (None,-1)]
    actual_palette=np.unique(np.concatenate(palettes)) if palettes else np.empty(0,np.int64)
    require(np.array_equal(b['native_palette_nodes'],actual_palette),'NATIVE_PALETTE_INVENTORY_DRIFT')
    if rig is None:
        require(not len(actual_palette) and reports[-1].get('skin_state')=='NO_NATIVE_PALETTE'
                and 'native_skin_palette_order' not in b and 'native_vertex_skin_numeric_known' not in b
                and not b['skin_numeric_known'].any(),'NO_RIG_NATIVE_PALETTE_HOLD')
        return dict(schema='BUSTED.IndependentNativeRigSurfaceReplay.v1',
            native_receipt_sha256=digest(native/'RECEIPT.json'),source_asset_sha256=receipt['source_sha256'],
            rig_report_sha256=None,surface_report_sha256=digest(surface/'REPORT.json'),
            joints=0,vertices=len(v),faces=len(f),samples=len(ids),
            known_slr_samples=int(b['slr_numeric_known'].sum()),supported_vertices=0,supported_samples=0,
            max_sample_xyz_error=float(np.abs(xyz-b['sample_xyz']).max()),
            max_joint_xyz_error=None,max_skin_error=None,rig_state='NOT_APPLICABLE_NO_NATIVE_SKIN_PALETTE',
            numeric_replay_pass=True,canonical_semantic_frame_admission=False,role_supervision_admitted=False,
            teacher_admission=False,model_batch_bound=False)
    node=a['native_node_ids']; lookup={int(n):i for i,n in enumerate(g['native_node_ids'])}; ix=np.array([lookup[int(n)] for n in node]); parent=dict(zip(map(int,g['native_node_ids']),map(int,g['native_parent_ids']))); joint_lookup={int(n):i for i,n in enumerate(node)}
    expected=[]
    for n in node:
        p=parent[int(n)];seen=set()
        while p!=-1 and p not in joint_lookup:
            require(p not in seen,'PARENT_CYCLE');seen.add(p);p=parent[p]
        expected.append(joint_lookup.get(p,-1))
    require(np.array_equal(a['parent_joint_index'],expected) and np.array_equal(a['joint_local_gltf'],g['local_gltf'][ix]) and np.array_equal(a['joint_world_gltf'],g['world_gltf'][ix]),'JOINT_ADDRESS_DRIFT')
    jw=t@g['source_to_reference']@g['world_gltf'][ix]
    require(np.allclose(a['joint_world_canonical'],jw,atol=1e-9,rtol=1e-9) and np.array_equal(a['joint_xyz'],jw[:,:3,3].astype(np.float32)) and not a['joint_role_teacher_mask'].any(),'JOINT_VALUE_DRIFT')
    # Independent polar witness: R must be proper, orthonormal and
    # R^T A symmetric positive definite for each valid native frame.
    m=jw[:,:3,:3];sv=np.linalg.svd(m,compute_uv=False)
    proper=(np.linalg.det(m)>0)&(sv.min(1)>1e-12)
    valid=a['joint_rotation_numeric_valid'];rot=a['joint_rotation_candidate'].astype(np.float64)
    require(np.array_equal(valid,proper) and np.all(rot[~proper]==0)
            and np.allclose(sv,a['joint_affine_singular_values'],atol=1e-10,rtol=1e-8),'JOINT_FRAME_SUPPORT_DRIFT')
    if proper.any():
        x,y=rot[proper,:3],rot[proper,3:]
        R=np.stack((x,y,np.cross(x,y)),axis=-1)
        require(np.allclose(R.transpose(0,2,1)@R,np.eye(3),atol=2e-6,rtol=0),'JOINT_FRAME_ORTHOGONAL_DRIFT')
        polar=R.transpose(0,2,1)@m[proper]
        scale=np.maximum(np.linalg.norm(m[proper],axis=(1,2)),1e-30)
        require((np.max(np.abs(polar-polar.transpose(0,2,1)),axis=(1,2))/scale<=2e-6).all()
                and (np.linalg.eigvalsh((polar+polar.transpose(0,2,1))*.5).min(1)>0).all(),
                'JOINT_FRAME_POLAR_DRIFT')
    palette=b['native_palette_nodes'];require(set(map(int,palette))==set(map(int,node)),'PALETTE_RIG_MISMATCH')
    if reports[-1].get('skin_state')=='DENSE_SKIN_RESOURCE_HOLD':
        from .native_sparse_skin_truth_v1 import replay_sparse_skin_v1
        sparse,stats=replay_sparse_skin_v1(g,s,addresses,b)
        support=stats.pop("vertex_support")
        sample_support=stats.pop("sample_support")
        max_skin_error=stats["max_sample_weight_error"]
        skin_storage="SPARSE_NATIVE_NUMERIC_REPLAY"
    else:
        palette_ix={int(n):i for i,n in enumerate(palette)}; local=np.full(len(g['vertices_reference_yup']),-1,np.int64);local[used]=np.arange(len(used)); expected_skin=np.zeros((len(used),len(palette)),np.float64)
        for addr in addresses:
            if addr.get('skin') in (None,-1):continue
            prefix=addr['prefix']; start=addr['vertex_start'];count=addr['vertex_count']; dest=local[start:start+count]; keep=dest>=0
            j=s[prefix+'_joint_native_nodes'][keep];w=s[prefix+'_weight_normalized'][keep]; valid=w>0; rows=np.broadcast_to(dest[keep,None],w.shape)
            cols=np.array([palette_ix[int(n)] for n in j[valid]],np.int64);np.add.at(expected_skin,(rows[valid],cols),w[valid])
        support=np.isclose(expected_skin.sum(1),1,atol=1e-6,rtol=0)
        require(np.array_equal(support,b['native_vertex_skin_numeric_known']) and np.array_equal(expected_skin.astype(np.float32),b['native_skin_palette_order']),'SKIN_REPLAY_DRIFT')
        sample_support=(support[f[ids]] | (bary==0)).all(1)
        require(np.array_equal(sample_support,b['skin_numeric_known']),'SKIN_SAMPLE_SUPPORT_DRIFT')
        max_skin_error=float(np.abs(expected_skin-b['native_skin_palette_order']).max())
        skin_storage="DENSE_NATIVE_NUMERIC_REPLAY"
    return dict(schema='BUSTED.IndependentNativeRigSurfaceReplay.v1',native_receipt_sha256=digest(native/'RECEIPT.json'),source_asset_sha256=receipt['source_sha256'],rig_report_sha256=digest(rig/'REPORT.json'),surface_report_sha256=digest(surface/'REPORT.json'),joints=len(node),vertices=len(v),faces=len(f),samples=len(ids),known_slr_samples=int(b['slr_numeric_known'].sum()),supported_vertices=int(support.sum()),supported_samples=int(sample_support.sum()),max_sample_xyz_error=float(np.abs(xyz-b['sample_xyz']).max()),max_joint_xyz_error=float(np.abs(a['joint_xyz']-jw[:,:3,3]).max()),max_skin_error=max_skin_error,skin_storage=skin_storage,rig_state='NUMERIC_REPLAY_PASS',numeric_replay_pass=True,canonical_semantic_frame_admission=False,role_supervision_admitted=False,teacher_admission=False,model_batch_bound=False)

def classify_review_readiness_v1(*,numeric_replay,frame_review,rig_abi):
    """Report gates only; never mint a trusted trainer registry receipt.

    A reviewed reference-coordinate frame need not be a neutral pose, but
    a historical held frame or projection parity alone is not its approval.
    Semantic, source role, skin, generation, and split gates stay separate.
    """
    reasons=[]
    if not isinstance(numeric_replay,dict) or numeric_replay.get("numeric_replay_pass") is not True:
        reasons.append("INDEPENDENT_NATIVE_REPLAY_REQUIRED")
    if (not isinstance(frame_review,dict) or frame_review.get("reference_coordinate_frame_approved") is not True
        or not isinstance(numeric_replay,dict)
        or any(not isinstance(numeric_replay.get(k),str) or frame_review.get(k)!=numeric_replay[k]
               for k in ("source_asset_sha256","native_receipt_sha256"))
        or not isinstance(frame_review.get("review_evidence_sha256"),str)
        or len(frame_review["review_evidence_sha256"])!=64
        or any(c not in "0123456789abcdef" for c in frame_review["review_evidence_sha256"])):
        reasons.append("INDEPENDENT_REFERENCE_FRAME_REVIEW_REQUIRED")
    if not isinstance(rig_abi,dict) or rig_abi.get("state")!="NUMERIC_ABI_CANDIDATE":
        reasons.append("AXIS_NUMERIC_ABI_HOLD")
    return dict(state="REVIEW_INPUTS_AVAILABLE" if not reasons else "HOLD",reasons=reasons,
        neutral_pose_admission=False,ground_contact_admission=False,teacher_admission=False,
        model_batch_bound=False,generated_conditioning_receipt_required=True)
