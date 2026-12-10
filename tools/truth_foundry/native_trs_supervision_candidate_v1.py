"""Same-address native TRS supervision candidate, not training admission."""
import numpy as np
import torch

from models.rss_vnext.native_local_trs_pose_v1 import factor_native_local_trs_v1, native_local_trs_skin_matrices_v1
from models.rss_vnext.native_bind_parameter_v1 import factor_bind_matrix_v1, inverse_bind_from_parameters_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from .native_reference_render_plan_v1 import array_digest_v1
from .native_source_gauge_v8 import _valid
from .native_palette_graph_v8 import project_native_palette_graph_v8


def _need(ok, reason):
    if not ok:
        raise ValueError('FACTORY_NATIVE_TRS_' + reason)


def _sha(x):
    return type(x) is str and len(x)==64 and all(c in '0123456789abcdef' for c in x)


def _replay(x, rows, cols, weights, matrices, offset):
    y=np.zeros_like(x)
    for start in range(0,len(rows),16384):
        sl=slice(start,start+16384);r=rows[sl];m=matrices[cols[sl]]
        q=np.einsum('nij,nj->ni',m[:,:3,:3],x[r])+m[:,:3,3]
        np.add.at(y,r,q*weights[sl,None])
    return y+offset


def bind_native_trs_supervision_candidate_v1(raw_candidate, *, source_worlds, independent_xyz,
        state_ids, frame_origin, frame_rotation, frame_scale, frame_review_sha256,
        independent_evaluator_sha256):
    """Construct targets from the existing F00 candidate, without granting authority.

    Source world/XYZ must come from the independent raw evaluator on the same
    native primitive order. The supplied frame is provisional until F07 review.
    Keep source CSR and graph, record the parent-first permutation, and compare
    the actual FP32 execution (including FP32 weights and accumulation).
    """
    a,i=_valid(raw_candidate)
    _need('reference_coordinate_gauge' not in i and a['support'].all(), 'RAW_DOMAIN_HOLD')
    _need(_sha(frame_review_sha256) and _sha(independent_evaluator_sha256), 'EVIDENCE_PIN_HOLD')
    w=np.asarray(source_worlds,dtype=np.float64);y=np.asarray(independent_xyz,dtype=np.float64)
    x=np.asarray(a['bind_vertices'],dtype=np.float64);pal=np.asarray(a['palette_node_ids']);p=a['parent_ids']
    _need(w.ndim==4 and w.shape[1:]==a['default_world_raw'].shape and 1<=len(w)<=4096
          and y.shape==(len(w),len(x),3) and np.isfinite(w).all() and np.isfinite(y).all()
          and np.max(abs(w[0]-a['default_world_raw']))<=1e-8
          and np.all(w[...,3,:]==[0.,0.,0.,1.]), 'SOURCE_STATE_HOLD')
    _need(type(state_ids) is tuple and len(state_ids)==len(w) and len(set(state_ids))==len(w)
          and all(type(k) is str and k for k in state_ids), 'STATE_ADDRESS_HOLD')
    o=np.asarray(frame_origin,dtype=np.float64);R=np.asarray(frame_rotation,dtype=np.float64);s=frame_scale
    _need(o.shape==(3,) and R.shape==(3,3) and np.isfinite(o).all() and np.isfinite(R).all()
          and np.allclose(R.T@R,np.eye(3),atol=1e-7,rtol=0) and np.linalg.det(R)>0
          and type(s) in (int,float) and np.isfinite(s) and s>0, 'FRAME_HOLD')
    graph=project_native_palette_graph_v8(p,pal);order=np.asarray(graph['axis_nodes'],dtype=np.int64)
    perm=np.argsort(np.asarray(graph['palette_to_axis'],dtype=np.int64));parents=tuple(graph['axis_parents'])
    ip=a['indptr'];rows=np.repeat(np.arange(len(x)),np.diff(ip));cols=a['columns'];weights=a['weights']
    # A single common input scale from authored skin support, not object charts or bbox.
    authored=np.zeros(len(x),dtype=bool)
    for rec in i['primitive_records']:
        if rec['skin'] is not None:
            v=rec['vertex_start'];authored[v:v+rec['vertex_count']]=True
    active=np.unique(cols[authored[rows]])
    _need(len(active)>0, 'AUTHORED_SKIN_SUPPORT_HOLD')
    ib=a['inverse_bind'];action=w[0,pal]@ib;det=np.linalg.det(action[active,:3,:3])
    _need(np.all(det>0), 'SOURCE_ACTION_DETERMINANT_HOLD')
    C=float(np.median(np.cbrt(det))/s);T=np.eye(4);T[:3,:3]=R.T/s
    W=T@w[:,order];node_scale=np.cbrt(np.linalg.det(W[0,:,:3,:3]))
    _need(np.all(np.isfinite(node_scale)) and np.all(node_scale>0) and np.isfinite(C) and C>0,'GAUGE_HOLD')
    D=np.tile(np.eye(4),(len(order),1,1));D[:,:3,:3]*=node_scale[:,None,None]
    W=W@np.linalg.inv(D);I=D@ib[perm]@np.diag([1/C,1/C,1/C,1.]);I[:,3]=[0,0,0,1]
    x=x*C;cols=np.asarray(graph['palette_to_axis'],dtype=np.int64)[cols];offset=-R.T@o/s
    # Remap columns but preserve source CSR ordering and each coefficient.
    v=factor_native_local_trs_v1(torch.from_numpy(W),parents)
    bt=torch.linalg.inv(torch.from_numpy(I));bt[:,3]=bt.new_tensor([0,0,0,1]);bp=factor_bind_matrix_v1(bt)
    f32=weights.astype(np.float32)
    _need(np.all(f32>0) and np.max(abs(f32.astype(np.float64)-weights))<=1e-7,'WEIGHT_CAST_HOLD')
    with torch.no_grad():
        m=native_local_trs_skin_matrices_v1(parents,**v,inverse_bind=inverse_bind_from_parameters_v1(bp)).numpy()
        mf=native_local_trs_skin_matrices_v1(parents,**{k:t.float() for k,t in v.items()},inverse_bind=inverse_bind_from_parameters_v1(bp.float())).numpy()
    yf=(y-o)@R/s;errors=[];xf=x.astype(np.float32);of=offset.astype(np.float32)
    for n in range(len(w)):
        e0=float(np.linalg.norm(_replay(x,rows,cols,weights,m[n],offset)-yf[n],axis=1).max())
        e1=float(np.linalg.norm(_replay(xf,rows,cols,f32,mf[n],of).astype(np.float64)-yf[n],axis=1).max())
        errors.append([e0,e1])
    errors=np.asarray(errors);_need(np.isfinite(errors).all(),'NUMERIC_HOLD')
    arrays=dict(bind_vertices=x,faces=a['faces'].copy(),native_vertex_rows=a['native_vertex_rows'].copy(),
        native_face_ids=a['native_face_ids'].copy(),primitive_owner=a['primitive_owner'].copy(),
        indptr=ip.copy(),columns=cols,weights=weights.copy(),node_ids=order,parents=np.array(parents),
        bind_parameters=bp.numpy(),inverse_bind=I,reference_xyz=yf[0].copy(),posed_xyz=yf,
        output_origin_offset=offset,node_scale=node_scale,input_scale=np.array(C),
        replay_error=errors,**{k:t.numpy() for k,t in v.items()})
    ident=dict(schema='BUSTED.NativeTRSSupervisionCandidate.v1',source_candidate_sha256=raw_candidate['candidate_sha256'],
        source_asset_sha256=i['source_asset_sha256'],state_ids=list(state_ids),source_worlds_sha256=array_digest_v1(w),
        independent_xyz_sha256=array_digest_v1(y),independent_evaluator_sha256=independent_evaluator_sha256,
        frame_review_sha256=frame_review_sha256,frame_origin=o.tolist(),frame_rotation=R.tolist(),frame_scale=s,
        source_graph=graph,arrays={k:array_digest_v1(z) for k,z in arrays.items()},
        max_fp64_error=float(errors[:,0].max()),max_fp32_error=float(errors[:,1].max()),
        sampled_replay_within_existing_reference_tolerance=bool(errors.max()<=2e-5),
        reference_frame_qualified=False,source_rights_qualified=False,teacher_admission=False)
    return dict(identity=ident,candidate_sha256=digest_json(ident),arrays=arrays,teacher_admission=False)
