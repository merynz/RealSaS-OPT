"""Exact sampled native path changes; semantic graph is not mechanical graph.

Ordered telescoping is diagnostic attribution, not unique causal attribution,
physical DOF, twist identity, or a learned target. Unknown roles stay unknown.
"""
import numpy as np
from tools.truth_foundry.native_axis_frame_motion_candidate_v1 import _rotation6d
from tools.truth_foundry.native_axis_clip_motion_candidate_v1 import sampled_clip_motion_v1


def native_role_path_motion_v1(parents, translation, rotation6d, logscale,
                               role_ids, role_parents, state_ids, reference_index=0):
    R=_rotation6d(rotation6d); T=np.asarray(translation); Ls=np.asarray(logscale)
    ids=np.asarray(role_ids); n,j=R.shape[:2]; nr=len(role_parents)
    if (len(parents)!=j or any(not isinstance(p,(int,np.integer)) or not -1<=p<k for k,p in enumerate(parents))
            or T.shape!=(n,j,3) or Ls.shape!=T.shape or any(not np.isfinite(x).all() for x in (T,Ls))
            or np.any(abs(Ls)>18) or ids.shape!=(j,) or ids.dtype.kind!='i'
            or np.any(ids< -1) or np.any(ids>=nr) or len(set(ids[ids>=0]))!=np.sum(ids>=0)
            or any(not isinstance(p,(int,np.integer)) or not -1<=p<k for k,p in enumerate(role_parents))):
        raise ValueError('NATIVE_ROLE_PATH_DOMAIN')
    S=np.exp(Ls); local=np.broadcast_to(np.eye(4),(n,j,4,4)).copy()
    local[...,:3,:3]=R*S[...,None,:];local[...,:3,3]=T
    W=local.copy()
    for k,p in enumerate(parents):
        if p>=0: W[:,k]=W[:,p]@local[:,k]
    if not np.isfinite(W).all():raise ValueError('NATIVE_ROLE_PATH_NUMERIC')
    pairs=sampled_clip_motion_v1(rotation6d,state_ids,reference_index)['consecutive']['pairs']
    a,b=np.asarray(pairs,dtype=np.int64).reshape(-1,2).T
    lookup={int(role):k for k,role in enumerate(ids) if role>=0}
    rows=[]
    for role,prox in enumerate(role_parents):
        if prox<0:continue
        row=dict(proximal_role=int(prox),distal_role=role)
        if prox not in lookup or role not in lookup:
            rows.append(dict(row,status='MISSING_ROLE'));continue
        start,end=lookup[prox],lookup[role]; path=[]; k=end
        while k>=0 and k!=start:path.append(k);k=parents[k]
        if k!=start:
            rows.append(dict(row,status='NOT_ANCESTOR'));continue
        path=tuple(reversed(path)); m=len(path)
        # All chain transforms in proximal action chart. Never flatten a
        # nonconformal product into a proper rotation or a single joint.
        rel=np.broadcast_to(np.eye(4),(n,4,4)).copy()
        for k in path:rel=rel@local[:,k]
        independent=np.linalg.solve(W[:,start],W[:,end])
        err=float(np.max(abs(rel-independent)))
        if err>1e-7:raise ValueError('NATIVE_ROLE_PATH_FK_DRIFT')
        old_suffix=[None]*(m+1);old_suffix[m]=np.broadcast_to(np.eye(4),(len(a),4,4)).copy()
        for i in range(m-1,-1,-1):old_suffix[i]=local[a,path[i]]@old_suffix[i+1]
        prefix=old_suffix[m].copy();contrib=[]
        for i,k in enumerate(path):
            # Change T, then R, then S at this action; new prefix, old suffix.
            # A different order changes attribution but not total delta.
            d=np.zeros((len(a),3,4,4)); d[:,0,:3,3]=T[b,k]-T[a,k]
            d[:,1,:3,:3]=(R[b,k]-R[a,k])*S[a,k,None,:]
            d[:,2,:3,:3]=R[b,k]*(S[b,k]-S[a,k])[:,None,:]
            contrib.append(prefix[:,None]@d@old_suffix[i+1][:,None])
            prefix=prefix@local[b,k]
        delta=np.stack(contrib,axis=1)
        actual=rel[b]-rel[a]
        rec=float(np.max(abs(delta.sum(axis=(1,2))-actual))) if len(a) else 0.
        if rec>1e-8*max(1.,float(np.max(abs(rel)))):raise ValueError('NATIVE_ROLE_PATH_TELESCOPE_DRIFT')
        rows.append(dict(row,status='PATH_OBSERVED',proximal_action=start,distal_action=end,
            path=path,intermediate_roles=tuple(int(ids[k]) for k in path[:-1]),relative_affine=rel,
            channel_delta=delta,fk_max_abs=err,delta_max_abs=rec))
    return dict(pairs=pairs,rows=rows,channel_order=('T','R','S'),
        attribution_order='PROXIMAL_TO_DISTAL_NEW_PREFIX_OLD_SUFFIX_V1',
        physical_dof_qualified=False,twist_identity_qualified=False,teacher_admission=False,training_admission=False)
