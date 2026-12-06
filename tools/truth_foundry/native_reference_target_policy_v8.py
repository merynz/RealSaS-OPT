"""F07 reference target inventory, not a new profile or qualification court.

A19 still owns coordinates and role indices. Limb directions are candidate
pose targets; all other edges remain measured source morphology. Eligibility
is a necessary direct-FK condition, not a solver or authored DOF proof.
"""
import numpy as np

LIMB_CHILD_ROLES=(7,8,11,12,14,15,17,18)


def reference_target_inventory_v8(scene,role_nodes,role_parents,template_xyz,rotation):
    ids=tuple(scene['node_ids']);p=tuple(scene['parent_ids']);n=len(ids)
    w=np.asarray(scene['independent_default_world'],dtype=np.float64)
    t=np.asarray(template_xyz,dtype=np.float64);r=np.asarray(rotation,dtype=np.float64)
    def need(ok):
        if not ok:raise ValueError('FACTORY_REFERENCE_TARGET_DOMAIN')
    need(n>0 and len(set(ids))==n and -1 not in ids and len(p)==n and len(role_nodes)==len(role_parents)==19
         and tuple(role_parents)==(-1,0,1,2,3,2,5,6,7,2,9,10,11,0,13,14,0,16,17)
         and w.shape==(n,4,4) and t.shape==(19,3) and r.shape==(3,3)
         and all(np.isfinite(a).all() for a in (w,t,r)) and np.allclose(r.T@r,np.eye(3),atol=1e-7,rtol=0)
         and np.linalg.det(r)>0 and all(j==-1 or j in ids for j in p)
         and all(j is None or j in ids for j in role_nodes)
         and len(set(j for j in role_nodes if j is not None))==sum(j is not None for j in role_nodes))
    row={j:i for i,j in enumerate(ids)};parent=dict(zip(ids,p));anc={}
    for j in ids:
        q=parent[j];seen={j}
        while q!=-1:
            need(q not in seen);seen.add(q);q=parent[q]
        anc[j]=seen-{j}
    def angle(a,b):
        if min(np.linalg.norm(a),np.linalg.norm(b))<=1e-12:return None
        a=a/np.linalg.norm(a);b=b/np.linalg.norm(b)
        return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)),np.dot(a,b))))
    def chord(a,b):
        if role_nodes[a] is None or role_nodes[b] is None:return None
        return w[row[role_nodes[b]],:3,3]-w[row[role_nodes[a]],:3,3]
    edges=[]
    for child in range(1,19):
        k=role_parents[child];a,b=role_nodes[k],role_nodes[child];u=chord(k,child);v=r@(t[child]-t[k]);target=child in LIMB_CHILD_ROLES
        ancestry=a is not None and b is not None and a in anc[b]
        sim=False
        if a is not None:
            h=parent[a];m=np.eye(3) if h==-1 else w[row[h],:3,:3];s=np.linalg.svd(m,compute_uv=False)
            sim=bool(np.linalg.det(m)>0 and s[-1]>1e-12 and s[0]/s[-1]<=1+1e-6)
        err=None if u is None else angle(u,v)
        edges.append(dict(child_role=child,parent_role=k,parent_node=a,child_node=b,
            purpose='LIMB_DIRECTION_CANDIDATE' if target else 'NATIVE_MORPHOLOGY_MEASUREMENT',
            direction_error_deg=err,native_ancestry=ancestry,parent_similarity=sim,
            direct_fk_candidate=bool(target and ancestry and sim and err is not None)))
    def axis_error(a,b,axis):
        u=chord(a,b);return None if u is None else angle(u,r[:,axis])
    return dict(schema='BUSTED.ReferenceTargetInventory.v8',edges=edges,
        limb_target_count=len(LIMB_CHILD_ROLES),direct_fk_candidate_count=sum(e['direct_fk_candidate'] for e in edges),
        torso_up_error_deg=axis_error(0,2,1),shoulder_span_error_deg=axis_error(6,10,0),
        authored_dof_qualified=False,canonical_pose_qualified=False,teacher_admission=False)
