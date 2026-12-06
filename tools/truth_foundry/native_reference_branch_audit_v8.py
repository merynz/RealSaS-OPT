"""F07 branching-angle diagnostic; never a canonical pose qualification.

One proper rotation preserves mutual angles. Fixed child offsets directly
under a branch, possibly followed by zero-offset helpers, cannot be made to
match a template's different angles by rotating those helpers. This is a
conditional FK invariant, not an assertion about all authored constraints.
"""
from itertools import combinations
import numpy as np


def audit_reference_branch_angles_v8(scene, role_nodes, role_parents, template_xyz):
    ids=tuple(scene['node_ids']); parents=tuple(scene['parent_ids']);
    x=np.asarray(scene['source_local'],dtype=np.float64)
    w=np.asarray(scene['independent_default_world'],dtype=np.float64)
    t=np.asarray(template_xyz,dtype=np.float64); n=len(ids); k=len(role_nodes)
    if (len(parents)!=n or len(set(ids))!=n or -1 in ids or len(role_parents)!=k
            or t.shape!=(k,3) or x.shape!=w.shape or x.shape!=(n,4,4)
            or not all(np.isfinite(v).all() for v in (x,w,t))
            or any(p!=-1 and p not in ids for p in parents)
            or any(p!=-1 and not 0<=p<i for i,p in enumerate(role_parents))
            or any(v is not None and v not in ids for v in role_nodes)
            or len(set(v for v in role_nodes if v is not None))!=sum(v is not None for v in role_nodes)):
        raise ValueError('FACTORY_REFERENCE_BRANCH_DOMAIN')
    row={j:i for i,j in enumerate(ids)}; par=dict(zip(ids,parents))
    for j in ids:
        seen=set(); u=j
        while u!=-1:
            if u in seen:raise ValueError('FACTORY_REFERENCE_BRANCH_CYCLE')
            seen.add(u);u=par[u]
        expected=x[row[j]] if par[j]==-1 else w[row[par[j]]]@x[row[j]]
        if np.max(np.abs(expected-w[row[j]]))>1e-8:
            raise ValueError('FACTORY_REFERENCE_BRANCH_WORLD_DRIFT')
    def path(a,b):
        result=[];u=b
        while u!=-1 and u!=a:
            result.append(u);u=par[u]
        return result[::-1] if u==a else None
    def angle(a,b):
        na,nb=np.linalg.norm(a),np.linalg.norm(b)
        if min(na,nb)<=1e-12:return None
        return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b)))
    groups=[]
    for i,a in enumerate(role_nodes):
        if a is None:continue
        children=[j for j,p in enumerate(role_parents) if p==i and role_nodes[j] is not None]
        if len(children)<2:continue
        paths={j:path(a,role_nodes[j]) for j in children}
        fixed={j:p is not None and bool(p) and all(np.array_equal(x[row[v],:3,3],np.zeros(3)) for v in p[1:]) for j,p in paths.items()}
        edges=[]
        for j,h in combinations(children,2):
            sa=w[row[role_nodes[j]],:3,3]-w[row[a],:3,3];sb=w[row[role_nodes[h]],:3,3]-w[row[a],:3,3]
            alpha,beta=angle(sa,sb),angle(t[j]-t[i],t[h]-t[i])
            mismatch=None if alpha is None or beta is None else abs(alpha-beta)
            edges.append(dict(child_roles=[j,h],source_angle_deg=alpha,template_angle_deg=beta,
                single_rotation_max_direction_error_lower_bound_deg=None if mismatch is None else mismatch/2,
                fixed_direct_offsets_under_rotation=bool(fixed[j] and fixed[h]),
                exact_group_rotation_incompatible=mismatch is not None and mismatch>1e-4))
        groups.append(dict(parent_role=i,parent_node=a,children=children,
            native_paths={str(j):paths[j] for j in children},pairs=edges))
    return dict(schema='BUSTED.ReferenceBranchAngleAudit.v8',groups=groups,
        role_review_qualified=False,authored_dof_qualified=False,canonical_pose_qualified=False,
        teacher_admission=False)
