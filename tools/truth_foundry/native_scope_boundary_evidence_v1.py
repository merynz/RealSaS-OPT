"""Boundary witnesses, not automatic OPEN labels or scope-join authority."""
from collections import defaultdict
import numpy as np
from .native_surface_scope_v4 import need

def scope_boundary_evidence_v1(vertices,working_faces,scope):
    v=np.asarray(vertices);f=np.asarray(working_faces)
    groups=np.asarray(scope["scope_candidate"]);ids=np.asarray(scope["native_face_ids"])
    need(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all()
         and f.shape==(len(groups),3) and f.dtype.kind in "iu" and len(f)>0
         and f.min()>=0 and f.max()<len(v) and ids.shape==groups.shape
         and len(np.unique(ids))==len(ids),"SCOPE_BOUNDARY_DOMAIN")
    _,position=np.unique(v,axis=0,return_inverse=True)
    position=position.reshape(-1)
    geo=defaultdict(list)
    for i,(a,b,c) in enumerate(f):
        for u,w in ((a,b),(b,c),(c,a)):
            geo[tuple(sorted((int(position[u]),int(position[w]))))].append((int(groups[i]),int(ids[i])))
    rows={}
    order=np.argsort(groups,kind="stable");sorted_groups=groups[order]
    for k in np.unique(groups):
        ix=order[np.searchsorted(sorted_groups,k,"left"):np.searchsorted(sorted_groups,k,"right")]
        faces=f[ix]
        edges=np.sort(np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1)
        e,n=np.unique(edges,axis=0,return_counts=True);border=e[n==1]
        _,degree=np.unique(border,return_counts=True)
        cross=same=amb=0;examples=[]
        for a,b in border:
            neighbors=geo[tuple(sorted((int(position[a]),int(position[b]))))]
            other=[(g,i) for g,i in neighbors if g!=k]
            cross+=bool(other);same+=len(neighbors)>1 and not other;amb+=len(neighbors)>2
            if other and len(examples)<16:
                examples.append(dict(working_edge=[int(a),int(b)],neighbor_scope_faces=[list(x) for x in other[:16]]))
        rows[int(k)]=dict(boundary_edges=len(border),nonmanifold_edges=int((n>2).sum()),
            boundary_degree_two=bool(len(border) and (degree==2).all() and not (n>2).any()),
            cross_scope_boundary_edges=cross,same_scope_unjoined_boundary_edges=same,
            ambiguous_boundary_edges=amb,cross_scope_examples=examples,
            open_domain_admission=False,scope_join_authority=False)
    return rows
