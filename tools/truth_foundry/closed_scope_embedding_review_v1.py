"""Conservative numeric closed-scope embedding review, never admission.

Use the existing compiler SAT intersection court. Only an independently
reviewed scope may later acquire signed supervision. Bounded workload
failure preserves the scope as unsigned, never removes faces.
"""
import numpy as np
import trimesh
from .native_surface_scope_v4 import need


def closed_scope_embedding_review_v1(vertices,faces,*,max_faces=20000,max_candidate_pairs=2000000,backend='cpu'):
    from compiler.realsas_compiler_core.dynamic_geometry_integrity_v2 import (
        unexpected_intersection_pairs,triangles_intersect_sat,
    )
    from compiler.realsas_compiler_core.types import QualificationError
    need(backend in ('cpu','cuda'),'SCOPE_BACKEND')
    if backend=='cuda':
        from functools import partial
        from .scope_intersection_tensor_v1 import unexpected_intersection_pairs_tensor_v1
        unexpected_intersection_pairs=partial(unexpected_intersection_pairs_tensor_v1,device='cuda')
    v,f=np.asarray(vertices,dtype=np.float64),np.asarray(faces)
    need(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all()
         and f.ndim==2 and f.shape[1]==3 and f.dtype.kind in "iu"
         and len(f)>0 and f.min()>=0 and f.max()<len(v)
         and type(max_faces) is int and max_faces>0
         and type(max_candidate_pairs) is int and max_candidate_pairs>0,"CLOSED_EMBEDDING_DOMAIN")
    if len(f)>max_faces:
        return dict(numeric_clear=False,state="WORK_BUDGET_HOLD",faces=len(f),teacher_admission=False)
    used,inverse=np.unique(f,return_inverse=True)
    local=v[used];tri=inverse.reshape(-1,3)
    span=float(np.linalg.norm(np.ptp(local,axis=0)))
    need(span>0,"CLOSED_EMBEDDING_ZERO_EXTENT")
    xyz=(local-local.mean(0))/span
    mesh=trimesh.Trimesh(vertices=xyz,faces=tri,process=False)
    if not mesh.is_volume or not (mesh.area_faces>0).all():
        return dict(numeric_clear=False,state="NOT_CLOSED_ORIENTED_VOLUME",faces=len(f),teacher_admission=False)
    # A closed edge-manifold can still have disconnected vertex links.
    links=[{} for _ in xyz]
    for a,b,c in tri:
        for x,y,z in ((a,b,c),(b,c,a),(c,a,b)):
            links[x].setdefault(y,set()).add(z)
            links[x].setdefault(z,set()).add(y)
    bad=0
    for graph in links:
        if not graph or any(len(adj)!=2 for adj in graph.values()):
            bad+=1;continue
        seen=set();stack=[next(iter(graph))]
        while stack:
            a=stack.pop()
            if a in seen:continue
            seen.add(a);stack.extend(graph[a]-seen)
        bad+=len(seen)!=len(graph)
    if bad:
        return dict(numeric_clear=False,state="VERTEX_LINK_HOLD",bad_vertex_links=int(bad),faces=len(f),teacher_admission=False)
    if len(np.unique(np.sort(tri,axis=1),axis=0))!=len(tri):
        return dict(numeric_clear=False,state="DUPLICATE_FACE_HOLD",faces=len(f),teacher_admission=False)
    try:
        pairs=unexpected_intersection_pairs(vertices=xyz,faces=tri,tolerance=1e-9,
            shared_contact_exclusion_fraction=1e-6,max_candidate_pairs=max_candidate_pairs)
        zero=[];ambiguous=[]
        for i,j in pairs:
            a,b=xyz[tri[i]],xyz[tri[j]]
            if set(tri[i]).intersection(tri[j]):
                ac,bc=a.mean(0),b.mean(0)
                a=ac+(1-1e-6)*(a-ac);b=bc+(1-1e-6)*(b-bc)
            (zero if triangles_intersect_sat(a,b,tolerance=0.) else ambiguous).append((i,j))
    except (QualificationError,ValueError,RuntimeError) as exc:
        return dict(numeric_clear=False,state="INTERSECTION_NUMERIC_OR_BUDGET_HOLD",
            reason=str(exc),faces=len(f),teacher_admission=False,exact_embedding_proven=False)
    state=("NO_INTERSECTION_DETECTED" if not pairs else
           "INTERSECTION_HOLD" if zero else "CONTACT_TOLERANCE_HOLD")
    return dict(numeric_clear=not bool(pairs),state=state,
        faces=len(f),intersection_pairs=len(pairs),zero_tolerance_pairs=len(zero),
        tolerance_only_pairs=len(ambiguous),face_pair_examples=[list(x) for x in pairs[:16]],
        max_candidate_pairs=max_candidate_pairs,bad_vertex_links=0,
        normalized_tolerance=1e-9,adjacent_contraction_fraction=1e-6,
        exact_embedding_proven=False,teacher_admission=False)
