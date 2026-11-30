"""Count-independent hybrid distance supervision, in native reference units.

An independently reviewed closed domain must consist of disjoint valid solids.
All other selected source triangles remain in the unsigned complement, not
automatically classified OPEN. No welding, mesh repair, or sign for unknowns.
This is numeric candidate evidence, never authority or a model checkpoint.
"""
from __future__ import annotations
import numpy as np
import trimesh
from .source_surface_v3 import require
from .component_distance_measure_v2 import triangle_union_udf
from .native_field_audit_v3 import winding


def measure_hybrid_domain_v3(vertices,faces,selected,closed_groups,queries,*,pair_budget=32768):
    v,f,q=np.asarray(vertices),np.asarray(faces),np.asarray(queries)
    selected=np.asarray(selected)
    require(v.ndim==2 and v.shape[1]==3 and len(v)>0 and np.isfinite(v).all()
            and f.ndim==2 and f.shape[1]==3 and f.dtype.kind in "iu"
            and len(f)>0 and f.min()>=0 and f.max()<len(v)
            and selected.shape==(len(f),) and selected.dtype==np.bool_ and selected.any()
            and q.ndim==2 and q.shape[1]==3 and len(q)>0 and np.isfinite(q).all()
            and type(pair_budget) is int and pair_budget>0,"HYBRID_NATIVE_DOMAIN")
    covered=np.zeros(len(f),bool)
    bounds=[]
    for mask in closed_groups:
        mask=np.asarray(mask)
        require(mask.dtype==np.bool_ and mask.shape==selected.shape and mask.any()
                and not (mask&~selected).any() and not (mask&covered).any(),
                "HYBRID_CLOSED_FACE_PARTITION")
        mesh=trimesh.Trimesh(vertices=v,faces=f[mask],process=False)
        mesh.remove_unreferenced_vertices()
        require(mesh.is_volume and np.isfinite(mesh.volume) and mesh.volume>0
                and (mesh.area_faces>0).all() and len(mesh.split(only_watertight=False))==1,
                "HYBRID_CLOSED_LEAF_INVALID")
        # Strict AABB separation is sufficient, not necessary. Reject
        # ambiguous overlapping/nested assemblies rather than fabricate SDF.
        require(all(np.any((mesh.bounds[1]<b[0])|(b[1]<mesh.bounds[0])) for b in bounds),
                "HYBRID_CLOSED_ASSEMBLY_OVERLAP_UNPROVED")
        bounds.append(mesh.bounds.copy())
        covered|=mask
    complement=selected&~covered
    require(np.array_equal(covered|complement,selected),"HYBRID_SELECTED_FACE_COVERAGE")
    total=triangle_union_udf(q,v[f[selected]],pair_budget=pair_budget)
    closed_sdf=np.zeros(len(q),np.float64); closed_valid=np.zeros(len(q),bool)
    unsigned=np.zeros(len(q),np.float64); unsigned_valid=np.zeros(len(q),bool)
    if covered.any():
        triangles=v[f[covered]].astype(np.float64)
        distance=triangle_union_udf(q,triangles,pair_budget=pair_budget)
        ts=min(len(triangles),max(1,int(pair_budget**.5)))
        qs=max(1,pair_budget//ts)
        wind=np.concatenate([sum(winding(q[i:i+qs],triangles[j:j+ts])
                                 for j in range(0,len(triangles),ts))
                             for i in range(0,len(q),qs)])
        inside=np.abs(wind-1)<1e-5; outside=np.abs(wind)<1e-5
        closed_valid=(inside|outside)&(distance>1e-12)
        closed_sdf[closed_valid]=np.where(inside[closed_valid],
                                          -distance[closed_valid],distance[closed_valid])
        # The zero level is not an inside/outside classification label.
        require((closed_sdf<0).any() and (closed_sdf>0).any(),"HYBRID_CLOSED_BOTH_SIGNS_REQUIRED")
    if complement.any():
        unsigned=triangle_union_udf(q,v[f[complement]],pair_budget=pair_budget)
        unsigned_valid[:]=True
    if covered.any() and complement.any():
        check=closed_valid&unsigned_valid
        residual=np.max(np.abs(total[check]-np.minimum(np.abs(closed_sdf[check]),unsigned[check])))
    elif covered.any():
        residual=np.max(np.abs(total[closed_valid]-np.abs(closed_sdf[closed_valid])))
    else:
        residual=np.max(np.abs(total-unsigned))
    require(residual<=1e-10*max(1.,float(total.max())),"HYBRID_DISTANCE_UNION_CONTRADICTION")
    return dict(query_reference_yup=q,global_udf=total,global_numeric_valid=np.ones(len(q),bool),
                closed_sdf=closed_sdf,closed_numeric_candidate=closed_valid,
                unsigned_complement_udf=unsigned,unsigned_complement_numeric_valid=unsigned_valid,
                closed_face_mask=covered,unsigned_complement_face_mask=complement,
                trainer_mask=np.zeros(len(q),bool)),dict(
                    selected_faces=int(selected.sum()),closed_faces=int(covered.sum()),
                    unsigned_complement_faces=int(complement.sum()),
                    closed_leaf_count=len(bounds),queries=len(q),
                    negative=int((closed_sdf<0).sum()),positive=int((closed_sdf>0).sum()),
                    union_max_abs=float(residual),teacher_admission=False,
                    signed_field_admission=False,closed_self_intersection_independently_verified=False)
