"""Private source geometry identity obstruction, not a weld or admission.

Exact coincident faces can have opposite oriented normals. Near-coincident
vertices can have different native joint mass. Both cases survive scalar UDF
supervision and must not be silently collapsed by extraction or skin binding.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from .source_surface_v3 import build, load_npz, require, sha


def audit_identity(v, f, shells, face_ids, weights, *, radius=1e-7,
                   weight_tol=1e-6, pair_budget=2_000_000):
    v, f, shells, face_ids = map(np.asarray, (v, f, shells, face_ids))
    require(v.ndim == 2 and v.shape[1] == 3 and np.isfinite(v).all()
            and f.ndim == 2 and f.shape[1] == 3 and len(f)>0
            and f.dtype.kind in 'iu' and f.min()>=0 and f.max()<len(v)
            and shells.shape==face_ids.shape==(len(f),)
            and len(np.unique(face_ids))==len(f) and len(weights)==len(v)
            and np.isfinite(radius) and radius>0 and np.isfinite(weight_tol)
            and weight_tol>=0 and type(pair_budget) is int and pair_budget>0,
            'IDENTITY_INPUT_DOMAIN')
    _, position = np.unique(v, axis=0, return_inverse=True)
    position = position.reshape(-1)
    groups = defaultdict(list)
    for i, tri in enumerate(f):
        groups[tuple(sorted(position[tri].tolist()))].append(i)
    normal = np.cross(v[f[:,1]]-v[f[:,0]], v[f[:,2]]-v[f[:,0]])
    norm = np.linalg.norm(normal, axis=1)
    opposite=[]; same=[]; degenerate_pairs=0; checked=0
    for ids in groups.values():
        for j, a in enumerate(ids):
            for b in ids[j+1:]:
                checked+=1
                require(checked<=pair_budget, 'IDENTITY_PAIR_RESOURCE_HOLD')
                if not (norm[a]>0 and norm[b]>0):
                    degenerate_pairs+=1
                    continue
                cosine=float(np.dot(normal[a],normal[b])/(norm[a]*norm[b]))
                row=[int(face_ids[a]),int(face_ids[b]),bool(shells[a]!=shells[b])]
                if cosine < -1+1e-8: opposite.append(row)
                elif cosine > 1-1e-8: same.append(row)
    # Use bounded per-vertex neighborhoods, not an unbounded dense pair tensor.
    active=np.unique(f); tree=cKDTree(v[active]); mismatch=[]; unknown=0
    near=exact=exact_mismatch=0
    for i, a in enumerate(active):
        for k in tree.query_ball_point(v[a],radius):
            if k<=i: continue
            checked+=1
            require(checked<=pair_budget, 'IDENTITY_PAIR_RESOURCE_HOLD')
            b=active[k]; distance=float(np.linalg.norm(v[a]-v[b]))
            if distance==0: exact+=1
            else: near+=1
            wa,wb=weights[a],weights[b]
            if wa is None or wb is None:
                unknown+=1
                continue
            delta=sum(abs(wa.get(j,0.)-wb.get(j,0.)) for j in wa.keys()|wb.keys())
            if delta>weight_tol:
                if distance==0: exact_mismatch+=1
                mismatch.append([int(a),int(b),distance,float(delta)])
    near_bad=[r for r in mismatch if r[2]>0]
    report=dict(selected_faces=len(f),exact_triangle_duplicate_groups=sum(len(x)>1 for x in groups.values()),
                opposite_face_pairs=len(opposite),opposite_cross_shell_pairs=sum(r[2] for r in opposite),
                same_orientation_face_pairs=len(same),degenerate_duplicate_pairs=degenerate_pairs,
                exact_vertex_pairs=exact,near_distinct_vertex_pairs=near,unknown_weight_pairs=unknown,
                exact_skin_mismatch_pairs=exact_mismatch,near_skin_mismatch_pairs=len(near_bad),
                max_skin_l1=max((r[3] for r in mismatch),default=0.),
                min_near_skin_mismatch_distance=min((r[2] for r in near_bad),default=None),
                radius_reference_units=radius,weight_l1_tolerance=weight_tol,checked_pairs=checked,
                weld_authority=False,teacher_admission=False)
    return report,dict(opposite_face_pairs=opposite,same_orientation_face_pairs=same,skin_mismatch_pairs=mismatch)


def audit_actor(root, *, radius=1e-7):
    require(os.environ.get('GITHUB_ACTIONS')!='true','IDENTITY_PRIVATE_WORKER_ONLY')
    root=Path(root).resolve()
    # Verify immutable receipt, primitive/palette/skin simplex and selected face domain.
    a, source=build(root)
    g=load_npz(root/'NATIVE_GEOMETRY.npz'); s=load_npz(root/'NATIVE_SKIN.npz')
    v=g['vertices_reference_yup']; weights=[None]*len(v)
    for row in json.loads((root/'ADDRESS_TABLE.json').read_text()):
        if row.get('skin') is None or row['skin']==-1: continue
        prefix=row['prefix']; j=s[prefix+'_joint_native_nodes']; w=s[prefix+'_weight_normalized']
        for i,(ji,wi) in enumerate(zip(j,w),row['vertex_start']):
            d={}
            for node,weight in zip(ji,wi):
                if weight>0: d[int(node)]=d.get(int(node),0.)+float(weight)
            if d: weights[i]=d
    selected=a['selected']
    report,witness=audit_identity(v,a['triangles'][selected],a['indexed_component'][selected],
                                  a['native_face_ids'][selected],weights,radius=radius)
    return dict(schema='BUSTED.SurfaceIdentityCourt.v1',source_receipt_sha256=source['native_receipt_sha256'],
                operator_sha256=sha(__file__),report=report,witness=witness)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('actor_dir',type=Path); p.add_argument('--radius',type=float,default=1e-7)
    a=p.parse_args(); print(json.dumps(audit_actor(a.actor_dir,radius=a.radius),indent=2))
