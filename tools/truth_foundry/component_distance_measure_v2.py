"""Exact triangle-union UDF diagnostics, including degenerate triangles.
No weld, no signed distance, no training admission. Reference frame only.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def triangle_union_udf(points, triangles, *, pair_budget=32768):
    q, t = np.asarray(points, dtype=np.float64), np.asarray(triangles, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 3 or not len(q) or t.ndim != 3 or t.shape[1:] != (3, 3) or not len(t) or not np.isfinite(q).all() or not np.isfinite(t).all() or type(pair_budget) is not int or pair_budget < 1:
        raise ValueError('UDF_INPUT_DOMAIN')
    out = np.full(len(q), np.inf)
    ts = min(len(t), max(1, int(pair_budget**.5)))
    qs = max(1, pair_budget // ts)
    for i in range(0, len(t), ts):
        a,b,c = t[i:i+ts].transpose(1,0,2)
        ab,ac = b-a,c-a
        n = np.cross(ab,ac)
        nn = np.einsum('ij,ij->i',n,n)
        for j in range(0,len(q),qs):
            p = q[j:j+qs,None,:]
            best = np.full((len(p),len(a)),np.inf)
            for x,y in ((a,b),(b,c),(c,a)):
                d=y-x
                dd=np.einsum('ij,ij->i',d,d)
                rel=p-x
                u=np.divide(np.einsum('qti,ti->qt',rel,d),dd,out=np.zeros(best.shape),where=dd>0).clip(0,1)
                delta=rel-u[...,None]*d
                best=np.minimum(best,np.einsum('qti,qti->qt',delta,delta))
            # Project to plane, accept only inside all three oriented half planes.
            rel=p-a
            h=np.einsum('qti,ti->qt',rel,n)
            ratio=np.divide(h,nn,out=np.zeros_like(h),where=nn>0)
            projected=p-ratio[...,None]*n
            inside=np.broadcast_to(nn>0,best.shape).copy()
            for x,y in ((a,b),(b,c),(c,a)):
                side=np.einsum('qti,ti->qt',np.cross(y-x,projected-x),n)
                inside &= side >= 0
            best=np.minimum(best,np.where(inside,h*ratio,np.inf))
            out[j:j+len(p)]=np.minimum(out[j:j+len(p)],best.min(axis=1))
    if not np.isfinite(out).all():
        raise ValueError('UDF_NONFINITE')
    return np.sqrt(np.maximum(out,0))


def measure(summary_path, actor_dir, actor, *, global_queries=128, pair_budget=32768):
    root=Path(actor_dir)
    summary=json.loads(Path(summary_path).read_text())
    rows=[r for r in summary['rows'] if r['actor']==actor]
    if len(rows)!=1 or summary.get('teacher_admission') is not False:
        raise ValueError('UDF_COMPONENT_SUMMARY_SCOPE')
    row=rows[0]
    if row.get('teacher_admission') is not False or row.get('signed_field_admission') is not False:
        raise ValueError('UDF_CANDIDATE_REQUIRED')
    for n in ('FACE_DOMAINS.npz','DOMAINS.json'):
        if sha(root/n)!=row['files'][n]: raise ValueError('UDF_COMPONENT_HASH')
    if sha(root/'RECEIPT.json')!=row['native_receipt_sha256']:
        raise ValueError('UDF_NATIVE_RECEIPT_HASH')
    receipt=json.loads((root/'RECEIPT.json').read_text())
    if any(receipt[k]!=row[k] for k in ('source_sha256','scene_sha256','decision_sha256')) or sha(root/'NATIVE_GEOMETRY.npz')!=receipt['files']['NATIVE_GEOMETRY.npz']:
        raise ValueError('UDF_NATIVE_GEOMETRY_HASH')
    with np.load(root/'NATIVE_GEOMETRY.npz',allow_pickle=False) as g, np.load(root/'FACE_DOMAINS.npz',allow_pickle=False) as d:
        v=g['vertices_reference_yup']; f=g['triangles']; nf=g['native_face_ids']; sel=d['native_face_ids']; ids=d['geometric_domain_candidate_id']; native_shell=d['selected_indexed_shell']
        if len(np.unique(nf))!=len(nf) or len(np.unique(sel))!=len(sel) or set(sel.tolist())!=set(g['selected_face_ids'].tolist()) or d['trainer_mask'].any() or g['trainer_mask'].any(): raise ValueError('UDF_FACE_SCOPE')
        pos={int(x):i for i,x in enumerate(nf)}; ix=np.array([pos[int(x)] for x in sel]); faces=f[ix]
        pairs=np.unique(np.column_stack((g['indexed_component'][ix],native_shell)),axis=0)
        same_partition=len(pairs)==len(np.unique(pairs[:,0]))==len(np.unique(pairs[:,1]))
        if len(sel)!=row['selected_faces'] or not same_partition or len(np.unique(ids))!=row['conservative_domain_candidates'] or not np.isfinite(v).all() or faces.min()<0 or faces.max()>=len(v): raise ValueError('UDF_NATIVE_LINEAGE')
    groups=np.unique(ids); report=json.loads((root/'DOMAINS.json').read_text()); by_id={r['domain']:r for r in report}
    if len(report)!=len(by_id) or set(by_id)!=set(groups.tolist()): raise ValueError('UDF_DOMAIN_SCOPE')
    tri=v[faces]; lo=tri.min(axis=(0,1)); hi=tri.max(axis=(0,1)); scale=np.linalg.norm(hi-lo)
    if not scale>0 or type(global_queries) is not int or global_queries<1: raise ValueError('UDF_QUERY_DOMAIN')
    rng=np.random.default_rng(0); queries=[rng.uniform(lo-.05*scale,hi+.05*scale,size=(global_queries,3))]
    per=[]; degenerate=[]
    for cid in groups:
        ix=ids==cid; t=tri[ix]; r=by_id[int(cid)]
        if len(t)!=r['faces'] or len(np.unique(native_shell[ix]))!=r['native_shells'] or r['signed_teacher_admission'] is not False: raise ValueError('UDF_DOMAIN_LINEAGE')
        area2=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1); degenerate.append(int((area2==0).sum()))
        j=int(np.argmax(area2)); center=t[j].mean(0); n=np.cross(t[j,1]-t[j,0],t[j,2]-t[j,0]); norm=np.linalg.norm(n)
        offset=(n/norm if norm>0 else np.array([1.,0.,0.]))*.001*scale
        queries.append(np.stack((center,center+offset))); per.append(t)
    query=np.concatenate(queries); udf=np.stack([triangle_union_udf(query,t,pair_budget=pair_budget) for t in per])
    return dict(query_reference_yup=query,candidate_ids=groups,udf_reference_units=udf,measurement_mask=np.ones_like(udf,dtype=bool),trainer_mask=np.zeros_like(udf,dtype=bool),signed_mask=np.zeros_like(udf,dtype=bool),degenerate_face_counts=np.array(degenerate)),dict(actor=actor,source_sha256=row['source_sha256'],scene_sha256=row['scene_sha256'],native_receipt_sha256=row['native_receipt_sha256'],component_summary_sha256=sha(summary_path),native_geometry_sha256=receipt['files']['NATIVE_GEOMETRY.npz'],candidate_count=len(groups),selected_faces=len(sel),query_count=len(query),pair_count=int(udf.size),degenerate_faces=sum(degenerate),frame='NATIVE_REFERENCE_YUP_NOT_CANONICAL_ADMITTED',teacher_admission=False,signed_field_admission=False,domain_admission=False)
