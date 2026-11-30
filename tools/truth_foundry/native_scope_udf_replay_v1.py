"""Independent scale-conditioned unsigned distance replay of scoped archives.

Never grants domain, sign, canonical or rights admission. No source discovery
or writes into native/factory directories. Trimesh's absolute region-test
tolerance is unsafe on very small triangles in canonical coordinates.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
from .native_surface_scope_v4 import sha,load,need
from .native_field_audit_v3 import selected_geometry


def _rational_triangle_reference(points, triangle):
    """Exact binary-input rational squared distance, including collapsed faces.

    Only used on ill-conditioned faces. No producer kernel or region tolerance.
    Final sqrt is rounded to float64; all active-set decisions are rational.
    """
    from fractions import Fraction
    from math import sqrt
    vec=lambda x: tuple(Fraction(float(y)) for y in x)
    sub=lambda a,b: tuple(x-y for x,y in zip(a,b))
    dot=lambda a,b: sum(x*y for x,y in zip(a,b))
    a,b,c=map(vec,triangle)
    e,f=sub(b,a),sub(c,a)
    ee,ef,ff=dot(e,e),dot(e,f),dot(f,f)
    det=ee*ff-ef*ef
    edges=[(x,sub(y,x)) for x,y in ((a,b),(b,c),(c,a))]
    result=[]
    for raw in points:
        q=vec(raw);w=sub(q,a);ww=dot(w,w)
        candidates=[]
        for origin,d in edges:
            z=sub(q,origin);dd=dot(d,d)
            t=max(Fraction(0),min(Fraction(1),dot(z,d)/dd)) if dd else Fraction(0)
            r=tuple(x-t*y for x,y in zip(z,d))
            candidates.append(dot(r,r))
        if det>0:
            we,wf=dot(w,e),dot(w,f)
            u=(we*ff-wf*ef)/det
            v=(wf*ee-we*ef)/det
            if u>=0 and v>=0 and u+v<=1:
                candidates.append(ww-u*we-v*wf)
        result.append(sqrt(float(min(candidates))))
    return np.asarray(result,np.float64)


def normalized_triangle_union_reference_v1(points,triangles,*,pair_budget=32768):
    q,t=np.asarray(points,np.float64),np.asarray(triangles,np.float64)
    need(q.ndim==2 and q.shape[1]==3 and len(q)>0
        and t.ndim==3 and t.shape[1:]==(3,3) and len(t)>0
        and np.isfinite(q).all() and np.isfinite(t).all()
        and type(pair_budget) is int and pair_budget>0,"UDF_REFERENCE_DOMAIN")
    out=np.full(len(q),np.inf)
    ts=min(pair_budget,128)
    for j in range(0,len(t),ts):
        tri=t[j:j+ts];origin=tri[:,0];delta=tri-origin[:,None]
        scale=np.linalg.norm(delta,axis=-1).max(1)
        unit=delta/np.where(scale>0,scale,1.)[:,None,None]
        good=(scale>0)&(np.linalg.norm(np.cross(unit[:,1],unit[:,2]),axis=1)>=1e-10)
        # Preserve all native faces. Resolve difficult active-set predicates
        # independently with exact rational arithmetic on the binary inputs.
        for bad in tri[~good]:
            out=np.minimum(out,_rational_triangle_reference(q,bad))
        if not good.any():
            continue
        tri,origin,scale,unit=tri[good],origin[good],scale[good],unit[good]
        chunk=max(1,pair_budget//len(tri))
        for i in range(0,len(q),chunk):
            x=q[i:i+chunk];point=(x[:,None]-origin)/scale[None,:,None]
            tt=np.broadcast_to(unit,(len(x),*unit.shape)).reshape(-1,3,3)
            closest=trimesh.triangles.closest_point(tt,point.reshape(-1,3)).reshape(point.shape)
            dist=np.linalg.norm(closest-point,axis=-1)*scale[None]
            out[i:i+len(x)]=np.minimum(out[i:i+len(x)],dist.min(1))
    need(np.isfinite(out).all(),"UDF_REFERENCE_NONFINITE_HOLD")
    return out


def replay_pairs_v1(vertices,faces,face_scope_ids,arrays,*,pair_budget=32768,
                    max_triangle_pairs=200000000):
    v=np.asarray(vertices,np.float32)
    f,owners=np.asarray(faces),np.asarray(face_scope_ids)
    q,ids,k,qr,sr,u,s,sm=(arrays[n] for n in
        ("query_xyz","scope_ids","scope_kind","query_rows","scope_rows","udf","sdf","sdf_mask"))
    complete=arrays["inventory_complete"]
    need(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all()
        and f.ndim==2 and f.shape[1]==3 and len(f)>0 and f.dtype.kind in "iu"
        and f.min()>=0 and f.max()<len(v)
        and owners.shape==(len(f),) and owners.dtype.kind in "iu"
        and q.dtype==np.float32 and q.ndim==2 and q.shape[1]==3 and len(q)>0
        and np.isfinite(q).all() and np.abs(q).max()<=1
        and ids.ndim==1 and len(ids)>0 and ids.dtype==np.int64
        and ids.min()>=0 and len(np.unique(ids))==len(ids)
        and np.array_equal(np.unique(owners),np.sort(ids))
        and k.shape==ids.shape and k.dtype==np.int64 and np.isin(k,[-1,0,1]).all()
        and qr.ndim==1 and len(qr)>0 and sr.shape==qr.shape
        and qr.dtype==np.int64 and sr.dtype==np.int64
        and qr.min()>=0 and qr.max()<len(q) and sr.min()>=0 and sr.max()<len(ids)
        and len(np.unique(np.stack([qr,sr],axis=1),axis=0))==len(qr)
        and u.shape==qr.shape and s.shape==qr.shape and sm.shape==qr.shape
        and u.dtype==s.dtype==np.float32 and sm.dtype==np.bool_
        and np.isfinite(u).all() and np.isfinite(s).all() and (u>=0).all()
        and complete.shape==() and complete.dtype==np.bool_
        and (k[sr[sm]]==0).all() and np.allclose(np.abs(s[sm]),u[sm],atol=2e-6,rtol=2e-5)
        and type(max_triangle_pairs) is int and max_triangle_pairs>0,
        "UDF_REPLAY_ARRAY_DOMAIN")
    need(len(np.unique(sr))==len(ids),"UDF_REPLAY_UNOBSERVED_SCOPE_HOLD")
    for row in np.unique(sr[sm]):
        signed=s[sm & (sr==row)]
        need((signed<0).any() and (signed>0).any(),"UDF_REPLAY_SIGN_COVERAGE")
    # Stable grouped addresses, no O(scope_count*all_faces) scans.
    fo=np.argsort(owners,kind="stable"); sorted_owners=owners[fo]
    po=np.argsort(sr,kind="stable"); offsets=np.r_[0,np.cumsum(np.bincount(sr,minlength=len(ids)))]
    rows=[];work=0
    for row,cid in enumerate(ids):
        a=np.searchsorted(sorted_owners,cid,side="left")
        b=np.searchsorted(sorted_owners,cid,side="right")
        addr=po[offsets[row]:offsets[row+1]]
        cost=(b-a)*len(addr)
        status=dict(scope_id=int(cid),query_pairs=len(addr),triangle_pairs=int(cost))
        if work+cost>max_triangle_pairs:
            rows.append(dict(**status,state="WORK_BUDGET_HOLD"));continue
        work+=cost
        try:
            ref=normalized_triangle_union_reference_v1(q[qr[addr]],v[f[fo[a:b]]],pair_budget=pair_budget)
            err=np.abs(ref-u[addr].astype(np.float64))
            # Account only for float32 archive quantization, not a
            # scale-dependent or geometry-repair tolerance.
            ok=bool(np.all(err<=2e-7+2e-6*np.abs(ref)))
            rows.append(dict(**status,state="NUMERIC_REPLAY_PASS" if ok else "DISTANCE_DRIFT_HOLD",
                             max_abs=float(err.max())))
        except ValueError as exc:
            rows.append(dict(**status,state="REFERENCE_HOLD",reason=str(exc)))
    verified=[r for r in rows if r["state"]=="NUMERIC_REPLAY_PASS"]
    return dict(schema="BUSTED.NativeScopeUnsignedReplay.v1",scope_count=len(ids),
        verified_scopes=len(verified),verified_query_pairs=sum(r["query_pairs"] for r in verified),
        expected_query_pairs=len(qr),triangle_pairs_evaluated=int(work),
        all_unsigned_pairs_replayed=len(verified)==len(ids),
        max_verified_abs=max((r["max_abs"] for r in verified),default=None),
        signed_values_shape_checked=True,signed_field_independently_verified=False,
        canonical_frame_admission=False,teacher_admission=False,model_batch_bound=False,rows=rows)


def replay_archive_v1(actor,archive,*,pair_budget=32768,max_triangle_pairs=200000000):
    actor,archive=Path(actor).resolve(),Path(archive).resolve()
    receipt=json.loads((actor/"RECEIPT.json").read_text())
    report=json.loads((archive/"REPORT.json").read_text())
    need(report["schema"]=="BUSTED.ScopedFieldTeacherMaterialization.v1"
        and report["teacher_admission"] is False and report["model_batch_bound"] is False
        and report["native_receipt_sha256"]==sha(actor/"RECEIPT.json")
        and report["source_asset_sha256"]==receipt["source_sha256"]
        and report["scene_sha256"]==receipt["scene_sha256"]
        and report["decision_sha256"]==receipt["decision_sha256"]
        and report["native_geometry_sha256"]==receipt["files"]["NATIVE_GEOMETRY.npz"]
        and report["native_geometry_sha256"]==sha(actor/"NATIVE_GEOMETRY.npz")
        and report["targets_sha256"]==sha(archive/"SCOPED_FIELD_TARGETS.npz"),
        "UDF_REPLAY_LINEAGE")
    v,f,ids,mask=selected_geometry(load(actor/"NATIVE_GEOMETRY.npz"),receipt)
    review=report["review"];reviewed=np.asarray(review["native_face_ids"])
    need(reviewed.dtype.kind in "iu" and reviewed.ndim==1
        and np.array_equal(np.sort(reviewed),np.sort(ids[mask])),"UDF_REPLAY_FACE_PARTITION")
    lookup={int(k):i for i,k in enumerate(ids)}
    faces=f[np.asarray([lookup[int(k)] for k in reviewed],np.int64)]
    transform=np.asarray(review["canonical_from_reference_yup"],np.float64)
    need(transform.shape==(4,4) and np.isfinite(transform).all()
        and np.allclose(transform[3],[0,0,0,1],atol=1e-10,rtol=0),"UDF_REPLAY_FRAME")
    # UDF is invariant under working seam remapping with identical XYZ.
    # Replay original native faces, not the producer's working indices.
    arrays=load(archive/"SCOPED_FIELD_TARGETS.npz")
    need(arrays["scope_ids"].tolist()==review["scope_ids"]
        and arrays["scope_kind"].tolist()==review["scope_kind"]
        and bool(arrays["inventory_complete"])==review["inventory_complete"],
        "UDF_REPLAY_SCOPE_REVIEW_DRIFT")
    result=replay_pairs_v1(v@transform[:3,:3].T+transform[:3,3],faces,
        np.asarray(review["face_scope_ids"]),arrays,pair_budget=pair_budget,
        max_triangle_pairs=max_triangle_pairs)
    result.update(native_receipt_sha256=report["native_receipt_sha256"],
        archive_sha256=report["targets_sha256"],materialization_report_sha256=sha(archive/"REPORT.json"))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor",required=True);p.add_argument("--archive",required=True)
    p.add_argument("--pair-budget",type=int,default=32768)
    p.add_argument("--max-triangle-pairs",type=int,default=200000000)
    a=p.parse_args()
    print(json.dumps(replay_archive_v1(a.actor,a.archive,pair_budget=a.pair_budget,
        max_triangle_pairs=a.max_triangle_pairs),indent=2,allow_nan=False))
