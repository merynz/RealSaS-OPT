"""Independent numerical sign replay: ray parity, not solid-angle winding.

A successful replay is evidence about sampled signs only. Embedding,
geometric partition, rights and canonical-frame authority remain separate.
Open/unknown domains never receive a signed value by default.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh
from .native_surface_scope_v4 import build,sha,load,need
from .native_scope_frame_review_v1 import scope_working_faces_v1
from .native_scope_udf_replay_v1 import normalized_triangle_union_reference_v1

DIRECTIONS=np.array([[1.,.371,.719],[-.613,1.,.293],[.419,-.827,1.],
                     [1.,-.533,-.247],[-.293,-.719,1.]],np.float64)


def parity_v1(points,triangles,*,pair_budget=32768):
    """Five deterministic directions; >=3 clear, unanimous votes required.

    Edge/vertex hits, near-parallel triangles, and near-zero intersections
    abstain instead of double counting. Per-triangle normalization avoids
    absolute-coordinate-scale-dependent determinant tests.
    """
    q,t=np.asarray(points,np.float64),np.asarray(triangles,np.float64)
    need(q.ndim==2 and q.shape[1]==3 and len(q)>0 and t.ndim==3
         and t.shape[1:]==(3,3) and len(t)>0 and np.isfinite(q).all()
         and np.isfinite(t).all() and type(pair_budget) is int and pair_budget>0,
         "SIGN_REPLAY_DOMAIN")
    votes=np.full((len(q),len(DIRECTIONS)),-1,np.int8)
    for j,d in enumerate(DIRECTIONS):
        d=d/np.linalg.norm(d)
        counts=np.zeros(len(q),np.int64)
        ambiguous=np.zeros(len(q),bool)
        for a in range(0,len(t),min(128,pair_budget)):
            tri=t[a:a+min(128,pair_budget)]
            e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0]
            scale=np.maximum(np.linalg.norm(e1,axis=1),np.linalg.norm(e2,axis=1))
            if (scale<=0).any():
                ambiguous[:]=True;break
            e1/=scale[:,None];e2/=scale[:,None]
            h=np.cross(d,e2);det=np.einsum("ij,ij->i",e1,h)
            if (np.abs(det)<=1e-12).any():
                ambiguous[:]=True;break
            chunk=max(1,pair_budget//len(tri))
            for i in range(0,len(q),chunk):
                x=(q[i:i+chunk,None]-tri[None,:,0])/scale[None,:,None]
                u=np.einsum("qti,ti->qt",x,h)/det
                cross=np.cross(x,e1)
                v=np.einsum("qti,i->qt",cross,d)/det
                dist=np.einsum("qti,ti->qt",cross,e2)/det
                eps=1e-9;w=1-u-v
                near=(u>=-eps)&(v>=-eps)&(w>=-eps)&(dist>=-eps)
                edge=near&((u<=eps)|(v<=eps)|(w<=eps)|(dist<=eps))
                hit=(u>eps)&(v>eps)&(w>eps)&(dist>eps)
                ambiguous[i:i+len(x)]|=edge.any(1)
                counts[i:i+len(x)]+=hit.sum(1)
        votes[~ambiguous,j]=counts[~ambiguous]%2
    good=(votes>=0).sum(1);inside=(votes==1).sum(1);outside=(votes==0).sum(1)
    return np.where((good>=3)&(inside==good),1,np.where((good>=3)&(outside==good),0,-1)),votes


def replay_signed_scope_v1(vertices,faces,queries,sdf,*,pair_budget=32768):
    v,f=np.asarray(vertices,np.float32),np.asarray(faces)
    q,s=np.asarray(queries),np.asarray(sdf)
    need(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all()
         and f.ndim==2 and f.shape[1]==3 and len(f)>0 and f.dtype.kind in "iu"
         and f.min()>=0 and f.max()<len(v) and q.ndim==2 and q.shape[1]==3
         and len(q)>0 and np.isfinite(q).all() and np.abs(q).max()<=1
         and s.shape==(len(q),) and np.isfinite(s).all() and (s<0).any() and (s>0).any(),
         "SIGN_REPLAY_SCOPE_DOMAIN")
    mesh=trimesh.Trimesh(vertices=v,faces=f,process=False)
    mesh.remove_unreferenced_vertices()
    need(mesh.is_volume and (mesh.area_faces>0).all(),"SIGN_REPLAY_CLOSED_VOLUME_HOLD")
    tri=v[f].astype(np.float64)
    ref=normalized_triangle_union_reference_v1(q,tri,pair_budget=pair_budget)
    # Reject queries too close to the surface for a stable float32 sign.
    scale=float(np.min(mesh.extents))
    clear=ref>max(1e-9*scale,1e-12)
    parity,votes=parity_v1(q,tri,pair_budget=pair_budget)
    distance_ok=np.abs(ref-np.abs(s))<=2e-7+2e-6*ref
    expected=(s<0).astype(int)
    passed=clear & (parity==expected) & distance_ok
    return dict(state="NUMERIC_SIGN_REPLAY_PASS" if passed.all() else "SIGN_REPLAY_HOLD",
        pairs=len(q),verified_pairs=int(passed.sum()),inside=int(expected.sum()),
        outside=int((expected==0).sum()),ambiguous=int((parity<0).sum()),
        sign_disagreement=int(((parity>=0)&(parity!=expected)).sum()),
        near_surface=int((~clear).sum()),distance_disagreement=int((~distance_ok).sum()),
        max_distance_abs=float(np.abs(ref-np.abs(s)).max()),teacher_admission=False)


def replay_archive_sign_v1(actor,archive,*,pair_budget=32768,max_triangle_pairs=200000000):
    """Replay the automatic factory's exact seam-aware scope partition.

    Manual partitions need their own independently reviewed replay route.
    Original native face coordinates, not arbitrary welded topology, are
    used for parity. Any candidate without signed support remains HOLD.
    """
    actor,archive=Path(actor).resolve(),Path(archive).resolve()
    r=json.loads((actor/"RECEIPT.json").read_text())
    report=json.loads((archive/"REPORT.json").read_text())
    need(report.get("schema")=="BUSTED.ScopedFieldTeacherMaterialization.v1"
         and report.get("teacher_admission") is False and report.get("model_batch_bound") is False
         and report.get("native_receipt_sha256")==sha(actor/"RECEIPT.json")
         and report.get("source_asset_sha256")==r["source_sha256"]
         and report.get("scene_sha256")==r["scene_sha256"]
         and report.get("decision_sha256")==r["decision_sha256"]
         and report.get("native_geometry_sha256")==r["files"]["NATIVE_GEOMETRY.npz"]
         and report.get("targets_sha256")==sha(archive/"SCOPED_FIELD_TARGETS.npz"),
         "SIGN_REPLAY_LINEAGE")
    scope,scope_report=build(actor)
    v=load(actor/"NATIVE_GEOMETRY.npz")["vertices_reference_yup"]
    mapped,_=scope_working_faces_v1(v,scope,scope_report)
    review=report["review"]
    need(np.array_equal(review["native_face_ids"],scope["native_face_ids"])
         and np.array_equal(review["working_face_indices"],mapped)
         and np.array_equal(review["face_scope_ids"],scope["scope_candidate"]),
         "SIGN_REPLAY_PARTITION_DRIFT")
    tf=np.asarray(review["canonical_from_reference_yup"],np.float64)
    need(tf.shape==(4,4) and np.isfinite(tf).all()
         and np.allclose(tf[3],[0,0,0,1],atol=1e-10,rtol=0),"SIGN_REPLAY_FRAME")
    lin=tf[:3,:3];scale=float(np.linalg.norm(lin[:,0]))
    need(scale>0 and np.linalg.det(lin)>0 and
         np.allclose(lin.T@lin,np.eye(3)*scale**2,atol=1e-10*scale**2,rtol=1e-8),
         "SIGN_REPLAY_SIMILARITY")
    v=(v@lin.T+tf[:3,3]).astype(np.float32)
    a=load(archive/"SCOPED_FIELD_TARGETS.npz")
    q,ids,k,qr,sr,u,s,sm=(a[n] for n in
        ("query_xyz","scope_ids","scope_kind","query_rows","scope_rows","udf","sdf","sdf_mask"))
    need(ids.dtype==np.int64 and np.array_equal(ids,np.arange(scope_report["scope_candidates"]))
         and ids.tolist()==review["scope_ids"] and k.tolist()==review["scope_kind"]
         and k.dtype==np.int64 and k.shape==ids.shape and np.isin(k,[-1,0,1]).all()
         and q.ndim==2 and q.shape[1]==3 and q.dtype==np.float32 and np.isfinite(q).all()
         and qr.ndim==1 and qr.dtype==sr.dtype==np.int64 and qr.shape==sr.shape==sm.shape==s.shape==u.shape
         and len(qr)>0 and qr.min()>=0 and qr.max()<len(q) and sr.min()>=0 and sr.max()<len(ids)
         and len(np.unique(np.stack([qr,sr],1),axis=0))==len(qr)
         and sm.dtype==np.bool_ and s.dtype==u.dtype==np.float32
         and np.isfinite(s).all() and np.isfinite(u).all() and (u>=0).all()
         and (k[sr[sm]]==0).all() and np.allclose(np.abs(s[sm]),u[sm],atol=2e-6,rtol=2e-5)
         and a["inventory_complete"].shape==() and a["inventory_complete"].dtype==np.bool_
         and bool(a["inventory_complete"])==review["inventory_complete"]
         and type(max_triangle_pairs) is int and max_triangle_pairs>0,
         "SIGN_REPLAY_ARRAY_DOMAIN")
    ptr,order=scope["scope_indptr"],scope["scope_face_rows"]
    signed_indices=np.flatnonzero(sm);signed_rows=sr[signed_indices]
    rows=[];work=0
    for i in range(len(ids)):
        if k[i]!=0:continue
        faces=mapped[order[ptr[i]:ptr[i+1]]]
        ix=signed_indices[signed_rows==i]
        cost=len(faces)*len(ix)*6
        row=dict(scope_id=i,pairs=len(ix),verified_pairs=0)
        if not len(ix):
            row.update(state="SIGNED_SUPPORT_HOLD")
        elif work+cost>max_triangle_pairs:
            row.update(state="SIGN_WORK_BUDGET_HOLD")
        else:
            work+=cost
            try:
                row.update(replay_signed_scope_v1(v,faces,q[qr[ix]],s[ix],pair_budget=pair_budget))
            except ValueError as exc:
                row.update(state="SIGN_REFERENCE_HOLD",reason=str(exc))
        rows.append(row)
    passed=[r for r in rows if r["state"]=="NUMERIC_SIGN_REPLAY_PASS"]
    return dict(schema="BUSTED.NativeScopeSignedReplay.v1",native_receipt_sha256=report["native_receipt_sha256"],
        archive_sha256=report["targets_sha256"],materialization_report_sha256=sha(archive/"REPORT.json"),
        closed_candidates=len(rows),verified_closed_candidates=len(passed),
        expected_signed_pairs=int(sm.sum()),verified_signed_pairs=sum(r["verified_pairs"] for r in rows),
        all_closed_candidates_replayed=bool(rows) and len(passed)==len(rows),
        open_candidates=int((k==1).sum()),unknown_candidates=int((k<0).sum()),
        triangle_pairs_evaluated=work,embedding_qualified=False,canonical_frame_admission=False,
        signed_field_admission=False,teacher_admission=False,model_batch_bound=False,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor",required=True);p.add_argument("--archive",required=True)
    p.add_argument("--pair-budget",type=int,default=32768)
    p.add_argument("--max-triangle-pairs",type=int,default=200000000)
    a=p.parse_args()
    print(json.dumps(replay_archive_sign_v1(a.actor,a.archive,pair_budget=a.pair_budget,
        max_triangle_pairs=a.max_triangle_pairs),indent=2,allow_nan=False))
