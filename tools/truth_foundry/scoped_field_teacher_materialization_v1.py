"""Materialize model-shaped sparse field targets from reviewed geometry scopes.

The geometric partition and canonical frame are inputs to measurement, not
inferred by native shell count. Numeric candidates never create independent
admission receipts. All distances are measured in canonical units.
"""
from pathlib import Path
import json
import numpy as np
from .component_distance_measure_v2 import triangle_union_udf
from .native_field_audit_v3 import signed_probe_candidate,selected_geometry
from .native_surface_scope_v4 import sha,load,need

SCHEMA="BUSTED.ScopedFieldTeacherMaterialization.v1"
UNKNOWN,CLOSED,OPEN=-1,0,1


def measure_scoped_targets_v1(vertices,faces,face_scope_ids,scope_ids,scope_kind,*,
        inventory_complete=False,local_faces=16,global_probes=16,
        pair_budget=32768,max_output_pairs=2_000_000,seed=0,backend='cpu'):
    """Return exact sparse UDF and independently reviewable local SDF candidates.

    Each field sees shared far anchors AND its own near-surface queries.
    A closed domain with unusable sign evidence retains unsigned supervision.
    No signed target is produced for OPEN or UNKNOWN. This function does
    not certify the supplied scope partition, kinds, sign or canonical frame.
    """
    v=np.asarray(vertices,dtype=np.float32)
    f,domains,ids,k=map(np.asarray,(faces,face_scope_ids,scope_ids,scope_kind))
    need(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all()
         and f.ndim==2 and f.shape[1]==3 and len(f)>0 and f.dtype.kind in "iu"
         and f.min()>=0 and f.max()<len(v) and np.abs(v[f]).max()<=1
         and domains.shape==(len(f),) and domains.dtype.kind in "iu"
         and ids.ndim==1 and len(ids)>0 and ids.dtype.kind in "iu"
         and ids.min()>=0 and len(np.unique(ids))==len(ids)
         and np.array_equal(np.sort(ids),np.unique(domains))
         and k.shape==ids.shape and k.dtype.kind=="i" and np.isin(k,[UNKNOWN,CLOSED,OPEN]).all()
         and type(inventory_complete) is bool
         and type(local_faces) is int and local_faces>=1
         and type(global_probes) is int and global_probes>=8
         and type(pair_budget) is int and pair_budget>=1
         and type(max_output_pairs) is int and max_output_pairs>=1
         and type(seed) is int and seed>=0,"SCOPED_MATERIALIZATION_DOMAIN")
    need(backend in ('cpu','cuda'),'SCOPE_BACKEND')
    from .native_field_audit_v3 import winding
    udf_fn,wind_fn=triangle_union_udf,winding
    if backend=='cuda':
        from functools import partial
        from .component_distance_cuda_v1 import triangle_union_udf_tensor_v1
        from .scope_geometry_tensor_v1 import winding_tensor_v1
        udf_fn=partial(triangle_union_udf_tensor_v1,device='cuda')
        wind_fn=partial(winding_tensor_v1,device='cuda',pair_budget=pair_budget)
    rng=np.random.default_rng(seed)
    # Far anchors are shared across fields to constrain association, rather
    # than teaching a constant near-zero field everywhere.
    corners=np.array([[a,b,c] for a in (-.98,.98) for b in (-.98,.98)
                                for c in (-.98,.98)],np.float32)
    common=np.concatenate((corners,rng.uniform(-.95,.95,(global_probes-8,3)).astype(np.float32)))
    queries=[common];qcount=len(common)
    query_rows=[];scope_rows=[];distances=[];signed=[];sign_masks=[];report=[]
    count=0
    order=np.argsort(domains,kind="stable")
    sorted_domains=domains[order]
    for row,cid in enumerate(ids):
        a,b=np.searchsorted(sorted_domains,[cid,cid],side="left")
        b=np.searchsorted(sorted_domains,cid,side="right")
        face_rows=order[a:b]
        tri=v[f[face_rows]].astype(np.float64)
        cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        area=np.linalg.norm(cross,axis=-1)
        valid=np.flatnonzero(area>1e-15)
        surface_supported=bool(len(valid))
        if surface_supported:
            if len(valid)>local_faces:
                valid=rng.choice(valid,size=local_faces,replace=False,p=area[valid]/area[valid].sum())
            normals=cross[valid]/area[valid,None]
            bary=rng.dirichlet(np.ones(3),size=len(valid))
            surface=(tri[valid]*bary[:,:,None]).sum(1)
            span=max(float(np.linalg.norm(tri.max((0,1))-tri.min((0,1)))),1e-6)
            local=np.concatenate([surface]+[surface+normals*(sign*scale*span)
                for scale in (.002,.02) for sign in (-1,1)]).astype(np.float32)
        else:
            # A zero-area face is still a point/segment in the immutable
            # geometric union. Measure diagnostic UDF, not surface targets.
            need(k[row]==UNKNOWN,"SCOPED_DEGENERATE_SIGN_OR_OPEN_HOLD")
            need(not (area>0).any(),"SCOPED_TINY_NONZERO_SURFACE_HOLD")
            ix=np.linspace(0,len(tri)-1,min(local_faces,len(tri)),dtype=int)
            selected_tri=tri[ix]
            local=np.concatenate((selected_tri.reshape(-1,3),
                ((selected_tri+np.roll(selected_tri,-1,axis=1))*.5).reshape(-1,3))).astype(np.float32)
        local=local[(np.abs(local)<=1).all(1)]
        local=np.unique(local,axis=0)
        need(len(local)>0,"SCOPED_MATERIALIZATION_LOCAL_QUERY_HOLD")
        sign_q=np.empty((0,3),np.float32);sign_values=np.empty(0,np.float32)
        sign_status="NOT_REQUESTED"
        if k[row]==CLOSED:
            try:
                from .closed_scope_embedding_review_v1 import closed_scope_embedding_review_v1
                embedding=closed_scope_embedding_review_v1(v,f[face_rows],backend=backend)
                need(embedding["numeric_clear"],"SCOPED_SIGN_EMBEDDING_HOLD")
                cand=signed_probe_candidate(v,f[face_rows],max_faces=local_faces,pair_budget=pair_budget,backend=backend)
                # Re-evaluate rounded canonical coordinates before signing.
                sign_q=cand["query_reference_yup"].astype(np.float32)
                mask=cand["sdf_numeric_candidate"] & (np.abs(sign_q)<=1).all(1)
                sign_q=sign_q[mask]
                signs=np.sign(cand["sdf"][mask])
                blocks=[]
                for p in sign_q:
                    blocks.append(sum(float(wind_fn(p[None].astype(np.float64),
                        tri[j:j+pair_budget])[0]) for j in range(0,len(tri),pair_budget)))
                wind=np.asarray(blocks)
                valid_sign=((signs<0)&(np.abs(wind-1)<1e-5))|((signs>0)&(np.abs(wind)<1e-5))
                sign_q,signs=sign_q[valid_sign],signs[valid_sign]
                need((signs<0).any() and (signs>0).any(),"SCOPED_SIGN_BOTH_SIDES_HOLD")
                sign_values=(udf_fn(sign_q,tri,pair_budget=pair_budget)*signs).astype(np.float32)
                need((sign_values<0).any() and (sign_values>0).any(),"SCOPED_SIGN_ROUNDING_HOLD")
                sign_status="NUMERIC_SIGN_CANDIDATE"
            except (ValueError,RuntimeError) as exc:
                sign_q=np.empty((0,3),np.float32);sign_values=np.empty(0,np.float32)
                sign_status="SIGN_HOLD:"+str(exc)
        q=np.concatenate((common,local,sign_q))
        count+=len(q)
        need(count<=max_output_pairs,"SCOPED_MATERIALIZATION_PAIR_BUDGET_HOLD")
        d=udf_fn(q,tri,pair_budget=pair_budget).astype(np.float32)
        s=np.zeros(len(q),np.float32);sm=np.zeros(len(q),bool)
        if len(sign_q):
            s[-len(sign_q):]=sign_values;sm[-len(sign_q):]=True
            need(np.allclose(np.abs(s[sm]),d[sm],atol=2e-6,rtol=2e-5),"SCOPED_SIGN_DISTANCE_DRIFT")
        extra=np.concatenate((local,sign_q))
        query_rows.append(np.r_[np.arange(len(common)),np.arange(qcount,qcount+len(extra))])
        scope_rows.append(np.full(len(q),row,np.int64))
        queries.append(extra);qcount+=len(extra)
        distances.append(d);signed.append(s);sign_masks.append(sm)
        report.append(dict(scope_id=int(cid),faces=len(face_rows),kind=int(k[row]),
            udf_pairs=len(q),signed_pairs=int(sm.sum()),sign_status=sign_status,
            far_anchors=len(common),local_queries=len(local),
            surface_supervision_candidate=surface_supported,
            support_state='SURFACE_CANDIDATE' if surface_supported else 'DEGENERATE_UNION_DIAGNOSTIC_ONLY'))
    arrays=dict(query_xyz=np.concatenate(queries),scope_ids=ids.astype(np.int64),
        scope_kind=k.astype(np.int64),query_rows=np.concatenate(query_rows).astype(np.int64),
        scope_rows=np.concatenate(scope_rows),udf=np.concatenate(distances),
        sdf=np.concatenate(signed),sdf_mask=np.concatenate(sign_masks),
        inventory_complete=np.asarray(inventory_complete,dtype=bool))
    return arrays,dict(schema=SCHEMA,scope_count=len(ids),pairs=count,rows=report,
        degenerate_diagnostic_scope_ids=[r['scope_id'] for r in report if not r['surface_supervision_candidate']],
        teacher_admission=False,model_batch_bound=False)


def materialize_native_actor_v1(actor,review,output,**sampling):
    """Private native receipt -> canonical model-shaped measurement archive.

    Review is an explicit upstream decision, not automatically granted by
    this builder. Exact selected faces and source identity must be retained.
    A separate court must review these outputs before model admission.
    """
    import os
    import tempfile
    actor,output=Path(actor).resolve(),Path(output).resolve()
    need(os.environ.get("GITHUB_ACTIONS")!="true","SCOPED_PRIVATE_WORKER_ONLY")
    need(not output.is_relative_to(actor) and not actor.is_relative_to(output)
         and not output.exists(),"SCOPED_OUTPUT_PATH")
    r=json.loads((actor/"RECEIPT.json").read_text())
    need(review.get("source_sha256")==r["source_sha256"]
         and review.get("scene_sha256")==r["scene_sha256"]
         and review.get("decision_sha256")==r["decision_sha256"],"SCOPED_REVIEW_SOURCE_IDENTITY")
    need(r["teacher_admission"] is False and r["model_batch_bound"] is False
         and sha(actor/"RECEIPT.json")==review["native_receipt_sha256"]
         and sha(actor/"NATIVE_GEOMETRY.npz")==r["files"]["NATIVE_GEOMETRY.npz"],
         "SCOPED_NATIVE_RECEIPT_DRIFT")
    g=load(actor/"NATIVE_GEOMETRY.npz")
    v,f,ids,selected=selected_geometry(g,r)
    reviewed=np.asarray(review["native_face_ids"])
    need(reviewed.dtype.kind in "iu" and len(reviewed)==int(selected.sum())
         and np.array_equal(np.sort(reviewed),np.sort(ids[selected])),"SCOPED_REVIEW_FACE_COVERAGE")
    lookup={int(n):i for i,n in enumerate(ids)}
    ix=np.array([lookup[int(n)] for n in reviewed],np.int64)
    transform=np.asarray(review["canonical_from_reference_yup"],np.float64)
    need(transform.shape==(4,4) and np.isfinite(transform).all()
         and np.allclose(transform[3],[0,0,0,1],atol=1e-10,rtol=0),"SCOPED_FRAME")
    linear=transform[:3,:3]
    scale=float(np.linalg.norm(linear[:,0]))
    need(scale>0 and np.linalg.det(linear)>0
         and np.allclose(linear.T@linear,np.eye(3)*scale**2,atol=1e-10*scale**2,rtol=1e-8),
         "SCOPED_FRAME_SIMILARITY_REQUIRED")
    canonical=v@linear.T+transform[:3,3]
    working=f[ix]
    if "working_face_indices" in review:
        mapped=np.asarray(review["working_face_indices"])
        need(mapped.shape==working.shape and mapped.dtype.kind in "iu"
             and mapped.min()>=0 and mapped.max()<len(v)
             and np.array_equal(v[mapped],v[working]),
             "SCOPED_REVIEW_WORKING_FACE_COORDINATE_DRIFT")
        # The working topology is numeric evidence only. The native
        # indexed skin/appearance/face domain is never changed.
        working=mapped
    arrays,report=measure_scoped_targets_v1(canonical,working,
        np.asarray(review["face_scope_ids"]),np.asarray(review["scope_ids"]),
        np.asarray(review["scope_kind"]),inventory_complete=review["inventory_complete"],**sampling)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".scoped-teacher-",dir=output.parent) as tmp:
        stage=Path(tmp)/"result";stage.mkdir()
        np.savez_compressed(stage/"SCOPED_FIELD_TARGETS.npz",**arrays)
        report.update(native_receipt_sha256=review["native_receipt_sha256"],
            native_geometry_sha256=r["files"]["NATIVE_GEOMETRY.npz"],
            review=review,source_asset_sha256=r["source_sha256"],
            scene_sha256=r["scene_sha256"],decision_sha256=r["decision_sha256"],
            coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ_CANDIDATE",
            targets_sha256=sha(stage/"SCOPED_FIELD_TARGETS.npz"),operator_sha256=sha(__file__))
        (stage/"REPORT.json").write_text(json.dumps(report,indent=2,sort_keys=True))
        stage.rename(output)
    return report
