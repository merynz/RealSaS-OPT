"""Read-only native scope -> sparse UDF candidates in a proposed display frame.

Never issues signed, topology, canonical-frame or teacher authority.
Exact native triangle geometry is retained; no new render/motion work.
"""
from pathlib import Path
import json
import tempfile
import numpy as np
from .native_surface_scope_v4 import build,sha,load,need
from .component_distance_measure_v2 import triangle_union_udf

SCHEMA="BUSTED.First97SparseFieldCandidates.v1"


def measure_v1(vertices,scope,*,local_faces=16,global_probes=16,pair_budget=32768,
               max_output_pairs=2000000,seed=0):
    v=np.asarray(vertices,dtype=np.float32)
    f=scope["triangles"];ptr=scope["scope_indptr"];order=scope["scope_face_rows"]
    n=len(ptr)-1
    need(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all()
         and f.ndim==2 and f.shape[1]==3 and len(f)>0 and f.dtype.kind in "iu"
         and f.min()>=0 and f.max()<len(v) and np.abs(v[f]).max()<=1
         and n>0 and ptr[0]==0 and ptr[-1]==len(f) and (np.diff(ptr)>0).all()
         and np.array_equal(np.sort(order),np.arange(len(f)))
         and all(type(x) is int and x>0 for x in (local_faces,global_probes,pair_budget,max_output_pairs))
         and global_probes>=8 and type(seed) is int and seed>=0,"SPARSE_CANDIDATE_DOMAIN")
    rng=np.random.default_rng(seed)
    common=np.concatenate((np.array([[x,y,z] for x in (-.98,.98) for y in (-.98,.98)
                      for z in (-.98,.98)],np.float32),
                      rng.uniform(-.95,.95,(global_probes-8,3)).astype(np.float32)))
    queries=[common];qcount=len(common);total=0
    qr=[];sr=[];values=[];rows=[]
    for i in range(n):
        tri=v[f[order[ptr[i]:ptr[i+1]]]].astype(np.float64)
        cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        area=np.linalg.norm(cross,axis=1)
        valid=np.flatnonzero(area>1e-15)
        # Degenerate geometry is not silently dropped from the exact union.
        # If all triangles are degenerate, preserve inventory and use their
        # centers as local queries without inventing normals or signed targets.
        if len(valid):
            if len(valid)>local_faces:
                valid=rng.choice(valid,size=local_faces,replace=False,p=area[valid]/area[valid].sum())
            normal=cross[valid]/area[valid,None]
            surface=(tri[valid]*rng.dirichlet(np.ones(3),size=len(valid))[:,:,None]).sum(1)
            span=max(float(np.linalg.norm(tri.max((0,1))-tri.min((0,1)))),1e-6)
            local=np.concatenate([surface]+[surface+normal*(s*a*span)
                        for a in (.002,.02) for s in (-1,1)])
        else:
            local=tri[:local_faces].mean(1)
        local=np.unique(local.astype(np.float32),axis=0)
        local=local[(np.abs(local)<=1).all(1)]
        need(len(local)>0,"SPARSE_CANDIDATE_LOCAL_QUERY_HOLD")
        q=np.concatenate((common,local))
        total+=len(q)
        need(total<=max_output_pairs,"SPARSE_CANDIDATE_OUTPUT_BUDGET_HOLD")
        dist=triangle_union_udf(q,tri,pair_budget=pair_budget).astype(np.float32)
        qr.append(np.r_[np.arange(len(common)),np.arange(qcount,qcount+len(local))])
        sr.append(np.full(len(q),i,np.int64));values.append(dist)
        queries.append(local);qcount+=len(local)
        rows.append(dict(scope_id=i,faces=len(tri),udf_pairs=len(q),degenerate_faces=int((area<=1e-15).sum())))
    udf=np.concatenate(values)
    return dict(query_xyz=np.concatenate(queries),scope_ids=np.arange(n,dtype=np.int64),
        scope_kind=np.full(n,-1,np.int64),query_rows=np.concatenate(qr).astype(np.int64),
        scope_rows=np.concatenate(sr),udf=udf,sdf=np.zeros_like(udf),
        sdf_mask=np.zeros(len(udf),bool),inventory_complete=np.asarray(False)),rows


def materialize_v1(actor,output,*,expected_receipt_sha256,**sampling):
    actor=Path(actor).resolve();output=Path(output).resolve()
    need(not output.is_relative_to(actor) and not actor.is_relative_to(output),"SPARSE_CANDIDATE_OUTPUT")
    need(sha(actor/"RECEIPT.json")==expected_receipt_sha256,"SPARSE_CANDIDATE_RECEIPT")
    scope,report=build(actor)
    receipt=json.loads((actor/"RECEIPT.json").read_text())
    need(sha(actor/"CAMERAS.json")==receipt["files"]["CAMERAS.json"],"SPARSE_CANDIDATE_CAMERA")
    cameras=json.loads((actor/"CAMERAS.json").read_text())
    center=np.asarray(cameras["display_center"],np.float64);scale=float(cameras["display_scale"])
    need(center.shape==(3,) and np.isfinite(center).all() and np.isfinite(scale) and scale>0,
         "SPARSE_CANDIDATE_DISPLAY_FRAME")
    v=load(actor/"NATIVE_GEOMETRY.npz")["vertices_reference_yup"]
    canonical=(v-center)*scale
    arrays,rows=measure_v1(canonical,scope,**sampling)
    need(not output.exists(),"SPARSE_CANDIDATE_OUTPUT_EXISTS")
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fields-",dir=output.parent) as tmp:
        stage=Path(tmp)/"result";stage.mkdir()
        np.savez_compressed(stage/"SCOPED_FIELD_TARGETS.npz",**arrays)
        np.savez_compressed(stage/"SCOPE_CANDIDATES.npz",**scope)
        result=dict(schema=SCHEMA,native_receipt_sha256=expected_receipt_sha256,
            source_sha256=receipt["source_sha256"],scene_sha256=receipt["scene_sha256"],
            scope_count=len(rows),pairs=len(arrays["udf"]),rows=rows,scope_report=report,
            display_center=center.tolist(),display_scale=scale,
            coordinate_system="DISPLAY_NORMALIZED_CANDIDATE_NOT_CANONICAL_ADMITTED",
            sampling=sampling,targets_sha256=sha(stage/"SCOPED_FIELD_TARGETS.npz"),
            scope_sha256=sha(stage/"SCOPE_CANDIDATES.npz"),teacher_admission=False,
            canonical_frame_admission=False,scope_join_authority=False,
            signed_field_admission=False,model_batch_bound=False)
        (stage/"REPORT.json").write_text(json.dumps(result,sort_keys=True,allow_nan=False))
        stage.rename(output)
    return result


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--receipt-sha256",required=True)
    args=parser.parse_args()
    result=materialize_v1(args.actor,args.output,expected_receipt_sha256=args.receipt_sha256)
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows","scope_report")}))
