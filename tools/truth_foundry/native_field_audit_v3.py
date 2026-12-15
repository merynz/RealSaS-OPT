"""First97 field evidence: global UDF, independently scoped signed probes.

Native component addresses are evidence, not neural slots. Signed probes
are local to one closed indexed surface; never a signed character union.
No admission, canonical-frame conversion, or source mutation.
"""
from pathlib import Path
import argparse
import json
import os
import numpy as np
import trimesh
from .source_surface_v3 import sha, require, load_npz
from .component_distance_measure_v2 import triangle_union_udf


def selected_geometry(g, receipt):
    v, f, ids, selected = (g[k] for k in ("vertices_reference_yup","triangles",
                                           "native_face_ids","selected_face_ids"))
    require(v.ndim==2 and v.shape[1]==3 and len(v)==receipt["vertices"]
            and np.isfinite(v).all() and f.shape==(receipt["faces"],3)
            and f.dtype.kind in "iu" and f.min()>=0 and f.max()<len(v)
            and ids.shape==(len(f),) and ids.dtype.kind in "iu"
            and len(np.unique(ids))==len(ids) and selected.ndim==1
            and len(selected)==receipt["selected_faces"]>0
            and len(np.unique(selected))==len(selected) and np.isin(selected,ids).all(),
            "FIELD_NATIVE_GEOMETRY")
    mask=np.isin(ids,selected)
    return v,f,ids,mask


def audit_global(g, s, receipt, *, probes=128, pair_budget=32768):
    v,f,ids,selected=selected_geometry(g,receipt)
    q,d,w,n=(s[k] for k in ("query_xyz","udf","nearest_barycentric","nearest_native_face"))
    valid=s["udf_numeric_valid"]
    require(q.ndim==2 and q.shape[1]==3 and len(q)>0 and d.shape==(len(q),)
            and w.shape==(len(q),3) and n.shape==(len(q),) and n.dtype.kind in "iu"
            and valid.shape==d.shape and valid.dtype==np.bool_ and valid.all()
            and np.isfinite(q).all() and np.isfinite(d).all() and (d>=0).all()
            and np.isfinite(w).all() and (w>=-1e-6).all()
            and np.allclose(w.sum(1),1.,atol=1e-6,rtol=0)
            and np.isin(n,ids[selected]).all()
            and s["signed_sdf_mask"].shape==d.shape and s["signed_sdf_mask"].dtype==np.bool_
            and not s["signed_sdf_mask"].any()
            and s["trainer_mask"].shape==d.shape and s["trainer_mask"].dtype==np.bool_
            and not s["trainer_mask"].any(), "FIELD_GLOBAL_DOMAIN")
    pos={int(x):i for i,x in enumerate(ids)}
    ix=np.array([pos[int(x)] for x in n])
    nearest=(v[f[ix]]*w.astype(np.float64)[...,None]).sum(1)
    error=np.abs(np.linalg.norm(q-nearest,axis=1)-d)
    require(type(probes) is int and probes>0,"FIELD_PROBE_BUDGET")
    ii=np.random.default_rng(0).choice(len(q),min(probes,len(q)),replace=False)
    exact=triangle_union_udf(q[ii],v[f[selected]],pair_budget=pair_budget)
    exact_error=np.abs(exact-d[ii])
    tol=2e-6*max(1.,float(np.max(np.abs(v[f[selected]]))),float(np.max(d)),float(np.max(np.abs(q))))
    require(float(error.max())<=tol and float(exact_error.max())<=tol,
            "FIELD_GLOBAL_DISTANCE_DISAGREEMENT")
    return dict(queries=len(q), selected_faces=int(selected.sum()), nearest_witness_max_abs=float(error.max()),
                independent_probes=len(ii), independent_max_abs=float(exact_error.max()),
                tolerance=tol, sign_authority=False, teacher_admission=False)


def winding(points, triangles):
    u=triangles[None]-points[:,None,None,:]
    a,b,c=u.transpose(2,0,1,3)
    na,nb,nc=(np.linalg.norm(x,axis=-1) for x in (a,b,c))
    num=np.einsum("qti,qti->qt",a,np.cross(b,c))
    den=na*nb*nc+(a*b).sum(-1)*nc+(b*c).sum(-1)*na+(c*a).sum(-1)*nb
    return (2*np.arctan2(num,den)).sum(1)/(4*np.pi)


def signed_probe_candidate(vertices, faces, *, max_faces=64, pair_budget=32768):
    require(type(max_faces) is int and max_faces>0,"FIELD_SIGN_PROBE_BUDGET")
    require(type(pair_budget) is int and pair_budget>0,"FIELD_PAIR_BUDGET")
    mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    mesh.remove_unreferenced_vertices()
    require(mesh.is_volume and np.isfinite(mesh.volume) and mesh.volume>0
            and (mesh.area_faces>0).all(),"FIELD_SIGN_CLOSED_VOLUME_REQUIRED")
    scale=float(np.min(mesh.extents))
    require(scale>0,"FIELD_SIGN_SCALE")
    ix=np.linspace(0,len(mesh.faces)-1,min(max_faces,len(mesh.faces)),dtype=int)
    centers=mesh.triangles_center[ix]; normals=mesh.face_normals[ix]
    eps=scale*.005
    p=np.concatenate((centers-normals*eps,centers+normals*eps))
    chunk=max(1,pair_budget//max(1,len(mesh.faces)))
    # Winding is evaluated in triangle blocks too; no shell-count budget.
    wind=np.concatenate([sum((winding(p[i:i+chunk],mesh.triangles[j:j+pair_budget])
                               for j in range(0,len(mesh.faces),pair_budget)))
                         for i in range(0,len(p),chunk)])
    d=triangle_union_udf(p,mesh.triangles,pair_budget=pair_budget)
    inside=np.abs(wind-1)<1e-5
    outside=np.abs(wind)<1e-5
    valid=(inside|outside)&(d>1e-9*scale)
    require((inside&valid).any() and (outside&valid).any(),"FIELD_SIGN_BOTH_SIGNS_REQUIRED")
    signed=np.zeros_like(d)
    signed[valid]=np.where(inside[valid],-d[valid],d[valid])
    return dict(query_reference_yup=p,udf=d,sdf=signed,sdf_numeric_candidate=valid,
                winding=wind,trainer_mask=np.zeros(len(d),bool))


def audit_actor(root):
    root=Path(root).resolve()
    require(os.environ.get("GITHUB_ACTIONS")!="true","FIELD_PRIVATE_WORKER_ONLY")
    receipt=json.loads((root/"RECEIPT.json").read_text())
    require(receipt["schema"] in ("BUSTED.First97NativeFoundryReceipt.v1",
                                  "BUSTED.First97NativeFoundryReceipt.v2")
            and receipt["teacher_admission"] is False and receipt["model_batch_bound"] is False,
            "FIELD_RECEIPT_CANDIDATE_REQUIRED")
    for name in ("NATIVE_GEOMETRY.npz","SURFACE_FIELD.npz"):
        p=root/name
        require(p.resolve().is_relative_to(root) and p.is_file()
                and sha(p)==receipt["files"].get(name),"FIELD_INPUT_HASH")
    g=load_npz(root/"NATIVE_GEOMETRY.npz")
    s=load_npz(root/"SURFACE_FIELD.npz")
    return {"schema":"BUSTED.First97GlobalFieldAudit.v3","native_receipt_sha256":sha(root/"RECEIPT.json"),
            "global_udf":audit_global(g,s,receipt),"teacher_admission":False,
            "canonical_frame_admission":False,"signed_field_admission":False}


def regenerate_signed_candidates(root, output):
    """Repair existing signed candidates only; unknown/open leaves stay unsigned.

    Legacy field IDs may differ from the indexed shell IDs. Bind each one by
    its receipt-verified face witnesses, never by integer equality.
    """
    root,output=Path(root).resolve(),Path(output).resolve()
    require(not output.is_relative_to(root),"FIELD_OUTPUT_INSIDE_NATIVE")
    base=audit_actor(root)
    receipt=json.loads((root/"RECEIPT.json").read_text())
    g=load_npz(root/"NATIVE_GEOMETRY.npz")
    v,f,ids,selected=selected_geometry(g,receipt)
    report_path=root/"COMPONENT_FIELD_REPORT.json"
    require(report_path.resolve().is_relative_to(root)
            and sha(report_path)==receipt["files"].get(report_path.name),"FIELD_COMPONENT_REPORT_HASH")
    report=json.loads(report_path.read_text())
    require(report["teacher_admission"] is False,"FIELD_COMPONENT_REPORT_AUTHORITY")
    rows=[]; arrays={}; seen=set()
    lookup={int(x):i for i,x in enumerate(ids)}
    for row in report["components"]:
        if row["status"]!="CLOSED_SIGN_MEASURED_CANDIDATE":
            continue
        cid=row["component"]
        require(type(cid) is int and cid>=0 and cid not in seen,"FIELD_COMPONENT_ADDRESS")
        seen.add(cid)
        name=f"component_fields/{cid}.npz"
        try:
            p=root/name
            require(p.resolve().is_relative_to(root) and sha(p)==receipt["files"].get(name),
                    "FIELD_COMPONENT_HASH")
            s=load_npz(p)
            oldmask=s["sdf_numeric_candidate"]
            old=s["sdf"]
            require(oldmask.dtype==np.bool_ and oldmask.shape==old.shape
                    and int(oldmask.sum())==row["signed_count"]
                    and np.isfinite(old[oldmask]).all()
                    and s["trainer_mask"].dtype==np.bool_ and not s["trainer_mask"].any()
                    and s["nearest_native_face"].shape==old.shape
                    and np.isin(s["nearest_native_face"][oldmask],ids[selected]).all(),
                    "FIELD_COMPONENT_WITNESS")
            i=np.array([lookup[int(x)] for x in s["nearest_native_face"][oldmask]])
            shell=np.unique(g["indexed_component"][i])
            require(len(shell)==1,"FIELD_COMPONENT_SHELL_AMBIGUITY")
            mask=selected & (g["indexed_component"]==shell[0])
            require(int(mask.sum())==row["faces"],"FIELD_COMPONENT_FACE_SCOPE")
            repaired=signed_probe_candidate(v,f[mask],max_faces=128)
            prefix=f"leaf_{cid}_"
            arrays.update({prefix+k:x for k,x in repaired.items()})
            arrays[prefix+"native_face_ids"]=ids[mask]
            rows.append(dict(legacy_field_id=cid,indexed_shell=int(shell[0]),faces=int(mask.sum()),
                             old_negative=int((old[oldmask]<0).sum()),
                             old_positive=int((old[oldmask]>0).sum()),
                             negative=int((repaired["sdf"]<0).sum()),
                             positive=int((repaired["sdf"]>0).sum()),
                             state="SIGNED_NUMERIC_CANDIDATE",teacher_admission=False))
        except (ValueError,KeyError,OSError) as exc:
            rows.append(dict(legacy_field_id=cid,state="SIGNED_HOLD",reason=str(exc)))
    # Output is a new private candidate; never overwrite the source.
    output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(output/"SIGNED_PROBES.npz",**arrays)
    result={**base,"component_report_sha256":sha(report_path),
            "operator_sha256":sha(__file__),
            "signed_probes_sha256":sha(output/"SIGNED_PROBES.npz"),
            "signed_candidates":rows,"signed_scope":"LOCAL_CLOSED_SHELL_NOT_GLOBAL_UNION"}
    (output/"REPORT.json").write_text(json.dumps(result,indent=2))
    return result


def audit_cohort(native_root, gate):
    native_root,gate=Path(native_root).resolve(),Path(gate)
    require(os.environ.get("GITHUB_ACTIONS")!="true","FIELD_PRIVATE_WORKER_ONLY")
    gate_digest=sha(gate)
    inventory=json.loads(gate.read_text())
    require(inventory["teacher_admission"]==0 and inventory["training_started"] is False,
            "FIELD_NATIVE_GATE_REQUIRED")
    rows=[]; seen=set()
    for row in inventory["rows"]:
        scope=row["scope"]
        require(isinstance(scope,str) and scope not in seen
                and Path(scope).name==scope and scope not in (".",".."),
                "FIELD_GATE_SCOPE")
        seen.add(scope)
        if row["receipt_valid"] is not True:
            rows.append(dict(scope=scope,state="NATIVE_HOLD"))
            continue
        try:
            actor=(native_root/"actors"/scope).resolve()
            require(actor.is_relative_to(native_root/"actors"),"FIELD_GATE_PATH")
            receipt=json.loads((actor/"RECEIPT.json").read_text())
            require(receipt["record_id"]==row["record_id"] and receipt.get("variant")==row.get("variant"),
                    "FIELD_GATE_IDENTITY")
            result=audit_actor(actor)
            rows.append(dict(scope=scope,state="GLOBAL_UDF_MEASURED_CANDIDATE",report=result))
        except (ValueError,KeyError,OSError) as exc:
            rows.append(dict(scope=scope,state="GLOBAL_UDF_HOLD",reason=str(exc)))
    require(sha(gate)==gate_digest,"FIELD_GATE_CHANGED_DURING_AUDIT")
    return dict(schema="BUSTED.First97GlobalFieldBatch.v3",gate_sha256=gate_digest,
                expected_sources=inventory["expected_sources"],
                ready=sum(r["state"]=="GLOBAL_UDF_MEASURED_CANDIDATE" for r in rows),
                teacher_admission=0,training_started=False,rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("actor_dir",type=Path)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--signed-output",type=Path)
    modes.add_argument("--gate",type=Path)
    args=parser.parse_args()
    result=(audit_cohort(args.actor_dir,args.gate) if args.gate else
            regenerate_signed_candidates(args.actor_dir,args.signed_output) if args.signed_output else
            audit_actor(args.actor_dir))
    print(json.dumps(result,indent=2))
