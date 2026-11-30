"""Canonical camera-frame and seam-aware field domain proposals.

The source reference and native indexed mesh are never rewritten. The
display transform is an explicitly measured candidate, not canonical
pose/rights admission. Seam equivalence is a separate geometry working
representation; exact coincident XYZ alone never authorizes a join.
"""
import json
from pathlib import Path
import numpy as np
import trimesh
from .native_surface_scope_v4 import build,sha,load,need
from .native_field_audit_v3 import selected_geometry,signed_probe_candidate


def display_frame_candidate_v1(vertices,faces,cameras):
    """Recover a uniform transform that preserves source orthographic pixels.

    The eight source render angles are NOT the six generated target views.
    This establishes projection parity only, not front/pose correctness.
    """
    v,f=np.asarray(vertices),np.asarray(faces)
    center=np.asarray(cameras["display_center"],np.float64)
    scale=float(cameras["display_scale"])
    angles=np.asarray(cameras["view_angles"],np.float64)
    cam=np.asarray(cameras["camera_13"],np.float64)
    need(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all()
        and f.ndim==2 and f.shape[1]==3 and len(f) and f.dtype.kind in "iu"
        and f.min()>=0 and f.max()<len(v)
        and center.shape==(3,) and np.isfinite(center).all()
        and np.isfinite(scale) and scale>0
        and angles.shape==(8,) and np.array_equal(angles,np.arange(8)*45)
        and cam.shape==(8,13) and np.isfinite(cam).all()
        and (cam[:,12]>0).all(),"CANONICAL_DISPLAY_DOMAIN")
    t=np.eye(4);t[:3,:3]*=scale;t[:3,3]=-center*scale
    axes=cam[:,3:12].reshape(8,3,3)
    need(np.allclose(axes@axes.transpose(0,2,1),np.eye(3),atol=1e-9,rtol=0)
        and np.allclose(np.linalg.det(axes),1,atol=1e-9,rtol=0),
        "CANONICAL_DISPLAY_CAMERA_AXES")
    normalized=cam.copy()
    normalized[:,:3]=(cam[:,:3]-center)*scale
    normalized[:,12]*=scale
    rad=np.deg2rad(angles)
    radial=np.column_stack((np.sin(rad),np.zeros(8),np.cos(rad)))
    right=np.column_stack((-np.cos(rad),np.zeros(8),np.sin(rad)))
    expected=np.column_stack((2*radial,right,np.tile([0,1,0],(8,1)),-radial,np.ones(8)))
    need(np.allclose(normalized,expected,atol=1e-8,rtol=0),"CANONICAL_DISPLAY_CAMERA_POLICY_DRIFT")
    used=np.unique(f)
    original=v[used]
    canonical=(original-center)*scale
    need(np.max(np.abs(canonical))<=1+1e-8,"CANONICAL_DISPLAY_OUTSIDE_FIELD_DOMAIN")
    # Independently compare all projected native vertices under both frames.
    a=np.einsum("kvi,kji->kvj",original[None]-cam[:,None,:3],axes[:,:2])/cam[:,None,12:13]
    b=np.einsum("kvi,kji->kvj",canonical[None]-normalized[:,None,:3],axes[:,:2])/normalized[:,None,12:13]
    error=float(np.max(np.abs(a-b)))
    need(error<=1e-9,"CANONICAL_DISPLAY_PROJECTION_DRIFT")
    return dict(canonical_from_reference_yup=t.tolist(),
        transformed_camera_13=normalized.tolist(),projection_max_abs=error,
        selected_bounds_min=canonical.min(0).tolist(),selected_bounds_max=canonical.max(0).tolist(),
        observed_candidate_angles=[0,180],virtual_target_angles=[270,315,0,45,90,180],
        source_render_angles=angles.astype(int).tolist(),
        canonical_frame_admission=False,teacher_admission=False)


def scope_working_faces_v1(vertices,scope,report):
    """Only union endpoints of previously witnessed compatible seam pairs.

    Preserve each face and native address. Never global XYZ-weld or join
    distinct scopes. The union is a numeric proposal, not a proof that a
    seam is a true geometric continuation or that a solid is embedded.
    """
    v=np.asarray(vertices); f=np.asarray(scope["triangles"])
    ids=np.asarray(scope["native_face_ids"]); groups=np.asarray(scope["scope_candidate"])
    seam=np.asarray(scope["seam_candidate"]); reason=np.asarray(scope["seam_reason"])
    need(len(ids)==len(f)==len(groups) and len(np.unique(ids))==len(ids)
        and seam.shape==(len(reason),6),"SCOPE_WORKING_DOMAIN")
    names=report["seam_reason_names"]
    permitted={i for i,name in enumerate(names) if name in (
        "compatible","compatible_unknown_slr","compatible_rigid","compatible_rigid_unknown_slr")}
    need("compatible" in names and "compatible_unknown_slr" in names,"SCOPE_WORKING_REASON_NAMESPACE")
    lookup={int(n):i for i,n in enumerate(ids)}
    parent=np.arange(len(v),dtype=np.int64)
    def find(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]];a=parent[a]
        return a
    def join(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    joined=0
    for (a,b,u,w,x,y),code in zip(seam,reason):
        if int(code) not in permitted:continue
        need(int(a) in lookup and int(b) in lookup,"SCOPE_WORKING_SEAM_FACE")
        i,j=lookup[int(a)],lookup[int(b)]
        need(groups[i]==groups[j] and u in f[i] and w in f[i]
            and x in f[j] and y in f[j] and np.array_equal(v[u],v[y])
            and np.array_equal(v[w],v[x]),"SCOPE_WORKING_SEAM_DRIFT")
        join(int(u),int(y));join(int(w),int(x));joined+=1
    mapped=np.array([find(i) for i in range(len(v))],np.int64)[f]
    need(np.array_equal(v[mapped],v[f]),"SCOPE_WORKING_COORDINATE_DRIFT")
    return mapped,joined


def inspect_native_actor_v1(actor,*,sign_probe_faces=16,pair_budget=32768,backend='cpu'):
    """Read immutable native evidence, derive reviewable field/domain candidates."""
    need(backend in ('cpu','cuda'),'SCOPE_BACKEND')
    actor=Path(actor).resolve()
    scope,report=build(actor)
    r=json.loads((actor/"RECEIPT.json").read_text())
    need(sha(actor/"CAMERAS.json")==r["files"].get("CAMERAS.json"),
        "CANONICAL_CAMERA_HASH")
    g=load(actor/"NATIVE_GEOMETRY.npz")
    v,f,ids,selected=selected_geometry(g,r)
    frame=display_frame_candidate_v1(v,f[selected],json.loads((actor/"CAMERAS.json").read_text()))
    mapped,joined=scope_working_faces_v1(v,scope,report)
    from .native_scope_boundary_evidence_v1 import scope_boundary_evidence_v1
    boundary=scope_boundary_evidence_v1(v,mapped,scope)
    tf=np.asarray(frame['canonical_from_reference_yup'],np.float64)
    canonical=(v@tf[:3,:3].T+tf[:3,3]).astype(np.float32).astype(np.float64)
    rows=[];kinds=[]
    ptr,order=scope["scope_indptr"],scope["scope_face_rows"]
    for i in range(len(ptr)-1):
        ix=order[ptr[i]:ptr[i+1]]
        mesh=trimesh.Trimesh(vertices=v,faces=mapped[ix],process=False)
        mesh.remove_unreferenced_vertices()
        kind=-1;status="DOMAIN_UNRESOLVED";embedding=None
        if mesh.is_volume and np.all(mesh.area_faces>0):
            try:
                from .closed_scope_embedding_review_v1 import closed_scope_embedding_review_v1
                embedding=closed_scope_embedding_review_v1(v,mapped[ix],backend=backend)
                embedding["native_face_pair_examples"]=[[int(scope["native_face_ids"][ix[a]]),int(scope["native_face_ids"][ix[b]])]
                    for a,b in embedding.get("face_pair_examples",[])]
                need(embedding["numeric_clear"],"CLOSED_EMBEDDING_HOLD:"+embedding["state"])
                p=signed_probe_candidate(v,mapped[ix],max_faces=sign_probe_faces,pair_budget=pair_budget,backend=backend)
                kind=0;status="CLOSED_TOPOLOGY_EMBEDDING_AND_SIGN_NUMERIC_CANDIDATE"
            except (ValueError,RuntimeError) as e:status="CLOSED_SIGN_HOLD:"+str(e)
        # Do not label every indexed boundary OPEN: it can be a UV/primitive
        # seam or a missing face. OPEN requires independent sheet authority.
        native_kind=kind
        ct=canonical[mapped[ix]]
        ca=np.linalg.norm(np.cross(ct[:,1]-ct[:,0],ct[:,2]-ct[:,0]),axis=1)
        collapsed=int((ca==0).sum())
        if kind==0 and collapsed:
            kind=-1
            status="CANONICAL_FP32_COLLAPSE_SIGN_HOLD"
        kinds.append(kind)
        labels,counts=np.unique(scope["slr_candidate"][ix],return_counts=True)
        rows.append(dict(scope_id=i,faces=len(ix),
            indexed_shells=len(np.unique(scope["native_shell"][ix])),
            topology_watertight=bool(mesh.is_watertight),
            winding_consistent=bool(mesh.is_winding_consistent),
            status=status,native_kind_candidate=native_kind,canonical_kind_candidate=kind,
            canonical_fp32_zero_area_faces=collapsed,slr_face_counts={str(int(k)):int(n) for k,n in zip(labels,counts)},
            embedding_review=embedding,boundary_evidence=boundary[i],signed_field_admission=False))
    return dict(schema="BUSTED.NativeScopeFrameReview.v1",
        native_receipt_sha256=sha(actor/"RECEIPT.json"),
        frame=frame,scope_candidates=len(kinds),seam_pair_candidates_joined=joined,
        selected_faces=int(selected.sum()),unselected_faces=int((~selected).sum()),
        indexed_shells=report["native_shells"],rows=rows,
        teacher_admission=False,model_batch_bound=False,
        review_candidate=dict(native_receipt_sha256=sha(actor/"RECEIPT.json"),
            source_sha256=r["source_sha256"],scene_sha256=r["scene_sha256"],decision_sha256=r["decision_sha256"],
            native_face_ids=scope["native_face_ids"].tolist(),
            working_face_indices=mapped.tolist(),
            face_scope_ids=scope["scope_candidate"].tolist(),scope_ids=list(range(len(kinds))),
            scope_kind=kinds,canonical_from_reference_yup=frame["canonical_from_reference_yup"],
            inventory_complete=False))
