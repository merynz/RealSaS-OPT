"""LOD0 source-alpha centre-ray diagnostic; never footprint visibility truth."""
import numpy as np


def compose_native_alpha_centres_v1(bank, *, hit_alpha, tie_epsilon):
    """Front-to-back alpha-over on original CSR addresses.

    Depth ties/parallel uncertainty withhold the entire pixel. No inferred
    ownership, AA/mip equivalence, physical transmission or admission.
    Alpha is effective glTF point opacity (after OPAQUE/MASK/BLEND policy).
    """
    def need(ok):
        if not ok:
            raise ValueError('NATIVE_ALPHA_CENTRE_DOMAIN')
    h,w=bank['height'],bank['width']
    ip=np.asarray(bank['indptr']);ids=np.asarray(bank['face_ids']);z=np.asarray(bank['depth'])
    b=np.asarray(bank['barycentric']);a=np.asarray(hit_alpha,dtype=np.float64)
    tie=np.asarray(bank['depth_tie']);parallel=np.asarray(bank['parallel_uncertain'])
    need(type(h) is int and type(w) is int and 0<h<=2048 and 0<w<=2048
         and ip.shape==(h*w+1,) and ip.dtype.kind in 'iu' and ip[0]==0
         and ip[-1]==len(ids)<=16_000_000 and np.all(ip[1:]>=ip[:-1])
         and ids.ndim==1 and ids.dtype.kind in 'iu' and np.all(ids>=0)
         and z.shape==a.shape==ids.shape and b.shape==(len(ids),3)
         and np.isfinite(z).all() and np.all(z>0) and np.isfinite(b).all()
         and np.all(b>=0) and np.allclose(b.sum(1),1,atol=1e-10,rtol=0)
         and np.isfinite(a).all() and np.all((a>=0)&(a<=1))
         and tie.shape==parallel.shape==(h,w) and tie.dtype==parallel.dtype==np.bool_
         and type(tie_epsilon) in (float,int) and np.isfinite(tie_epsilon) and tie_epsilon>=0)
    counts=np.diff(ip.astype(np.int64));rows=np.repeat(np.arange(h*w,dtype=np.int64),counts)
    same=rows[1:]==rows[:-1];dz=np.diff(z)
    need(np.all(dz[same]>=0))
    computed=np.zeros(h*w,bool);computed[rows[1:][same&(dz<=tie_epsilon)]]=True
    need(np.array_equal(computed,tie.ravel()))
    known=~(computed|parallel.ravel());trans=np.ones(h*w,np.float64)
    contribution=np.zeros(len(ids),np.float64)
    # One pass over hit depth, vectorized across rays. Bound total iterations
    # by actual maximum depth; each retained hit is visited exactly once.
    active=np.flatnonzero(known&(counts>0))
    for layer in range(int(counts[active].max(initial=0))):
        ix=ip[active]+layer
        contribution[ix]=trans[active]*a[ix]
        trans[active]*=1.-a[ix]
        active=active[counts[active]>layer+1]
    alpha=1.-trans
    summed=np.bincount(rows,weights=contribution,minlength=h*w)
    need(np.max(np.abs(summed[known]-alpha[known]),initial=0)<=1e-12)
    # Unknown pixels have a separate validity mask, not a transparent label.
    return dict(hit_contribution=contribution,centre_alpha=alpha.reshape(h,w),
        centre_known=known.reshape(h,w),teacher_admission=False,
        pixel_footprint_qualified=False,source_transmittance_qualified=False)


def measure_native_alpha_centres_candidate_v1(source,*,raw_candidate,plan,arrays,ray_receipt,
        expected_ray_receipt_sha256,view_index,ray_root):
    """Reuse a pinned retained render stack, sample source alpha at each hit.

    No rendering, no fresh geometry, no F06 or Stage B qualification.
    A caller-supplied external receipt pin is required; this does not prove
    independently measured footprint or material intervention evidence.
    """
    from pathlib import Path
    from hashlib import sha256
    from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
    from .native_reference_render_plan_v1 import verify_reference_render_plan_v1,array_digest_v1
    from .native_reference_ray_bank_v8 import replay_ray_bank_v8
    from .native_reference_observation_v8 import observation_view_faces_v8,material_specs_v8,_array_pin
    from .native_source_gauge_v8 import _valid
    from .native_source_appearance_v8 import (
        evaluate_native_gltf_appearance_v8,evaluate_native_gltf_typed_appearance_candidate_v8)
    import json
    def need(ok):
        if not ok:raise ValueError("NATIVE_ALPHA_CENTRE_SOURCE_PIN")
    a,i=_valid(raw_candidate);verify_reference_render_plan_v1(plan,arrays)
    base=plan["base"];level=ray_receipt.get("level");identity=base.get("observation_identity")
    need(type(level) is int and 0<=level<3 and type(identity) is dict
         and type(view_index) is int and 0<=view_index<len(base["cameras"])
         and digest_json(ray_receipt)==expected_ray_receipt_sha256
         and ray_receipt.get("schema")=="BUSTED.SourceObservationRayDiagnostic.v8"
         and ray_receipt.get("teacher_admission") is False
         and ray_receipt.get("render_plan_sha256")==plan["base_sha256"]
         and ray_receipt.get("recipe_sha256")==plan["jobs"][level]["recipe_sha256"]
         and ray_receipt.get("observation_policy_sha256")==base["appearance_policy_sha256"]
         and ray_receipt.get("source_asset_sha256")==base["source_asset_sha256"]==i["source_asset_sha256"])
    for k,q in (("faces","faces"),("face_material_privileged","material_ids"),
                ("face_owner_privileged","primitive_owner"),("triangle_uv","triangle_uv_gltf"),
                ("triangle_uv_valid","triangle_uv_valid")):
        need(np.array_equal(arrays[k],a[q]))
    c=base["cameras"][view_index];row=ray_receipt["views"][view_index];r=row["render_stack"]
    expected_file=("GEOMETRIC_" if r.get("identical_to_geometric") else "RENDER_")+str(view_index)+".npz"
    need(row["view"]==c["view"] and r["file"]==expected_file)
    file=Path(ray_root)/expected_file
    need(file.stat().st_size<=512*1024**2 and sha256(file.read_bytes()).hexdigest()==r["sha256"])
    with np.load(file,allow_pickle=False) as bankfile:
        need(set(bankfile.files)=={"indptr","face_ids","barycentric","depth","depth_tie","parallel_uncertain"})
        bank={k:bankfile[k] for k in bankfile.files}
    bank.update(height=base["height"],width=base["width"])
    ids=bank["face_ids"];bary=bank["barycentric"];need(len(ids)==r["hits"] and len(ids)>0)
    raw=Path(source).read_bytes();need(sha256(raw).hexdigest()==i["source_asset_sha256"])
    specs=material_specs_v8(json.loads(raw),rgb_policy=identity["rgb_policy"],
        material_workflow_sha256=identity.get("material_workflow_sha256"))
    selected=np.asarray(plan["jobs"][level]["selected_faces"],dtype=np.int64)
    visible,_=observation_view_faces_v8(arrays,selected,c,np.array([m["double_sided"] for m in specs],bool))
    need(_array_pin(visible)==row["render_face_ids_sha256"] and np.isin(ids,visible).all())
    replay=replay_ray_bank_v8(bank,arrays["reference_vertices_source_world"],arrays["faces"],c)
    # Bounded existing F12 sampler; one diagnostic view may be held if over cap.
    evaluate=(evaluate_native_gltf_typed_appearance_candidate_v8 if "material_workflow_candidate" in i
              else evaluate_native_gltf_appearance_v8)
    m=evaluate(source,raw_candidate=raw_candidate,face_ids=ids,barycentric=bary)
    result=compose_native_alpha_centres_v1(bank,hit_alpha=m["rgba"][:,3],tie_epsilon=ray_receipt["tie_epsilon"])
    report=dict(schema="BUSTED.NativeAlphaCentreDiagnosticCandidate.v1",
        raw_source_candidate_sha256=raw_candidate["candidate_sha256"],render_plan_sha256=plan["base_sha256"],
        ray_receipt_sha256=expected_ray_receipt_sha256,render_stack_sha256=r["sha256"],
        source_appearance_measurement_sha256=m["measurement_sha256"],view=c["view"],
        max_ray_replay_abs=replay,arrays_sha256={k:array_digest_v1(v) for k,v in result.items() if isinstance(v,np.ndarray)},
        teacher_admission=False,pixel_footprint_qualified=False,source_transmittance_qualified=False)
    return dict(identity=report,measurement_sha256=digest_json(report),**result)
