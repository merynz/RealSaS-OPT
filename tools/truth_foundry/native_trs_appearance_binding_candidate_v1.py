"""F12 candidate transport on an independently bound compact actor domain.

Retain measured material parameter types. Only base-color rows can construct
the existing NativeMaterialAppearanceV1 target. Diffuse rows are retained as
typed evidence, not converted into a base-color teacher. This is not admission.
"""
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_material_appearance_v1 import NativeMaterialAppearanceV1
from .native_reference_render_plan_v1 import array_digest_v1
from .native_trs_structural_binding_candidate_v1 import verify_native_trs_structural_binding_candidate_v1
from .native_source_appearance_v8 import POLICY, TYPED_POLICY
from .native_material_workflow_candidate_v1 import SPEC_GLOSS

SCHEMA = "BUSTED.NativeTRSAppearanceBindingCandidate.v1"


def _need(ok, reason):
    if not ok:
        raise ValueError("NATIVE_TRS_APPEARANCE_" + reason)


def measurement_evidence_sha256_v1(receipt, samples):
    """External retained receipt + actual NPZ array content pin."""
    return digest_json(dict(receipt=receipt,
        arrays={k:array_digest_v1(v) for k,v in samples.items()}))


def replay_appearance_measurement_candidate_v1(raw_candidate, receipt, samples, *,
        expected_evidence_sha256):
    """Verify saved evidence without claiming a fresh shader evaluation."""
    _need(type(receipt) is dict and receipt.get("teacher_admission") is False
        and measurement_evidence_sha256_v1(receipt, samples)==expected_evidence_sha256,
        "EVIDENCE_PIN")
    a=raw_candidate["arrays"]; source=raw_candidate["identity"]
    typed="identity" in receipt
    m=receipt["identity" if typed else "measurement"]
    _need(digest_json(m)==receipt["measurement_sha256"]
        and m["raw_source_candidate_sha256"]==raw_candidate["candidate_sha256"]
        and m["schema"]==("BUSTED.NativeTypedSourceAppearanceMeasurementCandidate.v8" if typed
                          else "BUSTED.NativeSourceAppearanceMeasurement.v8")
        and m["policy"]==(TYPED_POLICY if typed else POLICY), "MEASUREMENT_PIN")
    fields={"face_ids","barycentric","uv","rgba","parameter_ids"} if typed else {
        "face_ids","barycentric","uv","independent_rgba","area_fractions","mass"}
    _need(set(samples)==fields, "SAMPLE_FIELDS")
    ids,b,uv=(np.asarray(samples[k]) for k in ("face_ids","barycentric","uv"))
    rgba=np.asarray(samples["rgba" if typed else "independent_rgba"])
    n=len(ids)
    _need(ids.dtype==np.int64 and ids.shape==(n,) and 0<n<=2_000_000
        and np.all((ids>=0)&(ids<len(a["faces"])))
        and b.shape==(n,3) and uv.shape==(n,2) and rgba.shape==(n,4)
        and all(x.dtype.kind=="f" and np.isfinite(x).all() for x in (b,uv,rgba))
        and np.all((b>=0)&(b<=1)) and np.allclose(b.sum(1),1,atol=1e-6,rtol=0)
        and np.all((rgba>=0)&(rgba<=1))
        and receipt["samples"]==n
        and all(array_digest_v1(samples[k])==m[k+"_sha256"]
                for k in ("face_ids","barycentric","uv")), "SAMPLE_DOMAIN")
    pred_uv=np.einsum("na,nad->nd",b.astype(np.float64),
                      a["triangle_uv_gltf"][ids].astype(np.float64))
    _need(float(np.max(abs(pred_uv-uv)))<=2e-6,"UV_REPLAY")
    mids=a["material_ids"][ids]
    params=np.zeros(n,np.int8)
    for mid in np.unique(mids):
        mat={} if mid==-1 else source["materials"][int(mid)]
        sg=mat.get("extensions",{}).get(SPEC_GLOSS)
        params[mids==mid]=int(sg is not None)
        texture=(sg.get("diffuseTexture") if sg is not None else
                 mat.get("pbrMetallicRoughness",{}).get("baseColorTexture"))
        if texture is not None:
            _need(bool(a["triangle_uv_valid"][ids[mids==mid]].all()),"TEXTURED_UV_HOLD")
    if typed:
        _need(m.get("teacher_admission") is False and m.get("full_shader_qualified") is False
            and receipt.get("base_color_claim") is False
            and m.get("parameter_namespace")==["BASE_COLOR_RGBA","DIFFUSE_RGBA"]
            and digest_json(source["material_workflow_candidate"])==m["material_workflow_sha256"]
            and samples["parameter_ids"].dtype==np.int8
            and np.array_equal(params,samples["parameter_ids"])
            and all(array_digest_v1(samples[k])==m[k+"_sha256"]
                    for k in ("rgba","parameter_ids"))
            and 0<=receipt["independent_rgba_max_abs"]<=2e-5
            and 0<=receipt["independent_uv_max_abs"]<=2e-6, "TYPED_MEASUREMENT")
        # Retained typed court uses exactly three barycentric permutations
        # per native face. No inferred quadrature on arbitrary sample banks.
        code=np.argmax(b,axis=1)
        pattern=np.full_like(b,.25);pattern[np.arange(n),code]=.5
        _need(np.array_equal(pattern,b)
            and n==3*len(a["faces"]) and receipt["faces"]==len(a["faces"])
            and len(np.unique(ids*3+code))==n,"TYPED_QUADRATURE")
        fractions=np.full(n,1./3,np.float64)
    else:
        _need(not params.any() and receipt.get("witness_bound") is False
            and 0<=receipt["max_rgba_abs"]<=2e-5
            and 0<=receipt["max_uv_abs"]<=2e-6,
            "BASE_MEASUREMENT")
        # Independent sampler bytes are separately pinned. A nonzero
        # comparison residual need not produce identical evaluator bytes.
        if receipt["max_rgba_abs"]==0:
            _need(array_digest_v1(rgba)==m["rgba_sha256"],"RGBA_REPLAY")
        fractions=np.asarray(samples["area_fractions"])
        _need(fractions.shape==(n,) and fractions.dtype.kind=="f"
            and np.isfinite(fractions).all() and np.all(fractions>0)
            and len(np.unique(ids))==receipt["covered_faces"],"BASE_QUADRATURE")
    _need(np.all(np.bincount(ids,weights=fractions,minlength=len(a["faces"]))<=1+1e-6),
        "QUADRATURE_OVERWEIGHT")
    return dict(face_ids=ids,barycentric=b,uv=uv,rgba=rgba,
        parameter_ids=params,area_fractions=fractions,typed=typed)


def scope_appearance_samples_candidate_v1(measured, source_to_actor_face, actor_faces,
                                           bind_xyz):
    """Recompute actual bind-chart mass; never reuse old scene-chart mass."""
    ids=measured["face_ids"]
    fmap=np.asarray(source_to_actor_face); f=np.asarray(actor_faces)
    xyz=np.asarray(bind_xyz,dtype=np.float64)
    _need(fmap.ndim==1 and fmap.dtype==np.int64
        and np.all((fmap>=-1)&(fmap<len(f)))
        and np.array_equal(np.sort(fmap[fmap>=0]),np.arange(len(f)))
        and f.ndim==2 and f.shape[1]==3 and f.dtype==np.int64
        and xyz.ndim==2 and xyz.shape[1]==3 and np.isfinite(xyz).all()
        and np.all((f>=0)&(f<len(xyz))) and np.all((ids>=0)&(ids<len(fmap))),
        "ACTOR_DOMAIN")
    local=fmap[ids]
    tri=xyz[f]
    area=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=-1)
    _need(np.isfinite(area).all(),"AREA_DOMAIN")
    actor_rows=np.flatnonzero(local>=0)
    positive=area[local[actor_rows]]>0
    rows=actor_rows[positive]
    _need(len(rows)>0,"ACTOR_SAMPLE_HOLD")
    mass=area[local[rows]]*measured["area_fractions"][rows]
    _need(np.isfinite(mass).all() and np.all(mass>0),"MASS_DOMAIN")
    return dict(source_sample_rows=rows,source_face_ids=ids[rows],
        face_ids=local[rows],barycentric=measured["barycentric"][rows],
        uv=measured["uv"][rows],rgba=measured["rgba"][rows],
        parameter_ids=measured["parameter_ids"][rows],mass=mass,
        excluded_scene_samples=int(len(ids)-len(actor_rows)),
        excluded_zero_area_samples=int(len(actor_rows)-len(rows)))


@torch.no_grad()
def prepare_native_trs_appearance_binding_candidate_v1(raw_candidate, record, payload, *,
        policy, structural_identity, expected_structural_binding_sha256,
        measurement_receipt, measurement_samples, expected_evidence_sha256):
    """Actual structural owner replay, exact compact address, typed F12 candidate."""
    bound=verify_native_trs_structural_binding_candidate_v1(raw_candidate,record,payload,
        policy=policy,identity=structural_identity,
        expected_binding_sha256=expected_structural_binding_sha256)
    w=payload["witness"];d=bound["actor_domain"]
    measured=replay_appearance_measurement_candidate_v1(raw_candidate,measurement_receipt,
        measurement_samples,expected_evidence_sha256=expected_evidence_sha256)
    scoped=scope_appearance_samples_candidate_v1(measured,d["source_to_actor_face"],
        d["faces"],w.vertices.detach().cpu().numpy())
    _need(np.array_equal(d["native_face_ids"][scoped["face_ids"]],scoped["source_face_ids"]),
        "ADDRESS_ROUNDTRIP")
    base=scoped["parameter_ids"]==0
    identity=dict(schema=SCHEMA,
        structural_binding_sha256=expected_structural_binding_sha256,
        source_candidate_sha256=record.source_candidate_sha256,
        binder_sha256=record.candidate_sha256,witness_sha256=w.receipt_sha256(),
        actor_domain_sha256=d["domain_sha256"],measurement_evidence_sha256=expected_evidence_sha256,
        source_measurement_sha256=measurement_receipt["measurement_sha256"],
        arrays={k:array_digest_v1(v) for k,v in scoped.items() if isinstance(v,np.ndarray)},
        excluded_scene_samples=scoped["excluded_scene_samples"],
        excluded_zero_area_samples=scoped["excluded_zero_area_samples"],
        base_samples=int(base.sum()),diffuse_samples=int((~base).sum()),
        base_color_state="BOUND_CANDIDATE" if base.any() else "WITHHELD_NO_BASE_COLOR",
        diffuse_state="TYPED_EVIDENCE_ONLY" if (~base).any() else "NO_TYPED_DIFFUSE_ROWS",
        mass_policy="ACTOR_NATIVE_BIND_AREA_EXPLICIT_QUADRATURE_V1",
        source_purpose=structural_identity["source_purpose"],
        full_shader_qualified=False,teacher_admission=False,training_admission=False)
    pin=digest_json(identity)
    target=None
    if base.any():
        t=lambda k:torch.from_numpy(scoped[k][base].copy()).to(w.vertices.device)
        target=NativeMaterialAppearanceV1(t("face_ids"),t("barycentric"),t("rgba"),
                                          t("mass"),pin)
    return dict(identity=identity,binding_sha256=pin,base_target=target,
                scoped_samples=scoped,teacher_admission=False)


def verify_native_trs_appearance_binding_candidate_v1(*args, identity,
        expected_binding_sha256, retained_scoped_samples=None, **kwargs):
    if retained_scoped_samples is not None:
        if "measurement_receipt" in kwargs or "measurement_samples" in kwargs:
            raise ValueError("NATIVE_TRS_APPEARANCE_MIXED_EVIDENCE")
        return replay_retained_native_trs_appearance_binding_v1(*args,identity=identity,
            expected_binding_sha256=expected_binding_sha256,retained_scoped_samples=retained_scoped_samples,**kwargs)
    _need(type(identity) is dict and identity.get("teacher_admission") is False
        and identity.get("training_admission") is False
        and digest_json(identity)==expected_binding_sha256,"BINDING_PIN")
    result=prepare_native_trs_appearance_binding_candidate_v1(*args,**kwargs)
    _need(result["identity"]==identity and result["binding_sha256"]==expected_binding_sha256,
        "BINDING_REPLAY")
    return result


@torch.no_grad()
def replay_retained_native_trs_appearance_binding_v1(raw_candidate,record,payload,*,policy,
        structural_identity,expected_structural_binding_sha256,identity,expected_binding_sha256,
        expected_evidence_sha256,retained_scoped_samples):
    """Transport exact previously verified scoped bytes, not fresh measurement.

    The externally pinned existing binding commits the independent measurement
    evidence and every compact sample. Recheck source join, domain, UV, typed
    parameter and bind measure. Do not manufacture the missing original bank.
    """
    bound=verify_native_trs_structural_binding_candidate_v1(raw_candidate,record,payload,
        policy=policy,identity=structural_identity,expected_binding_sha256=expected_structural_binding_sha256)
    w=payload["witness"];d=bound["actor_domain"];a=raw_candidate["arrays"]
    _need(type(identity) is dict and digest_json(identity)==expected_binding_sha256
        and identity.get("schema")==SCHEMA
        and identity.get("structural_binding_sha256")==expected_structural_binding_sha256
        and identity.get("binder_sha256")==record.candidate_sha256
        and identity.get("source_candidate_sha256")==record.source_candidate_sha256
        and identity.get("actor_domain_sha256")==d["domain_sha256"]
        and identity.get("witness_sha256")==w.receipt_sha256()
        and identity.get("source_purpose")==structural_identity["source_purpose"]
        and identity.get("measurement_evidence_sha256")==expected_evidence_sha256
        and type(expected_evidence_sha256) is str and len(expected_evidence_sha256)==64
        and identity.get("mass_policy")=="ACTOR_NATIVE_BIND_AREA_EXPLICIT_QUADRATURE_V1"
        and all(identity.get(k) is False for k in ("teacher_admission","training_admission","full_shader_qualified")),
        "RETAINED_BINDING_PIN")
    fields={"source_sample_rows","source_face_ids","face_ids","barycentric","uv","rgba","parameter_ids","mass"}
    _need(type(retained_scoped_samples) is dict and set(retained_scoped_samples)==fields
        and set(identity["arrays"])==fields
        and all(array_digest_v1(v)==identity["arrays"][k] for k,v in retained_scoped_samples.items()),
        "RETAINED_ARRAY_PIN")
    q=retained_scoped_samples
    ids,src,rows,params=(q[k] for k in ("face_ids","source_face_ids","source_sample_rows","parameter_ids"))
    n=len(ids);b,uv,rgba,mass=(q[k] for k in ("barycentric","uv","rgba","mass"))
    _need(0<n<=2_000_000 and all(x.shape==(n,) and x.dtype==np.int64 for x in (ids,src,rows))
        and params.shape==(n,) and params.dtype==np.int8 and np.isin(params,[0,1]).all()
        and np.all((ids>=0)&(ids<len(d["faces"]))) and np.array_equal(d["native_face_ids"][ids],src)
        and np.all(rows>=0) and np.all(np.diff(rows)>0)
        and b.shape==(n,3) and uv.shape==(n,2) and rgba.shape==(n,4) and mass.shape==(n,)
        and all(x.dtype.kind=="f" and np.isfinite(x).all() for x in (b,uv,rgba,mass))
        and np.all((b>=0)&(b<=1)) and np.allclose(b.sum(1),1,atol=1e-6,rtol=0)
        and np.all((rgba>=0)&(rgba<=1)) and np.all(mass>0),"RETAINED_SAMPLE_DOMAIN")
    replay_uv=np.einsum("na,nad->nd",b.astype(np.float64),a["triangle_uv_gltf"][src].astype(np.float64))
    _need(np.max(abs(replay_uv-uv))<=2e-6,"RETAINED_UV_REPLAY")
    mids=a["material_ids"][src]; actual=np.zeros(n,np.int8)
    for mid in np.unique(mids):
        mat={} if mid==-1 else raw_candidate["identity"]["materials"][int(mid)]
        sg=mat.get("extensions",{}).get(SPEC_GLOSS)
        actual[mids==mid]=int(sg is not None)
        texture=sg.get("diffuseTexture") if sg is not None else mat.get("pbrMetallicRoughness",{}).get("baseColorTexture")
        if texture is not None:
            _need(bool(a["triangle_uv_valid"][src[mids==mid]].all()),"RETAINED_TEXTURED_UV")
    tri=w.vertices.detach().cpu().numpy().astype(np.float64)[d["faces"]]
    area=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=-1)
    sums=np.bincount(ids,weights=mass,minlength=len(area))
    _need(np.array_equal(params,actual) and np.all(area[ids]>0)
        and np.all(sums<=area*(1+1e-6)),"RETAINED_TYPED_MASS")
    base=params==0
    _need(identity["base_samples"]==int(base.sum()) and identity["diffuse_samples"]==int((~base).sum())
        and identity["base_color_state"]==("BOUND_CANDIDATE" if base.any() else "WITHHELD_NO_BASE_COLOR")
        and identity["diffuse_state"]==("TYPED_EVIDENCE_ONLY" if (~base).any() else "NO_TYPED_DIFFUSE_ROWS"),
        "RETAINED_STATE")
    target=None
    if base.any():
        tensor=lambda k:torch.from_numpy(q[k][base].copy()).to(w.vertices.device)
        target=NativeMaterialAppearanceV1(tensor("face_ids"),tensor("barycentric"),tensor("rgba"),
                                          tensor("mass"),expected_binding_sha256)
    return dict(identity=identity,binding_sha256=expected_binding_sha256,base_target=target,
        scoped_samples=q,teacher_admission=False,measurement_reexecuted=False,
        transport_policy="RETAINED_SCOPED_APPEARANCE_BYTES_V1")
