"""Cross-runtime replay of externally pinned projected F16 deliveries.

Retained bytes remain immutable. A new runtime digest is permitted only after
exact identity/address/channel checks and tight numerical comparison of
recomputed affine quantities. Never grant training authority.
"""
import hashlib
import io
import json
import numpy as np
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from .native_reference_render_plan_v1 import array_digest_v1

_DERIVED={"chart_transforms","inverse_bind","bind_parameters","global_placement",
          "reference_joints","posed_xyz","translation"}
_PROJECTION_METRICS={"max_skin_matrix_abs","max_source_vertex_l2"}
_GRID_METRICS={"source_surface_abs_max","source_joint_abs_max",
              "mechanical_joint_abs_max","quantization_max_abs","quantization_max_l2"}
_FILES={"PROJECTED_F16.json","PROJECTION_IDENTITY.json","MECHANICAL_GRID.json",
        "PROJECTED_ARRAYS.npz","AXIS_SEQUENCE.npz","ACTION_CHANNELS.npz"}

def verify_projected_f16_runtime_replay_v1(current,*,delivery,file_bytes,expected_source_split="VAL"):
    """Delivery must originate from the separately externally pinned RESULTS.
    
    Return a detailed comparison, including on mismatch. The caller must
    refuse model execution unless passed=True. Only file bytes pinned by the
    external delivery are read, not self-issued runtime identities.
    """
    errors=[];measure={}
    def need(ok,name):
        if not ok:errors.append(name)
    need(delivery["status"]=="PASS_PROJECTED_BINDING_CANDIDATE_ONLY"
         and expected_source_split in ("VAL","TRAIN")
         and delivery["source_split"]==expected_source_split and delivery["training_admission"] is False,
         "DELIVERY_AUTHORITY")
    need(set(file_bytes)==set(delivery["files"])==_FILES,"FILE_SET")
    for name,b in file_bytes.items():
        need(type(b) is bytes and hashlib.sha256(b).hexdigest()==delivery["files"].get(name),
             "BYTE_PIN:"+name)
    if errors:return dict(passed=False,errors=errors,measurements=measure,training_admission=False)
    def read(k):return json.loads(file_bytes[k])
    def arrays(k):
        with np.load(io.BytesIO(file_bytes[k]),allow_pickle=False) as z:
            return {n:z[n] for n in z.files}
    old=read("PROJECTED_F16.json");oi=read("PROJECTION_IDENTITY.json");og=read("MECHANICAL_GRID.json")
    ci=current["identity"];pi=current["projection"]["identity"];cg=current["mechanical_grid"]
    need(digest_json(old)==delivery["projected_binding_sha256"],"OLD_BINDING_PIN")
    need(digest_json(oi)==delivery["projection_sha256"]==old["projection_sha256"],"OLD_PROJECTION_PIN")
    need(digest_json(og)==old["mechanical_grid_sha256"],"OLD_GRID_PIN")
    need(digest_json(ci)==current["binding_sha256"],"RUNTIME_BINDING_PIN")
    need(digest_json(pi)==current["projection"]["binding_sha256"]==ci["projection_sha256"],"RUNTIME_PROJECTION_PIN")
    need(digest_json(cg)==ci["mechanical_grid_sha256"],"RUNTIME_GRID_PIN")
    def fields(a,b,except_keys,name):
        need(set(a)==set(b),name+":FIELDS")
        for k in (set(a)&set(b))-except_keys:
            need(a[k]==b[k],name+":"+k)
    fields(old,ci,{"projection_sha256","mechanical_grid_sha256","reference_joints_sha256"},"BINDING")
    fields(oi,pi,{"array_sha256"}|_PROJECTION_METRICS,"PROJECTION")
    fields(og,cg,_GRID_METRICS,"GRID")
    def scalar(a,b,name):
        ok=np.isfinite(a) and np.isfinite(b)
        delta=abs(a-b)
        measure[name]=dict(max_abs=float(delta) if ok else None,exact=bool(a==b))
        need(ok and delta<=1e-10+1e-12*abs(a),name)
    for k in _PROJECTION_METRICS:
        scalar(oi[k],pi[k],"PROJECTION:"+k)
    for k in _GRID_METRICS:
        scalar(og[k],cg[k],"GRID:"+k)
    need(0<=pi["max_skin_matrix_abs"]<=1e-8 and 0<=pi["max_source_vertex_l2"]<=2e-5,
         "RUNTIME_REPLAY_TOLERANCE")
    retained=arrays("PROJECTED_ARRAYS.npz");now=current["projection"]["arrays"]
    need(set(retained)==set(now)==set(oi["array_sha256"])==set(pi["array_sha256"]),"ARRAY_SET")
    def compare(a,b,k,approx=False):
        need(a.shape==b.shape and a.dtype==b.dtype,k+":DOMAIN")
        if a.shape!=b.shape or a.dtype!=b.dtype:return
        exact=bool(np.array_equal(a,b))
        if approx:
            finite=bool(np.isfinite(a).all() and np.isfinite(b).all())
            delta=float(np.max(np.abs(a-b),initial=0.)) if finite else None
            measure[k]=dict(exact=exact,max_abs=delta)
            need(finite and bool(np.allclose(a,b,atol=1e-10,rtol=1e-12)),k+":NUMERIC")
        else:
            measure[k]=dict(exact=exact)
            need(exact,k+":EXACT")
    for k in sorted(set(retained)&set(now)):
        a,b=retained[k],now[k]
        need(array_digest_v1(a)==oi["array_sha256"].get(k),"OLD_ARRAY:"+k)
        need(array_digest_v1(b)==pi["array_sha256"].get(k),"RUNTIME_ARRAY:"+k)
        compare(a,b,"ARRAY:"+k,k in _DERIVED)
    need(array_digest_v1(retained["reference_joints"])==old["reference_joints_sha256"],"OLD_JOINT_PIN")
    need(array_digest_v1(now["reference_joints"])==ci["reference_joints_sha256"],"RUNTIME_JOINT_PIN")
    seq={k:v.detach().cpu().numpy() for k,v in vars(current["sequence"]).items()}
    ch=current["channels"]
    channels=dict(role_ids=ch["role_ids"],role_known=ch["role_known"],
        **{"parent_"+k:v for k,v in ch["parent_control_arrays"].items()},
        **{"attachment_"+k:v for k,v in ch["attachment_address_candidate"].items()})
    for name,b in (("AXIS_SEQUENCE.npz",seq),("ACTION_CHANNELS.npz",channels)):
        a=arrays(name);need(set(a)==set(b),name+":FIELDS")
        for k in sorted(set(a)&set(b)):compare(a[k],b[k],name+":"+k)
    return dict(passed=not errors,errors=errors,measurements=measure,
        policy="EXACT_DISCRETE_AND_SOURCE_BYTES_DERIVED_FP64_ATOL_1E_NEG10_RTOL_1E_NEG12_V1",
        retained_binding_sha256=delivery["projected_binding_sha256"],
        runtime_binding_sha256=current["binding_sha256"],
        retained_projection_sha256=delivery["projection_sha256"],
        runtime_projection_sha256=current["projection"]["binding_sha256"],
        training_admission=False,teacher_admission=False)


def verify_source_f16_runtime_profile_v1(current, *, retained_profile, expected_profile_sha256, expected_source_split="VAL"):
    """Replay the source F16 receipt before projected binding.

    Only the measurement fields of the optional expanded mechanical grid
    may differ numerically. Both receipts must independently hash, and the
    objective review (including source AXIS token and skin hashes), every
    owner channel, grid chart, config and state split must be identical.
    Return evidence, never a replacement source authority.
    """
    old=retained_profile;new=current["profile"]
    errors=[];measure={}
    def need(ok,name):
        if not ok:errors.append(name)
    need(digest_json(old)==expected_profile_sha256,"RETAINED_SOURCE_PROFILE_PIN")
    need(digest_json(new)==current["profile_sha256"],"RUNTIME_SOURCE_PROFILE_PIN")
    need(expected_source_split in ("VAL","TRAIN")
         and old.get("source_purpose",{}).get("split")==expected_source_split
         and all(old.get(k) is False and new.get(k) is False for k in
                 ("teacher_admission","training_admission","model_executed")),"SOURCE_AUTHORITY")
    need(set(old)==set(new),"SOURCE_PROFILE_FIELDS")
    gridkey="mechanical_grid_binding";pinkey="mechanical_grid_binding_sha256"
    for k in (set(old)&set(new))-{gridkey,pinkey}:
        need(old[k]==new[k],"SOURCE_PROFILE:"+k)
    if gridkey in old and gridkey in new:
        a,b=old[gridkey],new[gridkey]
        need(digest_json(a)==old.get(pinkey),"RETAINED_SOURCE_GRID_PIN")
        need(digest_json(b)==new.get(pinkey),"RUNTIME_SOURCE_GRID_PIN")
        need(set(a)==set(b),"SOURCE_GRID_FIELDS")
        for k in (set(a)&set(b))-_GRID_METRICS:
            need(a[k]==b[k],"SOURCE_GRID:"+k)
        for k in _GRID_METRICS:
            if k not in a or k not in b:
                errors.append("SOURCE_GRID_MISSING:"+k);continue
            x,y=a[k],b[k]
            finite=(type(x) in (int,float) and type(y) in (int,float)
                    and np.isfinite(x) and np.isfinite(y))
            delta=float(abs(x-y)) if finite else None
            measure[k]=dict(exact=x==y,max_abs=delta)
            need(finite and delta<=1e-10+1e-12*abs(x),"SOURCE_GRID_NUMERIC:"+k)
    else:
        need(gridkey not in old and gridkey not in new
             and pinkey not in old and pinkey not in new,"SOURCE_GRID_PRESENCE")
    return dict(passed=not errors,errors=errors,measurements=measure,
        retained_source_profile_sha256=expected_profile_sha256,
        runtime_source_profile_sha256=current["profile_sha256"],
        policy="SOURCE_F16_EXACT_EXCEPT_EXPANDED_GRID_MEASUREMENTS_V1",
        teacher_admission=False,training_admission=False)
