"""A constant source-coordinate gauge, not a shape or rig repair.

Source W_j, I_j, X are preserved.  A positive common bind-input
scale C and constant per-node local-unit scales D_i define
 W'_i=W_i D_i^-1, L'_i=D_parent L_i D_i^-1,
 X'=C X, I'_j=D_j I_j C^-1.
For every pose W(q), W'(q) I' X'=W(q) I X (before FP32 cast).
No projection of arbitrary affine frames onto SO(3).
"""
from __future__ import annotations
from copy import deepcopy
import numpy as np
from .native_reference_render_plan_v1 import array_digest_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json

POLICY="CONSTANT_PROPER_SIMILARITY_SOURCE_GAUGE_V8"

def _need(ok,why):
    if not ok:raise ValueError("FACTORY_SOURCE_GAUGE_"+why)

def _scale(a):
    a=np.asarray(a,dtype=np.float64)
    _need(a.ndim==3 and a.shape[1:]==(4,4) and np.isfinite(a).all()
        and np.allclose(a[:,3],[0,0,0,1],atol=1e-10,rtol=0),"AFFINE")
    linear=a[:,:3,:3];det=np.linalg.det(linear)
    _need(np.all(det>0),"REFLECTION_OR_SINGULAR_HOLD")
    s=np.cbrt(det);r=linear/s[:,None,None]
    _need(np.all(s>1e-12) and np.max(abs(r.transpose(0,2,1)@r-np.eye(3)))<=3e-6,
          "NON_SIMILARITY_HOLD")
    return s

def _diag(s):
    s=np.asarray(s,dtype=np.float64)
    a=np.broadcast_to(np.eye(4),s.shape+(4,4)).copy()
    a[...,:3,:3]*=s[...,None,None]
    return a

def _valid(c):
    a=c["arrays"];i=c["identity"]
    _need(i.get("schema")=="BUSTED.NativeSourceSceneCandidate.v8" and
        c["candidate_sha256"]==digest_json(i) and i["arrays"]=={k:array_digest_v1(v) for k,v in a.items()}
        and c.get("teacher_admission") is False,"RAW_PARENT_DRIFT")
    return a,i

def transport_original_world_v8(candidate,world):
    """Convert externally evaluated ORIGINAL world arrays, not new evidence."""
    a,i=_valid(candidate)
    _need(i.get("reference_coordinate_gauge",{}).get("policy")==POLICY,"PROFILE_REQUIRED")
    world=np.asarray(world,dtype=np.float64);d=a["gauge_node_unit_scales"]
    _need(world.ndim>=3 and world.shape[-3:]==(len(d),4,4)
        and np.isfinite(world).all() and np.allclose(world[...,3,:],[0,0,0,1],atol=1e-10,rtol=0),"WORLD_DOMAIN")
    return world@_diag(1/d)

def normalize_native_reference_gauge_v8(raw_candidate):
    """One immutable derived candidate; HOLD if a common rigid gauge cannot exist."""
    a,i=_valid(raw_candidate)
    _need("reference_coordinate_gauge" not in i,"ALREADY_NORMALIZED")
    x=a["bind_vertices"];w=a["default_world_raw"];l=a["source_local"]
    ib=a["inverse_bind"];pal=a["palette_node_ids"];par=a["parent_ids"]
    s=_scale(w);_scale(l);b=np.linalg.inv(ib);bs=_scale(b)
    ratios=s[pal]/bs;c=float(np.median(ratios))
    _need(np.isfinite(c) and c>1e-12 and np.max(abs(ratios/c-1))<=3e-6,
          "INCOMPATIBLE_BIND_POSE_SCALE_HOLD")
    d=_diag(s);di=_diag(1/s);C=_diag(c);Ci=_diag(1/c)
    wn=w@di;ln=l@di;child=par!=-1
    ln[child]=d[par[child]]@ln[child]
    inn=d[pal]@ib@Ci
    xn64=x.astype(np.float64)*c;xn=xn64.astype(np.float32)
    cast=float(np.max(abs(xn.astype(np.float64)-xn64),initial=0))
    _need(np.isfinite(xn).all() and cast<=1e-6,"BIND_CAST_HOLD")
    def rigid(m):
        q=m[:,:3,:3]
        return float(np.max(abs(q.transpose(0,2,1)@q-np.eye(3))))
    posed_error=rigid(wn[pal]);bind_error=rigid(np.linalg.inv(inn))
    _need(max(posed_error,bind_error)<=1e-5,"RIGID_FRAME_HOLD")
    # Relative comparison avoids unit-dependent rejection of large original
    # offsets. Compare actual indexed LBS after FP32 cast as well.
    m=w[pal]@ib;mn=wn[pal]@inn
    action_error=float(np.max(abs(mn@C-m)))
    _need(np.allclose(mn@C,m,atol=1e-9,rtol=1e-10),"ACTION_DRIFT")
    _need(np.allclose(wn[par[child]]@ln[child],wn[child],atol=1e-8,rtol=0)
        and np.allclose(ln[~child],wn[~child],atol=1e-8,rtol=0),"FK_DRIFT")
    rows=np.repeat(np.arange(len(x)),np.diff(a["indptr"]));cols=a["columns"];weights=a["weights"]
    y=np.zeros_like(xn64);yn=np.zeros_like(xn64)
    for lo in range(0,len(rows),16384):
        r=rows[lo:lo+16384];j=cols[lo:lo+16384];ww=weights[lo:lo+16384,None]
        np.add.at(y,r,(np.einsum("nij,nj->ni",m[j,:3,:3],x[r])+m[j,:3,3])*ww)
        np.add.at(yn,r,(np.einsum("nij,nj->ni",mn[j,:3,:3],xn[r])+mn[j,:3,3])*ww)
    err=float(np.max(np.linalg.norm(yn-y,axis=1)))
    _need(err<=2e-6,"INDEXED_LBS_CAST_HOLD")
    out={k:v.copy() for k,v in a.items()}
    for k in ("bind_vertices","source_local","default_world_raw","inverse_bind"):
        out["original_"+k]=a[k].copy()
    out.update(bind_vertices=xn,source_local=ln,default_world_raw=wn,inverse_bind=inn,
        gauge_node_unit_scales=s,gauge_bind_input_scale=np.asarray([c],np.float64))
    # Earlier primitive/common mappings remain explicitly in ORIGINAL input
    # gauge. The final C applies once after their common input conversion.
    identity=deepcopy(i)
    identity["reference_coordinate_gauge"]=dict(policy=POLICY,
        original_source_candidate_sha256=raw_candidate["candidate_sha256"],bind_input_scale=c,
        node_unit_scales_sha256=array_digest_v1(s),
        primitive_mapping_domain="ORIGINAL_COMMON_INPUT_THEN_C",
        posed_frame_max_orthogonality_error=posed_error,bind_frame_max_orthogonality_error=bind_error,
        max_action_abs_error=action_error,max_bind_fp32_cast_abs_error=cast,max_default_lbs_l2=err,
        constant_over_all_source_states=True,independent_reference_review_required=True)
    identity["arrays"]={k:array_digest_v1(v) for k,v in out.items()}
    return dict(raw_candidate,identity=identity,arrays=out,candidate_sha256=digest_json(identity),
        default_pose_independently_replayed=False,teacher_admission=False)


def audit_native_bind_frame_gauge_v8(raw_candidate, *, state_worlds, state_ids):
    """Source-addressed diagnostic only; never extends the accepted gauge ABI.

    States are full node worlds in the current candidate input gauge, ordered
    by its native node rows. First state is the candidate default. Any later
    states must be independently supplied before a real review, not inferred
    from this measurement. Existing F07/F08/F11 and F10 owners remain normative.
    """
    from .native_bind_frame_transport_v8 import measure_constant_bind_frame_transport_v8
    a,i=_valid(raw_candidate)
    w=np.asarray(state_worlds)
    _need(w.ndim==4 and w.shape[1:]==a["default_world_raw"].shape
          and 1<=len(w)<=4096 and w.dtype.kind=="f" and np.isfinite(w).all()
          and type(state_ids) is tuple and len(state_ids)==len(w)
          and all(type(k) is str and k.strip() for k in state_ids)
          and len(set(state_ids))==len(state_ids),"BIND_FRAME_STATE_DOMAIN")
    _need(np.array_equal(w[0],a["default_world_raw"]),"BIND_FRAME_DEFAULT_STATE_DRIFT")
    pal=a["palette_node_ids"]
    _need(pal.ndim==1 and pal.dtype.kind in "iu" and len(pal)>0
          and np.all(pal>=0) and np.all(pal<w.shape[1])
          and len(np.unique(pal))==len(pal),"BIND_FRAME_PALETTE_DOMAIN")
    measured=measure_constant_bind_frame_transport_v8(a["inverse_bind"],w[:,pal])
    ident=dict(schema="BUSTED.NativeBindFrameTransportDiagnostic.v8",
        source_candidate_sha256=raw_candidate["candidate_sha256"],
        source_asset_sha256=i["source_asset_sha256"],state_ids=list(state_ids),
        source_worlds_sha256=array_digest_v1(w),palette_sha256=array_digest_v1(pal),
        gauge_sha256=array_digest_v1(measured["gauge"]),report=measured["report"])
    return dict(identity=ident,diagnostic_sha256=digest_json(ident),
        measured=measured,teacher_admission=False)
