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

def _review_rigid_palette_v8(a, review):
    """Explicit candidate domain; retain full source forest and zero-weight controls.

    Exclusion is not inferred from weight support. The review remains external;
    positive influence or retained-palette ancestry can never be excluded.
    """
    _need(type(review) is dict and set(review)=={"excluded_palette_node_ids","evidence_sha256"}
        and type(review["evidence_sha256"]) is str and len(review["evidence_sha256"])==64
        and all(c in "0123456789abcdef" for c in review["evidence_sha256"]),"PALETTE_REVIEW_DOMAIN")
    p=a["parent_ids"]; pal=a["palette_node_ids"]; cols=a["columns"]; weights=a["weights"]
    excluded=review["excluded_palette_node_ids"]
    _need(type(excluded) is list and bool(excluded) and all(type(n) is int for n in excluded)
        and len(set(excluded))==len(excluded) and set(excluded)<set(pal.tolist()),"PALETTE_REVIEW_ADDRESS")
    _need(p.ndim==pal.ndim==cols.ndim==1 and p.dtype.kind=="i" and pal.dtype.kind in "iu"
        and cols.dtype.kind in "iu" and len(p)==len(a["default_world_raw"])
        and len(set(pal.tolist()))==len(pal) and np.all((pal>=0)&(pal<len(p)))
        and np.all((p>=-1)&(p<len(p))) and np.all((cols>=0)&(cols<len(pal)))
        and weights.shape==cols.shape and np.isfinite(weights).all() and np.all(weights>0),"PALETTE_REVIEW_SOURCE_DOMAIN")
    keep=~np.isin(pal,excluded); rows=np.flatnonzero(keep)
    _need(np.all(keep[cols]),"PALETTE_REVIEW_POSITIVE_SUPPORT_HOLD")
    closure=set()
    for n in pal[keep]:
        path=set(); k=int(n)
        while k!=-1 and k not in closure:
            _need(k not in path,"PALETTE_REVIEW_CYCLE")
            path.add(k); k=int(p[k])
        closure.update(path)
    _need(not closure.intersection(excluded),"PALETTE_REVIEW_ANCESTOR_HOLD")
    remap=np.full(len(pal),-1,dtype=np.int64);remap[rows]=np.arange(len(rows))
    domain=np.asarray(sorted(closure),dtype=np.int64)
    projected=dict(a,palette_node_ids=pal[keep].copy(),inverse_bind=a["inverse_bind"][keep].copy(),
        columns=remap[cols])
    record=dict(policy="REVIEWED_RIGID_PALETTE_SUBDOMAIN_V8",excluded_palette_node_ids=sorted(excluded),
        retained_palette_node_ids=pal[keep].tolist(),retained_palette_source_rows=rows.tolist(),
        similarity_ancestor_nodes=domain.tolist(),evidence_sha256=review["evidence_sha256"],
        full_source_forest_retained=True,external_review_required=True)
    return projected,domain,record


def normalize_native_reference_gauge_v8(raw_candidate, *, rigid_palette_review=None):
    """One immutable derived candidate; HOLD if a common rigid gauge cannot exist."""
    a,i=_valid(raw_candidate)
    _need("reference_coordinate_gauge" not in i,"ALREADY_NORMALIZED")
    _need("dynamic_rigid_node_chart_candidate" not in i,"DYNAMIC_RIGID_NODE_CANDIDATE_HOLD")
    _need("material_workflow_candidate" not in i,"MATERIAL_WORKFLOW_CANDIDATE_HOLD")
    original=a; domain=None; scope=None
    if rigid_palette_review is not None:
        a,domain,scope=_review_rigid_palette_v8(a,rigid_palette_review)
    x=a["bind_vertices"];w=a["default_world_raw"];l=a["source_local"]
    ib=a["inverse_bind"];pal=a["palette_node_ids"];par=a["parent_ids"]
    if domain is None:
        s=_scale(w);_scale(l)
    else:
        # All source rows are still present. Outside the retained causal domain,
        # leave the node-local unit basis unchanged; no rigid claim is made.
        for m in (w,l):
            _need(m.shape==(len(par),4,4) and np.isfinite(m).all()
                and np.allclose(m[:,3],[0,0,0,1],atol=1e-10,rtol=0)
                and np.all(np.linalg.det(m[:,:3,:3])!=0),"SCOPED_FOREST_AFFINE_HOLD")
        s=np.ones(len(w),dtype=np.float64);s[domain]=_scale(w[domain]);_scale(l[domain])
    b=np.linalg.inv(ib);bs=_scale(b)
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
        out["original_"+k]=original[k].copy()
    if scope is not None:
        for k in ("palette_node_ids","columns"):
            out["original_"+k]=original[k].copy()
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
    if scope is not None:
        identity["reference_coordinate_gauge"]["rigid_palette_review"]=scope
    identity["arrays"]={k:array_digest_v1(v) for k,v in out.items()}
    return dict(raw_candidate,identity=identity,arrays=out,candidate_sha256=digest_json(identity),
        default_pose_independently_replayed=False,teacher_admission=False)


def audit_native_bind_frame_gauge_v8(raw_candidate, *, state_worlds, state_ids, basis_policy="BIND_POLAR"):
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
    if basis_policy=="BIND_POLAR":
        measured=measure_constant_bind_frame_transport_v8(a["inverse_bind"],w[:,pal])
    elif basis_policy=="SAMPLED_BALANCED":
        from .native_balanced_frame_basis_v1 import measure_balanced_frame_basis_v1
        measured=measure_balanced_frame_basis_v1(a["inverse_bind"],w[:,pal])
    else:
        raise ValueError("FACTORY_BIND_FRAME_BASIS_POLICY_HOLD")
    ident=dict(schema="BUSTED.NativeBindFrameTransportDiagnostic.v8",
        source_candidate_sha256=raw_candidate["candidate_sha256"],
        source_asset_sha256=i["source_asset_sha256"],state_ids=list(state_ids),
        source_worlds_sha256=array_digest_v1(w),palette_sha256=array_digest_v1(pal),
        gauge_sha256=array_digest_v1(measured["gauge"]),report=measured["report"])
    return dict(identity=ident,diagnostic_sha256=digest_json(ident),
        measured=measured,teacher_admission=False)


def prepare_native_trs_palette_projection_v1(raw_candidate, *, review, expected_review_sha256):
    """Pre-TRS positive-domain projection using the existing reviewed palette owner.

    Some source terminal reference nodes contain reflected bases, which the
    proper-rotation TRS ABI cannot represent. A reviewed unsupported terminal
    may live in a nondeform sidecar instead. Never project a supported node,
    an ancestor, or an unreviewed reference. Original F00 remains immutable.
    This is an address projection, not a similarity normalization or new
    source import; the full forest and every original skin coefficient survive.
    """
    a,i=_valid(raw_candidate)
    _need("reference_coordinate_gauge" not in i and
          "native_trs_palette_projection" not in i,"TRS_PALETTE_RAW_REQUIRED")
    _need(type(review) is dict and digest_json(review)==expected_review_sha256,
          "TRS_PALETTE_REVIEW_PIN")
    out,domain,scope=_review_rigid_palette_v8(a,review)
    removed=np.asarray(scope["excluded_palette_node_ids"],dtype=np.int64)
    _need(not np.isin(a["parent_ids"],removed).any(),"TRS_PALETTE_TERMINAL_REQUIRED")
    oldpal=a["palette_node_ids"];newpal=out["palette_node_ids"]
    _need(np.array_equal(oldpal[a["columns"]],newpal[out["columns"]]),
          "TRS_PALETTE_SKIN_ADDRESS_DRIFT")
    for k in a:
        if k not in ("palette_node_ids","inverse_bind","columns"):
            _need(np.array_equal(a[k],out[k]),"TRS_PALETTE_SOURCE_DRIFT")
    # Keep immutable source evidence; sidecar pins the actual original
    # reference transforms and inverse binds, including reflected bases.
    oldrows=np.flatnonzero(np.isin(oldpal,removed))
    sidecar=dict(source_palette_rows=oldrows,source_node_ids=oldpal[oldrows].copy(),
        source_parent_nodes=a["parent_ids"][oldpal[oldrows]].copy(),
        source_local=a["source_local"][oldpal[oldrows]].copy(),
        default_world_raw=a["default_world_raw"][oldpal[oldrows]].copy(),
        inverse_bind=a["inverse_bind"][oldrows].copy())
    receipt=dict(schema="BUSTED.NativeTRSPaletteProjectionCandidate.v1",
        original_source_candidate_sha256=raw_candidate["candidate_sha256"],
        review_sha256=expected_review_sha256,scope=scope,
        sidecar_array_sha256={k:array_digest_v1(v) for k,v in sidecar.items()},
        source_mutated=False,source_control_absence_qualified=False,
        teacher_admission=False,training_admission=False)
    identity=dict(i,native_trs_palette_projection=receipt,
                  arrays={k:array_digest_v1(v) for k,v in out.items()})
    candidate=dict(raw_candidate,identity=identity,arrays=out,
                   candidate_sha256=digest_json(identity),teacher_admission=False)
    _valid(candidate)
    return dict(candidate=candidate,receipt=receipt,receipt_sha256=digest_json(receipt),
                sidecar=sidecar,teacher_admission=False,training_admission=False)
