"""Same-index reference deformation diagnostics, not source pose authority.

Intrinsic P1 triangle derivatives. No signed normal reversal test, no
retopology, no area weighting by the deformed mesh, no invented source DOF.
Thresholds are diagnostic only; the independent reviewer decides admissibility.
"""
from __future__ import annotations
import numpy as np
import torch
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json

SCHEMA="BUSTED.ReferenceSurfaceDistortion.v1"
CONDITION_EPS=1e-8

@torch.no_grad()
def measure_reference_surface_distortion_v1(witness,reference_xyz,*,reference_program_sha256):
    x=witness.vertices;f=witness.faces;components=witness.face_component_ids
    if (not isinstance(reference_xyz,torch.Tensor) or reference_xyz.shape!=x.shape
            or not reference_xyz.is_floating_point() or not bool(torch.isfinite(reference_xyz).all())
            or not bool(torch.isfinite(x).all()) or f.ndim!=2 or f.shape[-1]!=3
            or len(f)==0 or components.shape!=(len(f),)
            or f.dtype!=torch.long or bool(((f<0)|(f>=len(x))).any())
            or type(reference_program_sha256) is not str or len(reference_program_sha256)!=64
            or any(c not in "0123456789abcdef" for c in reference_program_sha256)):
        raise ValueError("FACTORY_REFERENCE_DISTORTION_DOMAIN")
    x=x.detach().double().cpu().numpy();y=reference_xyz.detach().double().cpu().numpy()
    ff=f.detach().cpu().numpy();cc=components.detach().cpu().numpy()
    area=np.empty(len(ff),dtype=np.float64);keep=np.empty(len(ff),dtype=bool)
    stretches=np.zeros((len(ff),2),dtype=np.float64)
    # Bounded triangle workspace; report retains all source addresses.
    for lo in range(0,len(ff),8192):
        sl=slice(lo,min(lo+8192,len(ff)));t=x[ff[sl]];q=y[ff[sl]]
        e=t[:,1]-t[:,0];g=t[:,2]-t[:,0]
        l=np.linalg.norm(e,axis=1);cross=np.linalg.norm(np.cross(e,g),axis=1)
        maxsq=np.maximum.reduce([(e*e).sum(1),(g*g).sum(1),((g-e)**2).sum(1)])
        ok=(maxsq>0)&(cross>CONDITION_EPS*maxsq)&(l>0)
        area[sl]=cross*.5;keep[sl]=ok
        if not bool(ok.any()):continue
        l=l[ok];proj=(e[ok]*g[ok]).sum(1)/l;h=cross[ok]/l
        a=(q[ok,1]-q[ok,0])/l[:,None]
        b=(q[ok,2]-q[ok,0]-a*proj[:,None])/h[:,None]
        stretches[sl][ok]=np.linalg.svd(np.stack([a,b],axis=2),compute_uv=False)
    if not np.isfinite(area).all() or not np.isfinite(stretches).all():
        raise ValueError("FACTORY_REFERENCE_DISTORTION_NONFINITE")
    # Sort/group once, not O(component_count * face_count).
    order=np.argsort(cc,kind="stable");keys,starts=np.unique(cc[order],return_index=True)
    rows={}
    def indexed_summary(idx):
        a=area[idx];k=keep[idx];weights=a[k];v=stretches[idx][k]
        total=float(a.sum());den=float(weights.sum())
        def fraction(b):return float(weights[b].sum()/den) if den else None
        def quantile(z,p):
            if not den:return None
            o=np.argsort(z,kind="stable")
            i=min(int(np.searchsorted(np.cumsum(weights[o]),p*den)),len(o)-1)
            return float(z[o[i]])
        return dict(face_count=len(idx),zero_area_faces=int((a==0).sum()),
            low_condition_faces=int((~k&(a>0)).sum()),measured_faces=int(k.sum()),
            source_area_coverage=den/total if total else None,
            min_stretch_q01=quantile(v[:,1],.01),max_stretch_q99=quantile(v[:,0],.99),
            area_ratio_q01=quantile(v.prod(1),.01),area_ratio_q99=quantile(v.prod(1),.99),
            area_below_half_stretch=fraction(v[:,1]<.5),
            area_above_double_stretch=fraction(v[:,0]>2.),
            area_near_rank_loss=fraction(v[:,1]<1e-4))
    for i,k in enumerate(keys):
        idx=order[starts[i]:starts[i+1] if i+1<len(starts) else len(order)]
        rows[str(int(k))]=indexed_summary(idx)
    ident=dict(schema=SCHEMA,source_witness_sha256=witness.receipt_sha256(),
        reference_xyz_sha256=tensor_sha256_v1(reference_xyz),
        reference_program_sha256=reference_program_sha256,
        condition_eps=CONDITION_EPS,measure="SOURCE_AREA_INTRINSIC_P1_SINGULAR_VALUES")
    return dict(identity=ident,identity_sha256=digest_json(ident),
        actor=indexed_summary(np.arange(len(ff))),components=rows,
        collision_checked=False,authored_dof_qualified=False,teacher_admission=False)

def verify_reference_surface_review_v1(report,review):
    """Review pins exact source/pose metric input and a separately chosen
    policy. No globally assumed 'good' deformation threshold.
    All supplied native component groups must be explicitly reviewed.
    """
    if (not isinstance(review,dict) or review.get("schema")!="BUSTED.ReferenceSurfaceQualityReview.v1"
        or review.get("metric_identity_sha256")!=report["identity_sha256"]
        or review.get("independently_reviewed") is not True
        or not isinstance(review.get("policy_sha256"),str) or len(review["policy_sha256"])!=64
        or any(c not in "0123456789abcdef" for c in review["policy_sha256"])
        or not isinstance(review.get("evidence_sha256"),str) or len(review["evidence_sha256"])!=64
        or any(c not in "0123456789abcdef" for c in review["evidence_sha256"])
        or not isinstance(review.get("component_limits"),dict)
        or set(review["component_limits"])!=set(report["components"])):
        raise ValueError("FACTORY_REFERENCE_DISTORTION_REVIEW_HOLD")
    # These limits are explicit review inputs; no default pass thresholds.
    # An entirely unmeasurable component is not a measured quality PASS.
    fields={"min_source_area_coverage","max_area_below_half_stretch",
        "max_area_above_double_stretch","max_area_near_rank_loss"}
    pairs=[(report["actor"],review.get("actor_limits"))]+[
        (v,review["component_limits"][k]) for k,v in report["components"].items()]
    for row,limits in pairs:
        if (not isinstance(limits,dict) or set(limits)!=fields
            or any(type(v) not in (int,float) or not np.isfinite(v) or not 0<=v<=1 for v in limits.values())
            or row["source_area_coverage"] is None or row["measured_faces"]==0
            or row["source_area_coverage"]<limits["min_source_area_coverage"]
            or any(row[k]>limits["max_"+k] for k in ("area_below_half_stretch",
                "area_above_double_stretch","area_near_rank_loss"))):
            raise ValueError("FACTORY_REFERENCE_DISTORTION_LIMIT_HOLD")
    return True
