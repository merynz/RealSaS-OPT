"""Controlled FP32 replay perturbations, not a mixed-precision training policy."""
from hashlib import sha256
import math
import torch
from .material_record_codec_v1 import MaterialRecordCodeV1
from .material_record_exchange_v1 import CoupledMaterialRecordLatentsV1
from .mira_native_dual_snapshot_v1 import decode_native_dual_snapshot_tensors_v1
from .native_dual_coupled_stationary_v1 import decode_free_native_dual_core_v1

MODES=("FP16_ROUNDTRIP","BF16_ROUNDTRIP","REL_RMS_1E4","REL_RMS_1E3")
FIT_FIELDS=("context","joint_hidden","vertex_latent","joint_latent")
FREE_FIELDS=("surface_codes","articulation")


def validate_sensitivity_arms_v1(arms):
    if (type(arms) not in (list,tuple) or len(arms)>24
            or any(type(a) not in (list,tuple) or len(a)!=2
                   or a[0] not in FIT_FIELDS+FREE_FIELDS or a[1] not in MODES for a in arms)
            or len({tuple(a) for a in arms})!=len(arms)):
        raise ValueError("NATIVE_DUAL_SENSITIVITY_ARMS")
    return tuple(tuple(a) for a in arms)


def perturb_native_latent_v1(x,*,field,mode,seed):
    if (x.dtype!=torch.float32 or x.device.type!="cpu" or not x.numel()
            or not bool(torch.isfinite(x).all()) or field not in FIT_FIELDS+FREE_FIELDS
            or mode not in MODES or type(seed) is not int or seed<0):
        raise ValueError("NATIVE_DUAL_SENSITIVITY_DOMAIN")
    rms=float(x.double().square().mean().sqrt())
    if mode in MODES[:2]:
        y=x.to(torch.float16 if mode==MODES[0] else torch.bfloat16).float()
    else:
        s=int.from_bytes(sha256(f"{seed}:{field}:{mode}".encode()).digest()[:8],"little")
        noise=torch.randn(x.shape,generator=torch.Generator().manual_seed(s),dtype=torch.float32)
        noise=noise/noise.double().square().mean().sqrt().float()
        y=x+noise*(rms*(1e-4 if mode==MODES[2] else 1e-3))
    if not bool(torch.isfinite(y).all()):
        raise ValueError("NATIVE_DUAL_SENSITIVITY_NONFINITE_HOLD")
    diff=(y-x).double()
    return y,dict(signal_rms=rms,relative_rms=float(diff.square().mean().sqrt())/rms if rms else 0.,
        max_abs_delta=float(diff.abs().max()),zero_signal=rms==0)


def skin_comparison_v1(pred,target):
    """Indexed rowwise comparison. Never align columns by nearest geometry."""
    if (pred.ndim!=2 or pred.shape!=target.shape or not pred.numel()
            or any(not bool(torch.isfinite(x).all()) or bool((x<0).any())
                or not bool(torch.allclose(x.sum(-1),torch.ones_like(x[:,0]),atol=1e-5,rtol=0))
                for x in (pred,target))):
        raise ValueError("NATIVE_DUAL_REVIEW_SKIN_DOMAIN")
    p,q=pred>0,target>0
    tp=int((p&q).sum())
    tv=(pred-target).abs().sum(-1)*.5
    return dict(vertices=len(pred),joints=pred.shape[1],support_exact_rows=int((p==q).all(-1).sum()),
        support_precision=tp/int(p.sum()),support_recall=tp/int(q.sum()),
        top1_equal_rows=int((pred.argmax(-1)==target.argmax(-1)).sum()),
        mean_tv=float(tv.mean()),p95_tv=float(torch.quantile(tv.float(),.95)),
        max_tv=float(tv.max()),max_abs_weight=float((pred-target).abs().max()))


@torch.no_grad()
def review_native_dual_sensitivity_v1(model,*,fit_tensors,free_baseline,arms,seed,budgets):
    """Fit chart and free D/Z probes; structure drift stops indexed comparison.

    MIRA codes stay fixed when D/Z is perturbed. No source W is consumed.
    Free D/Z probes are skipped if clean stationary baseline did not pass.
    """
    arms=validate_sensitivity_arms_v1(arms)
    base=decode_native_dual_snapshot_tensors_v1(model.mira,fit_tensors,max_weights=budgets["max_weights"])
    rows=[]
    for field,mode in arms:
        row=dict(field=field,mode=mode,reference="FIT_REPLAY" if field in FIT_FIELDS else "FREE_STATIONARY_REPLAY")
        if field in FREE_FIELDS and free_baseline is None:
            rows.append({**row,"status":"SKIP_CLEAN_FREE_HOLD"});continue
        try:
            if field in FIT_FIELDS:
                y,meta=perturb_native_latent_v1(fit_tensors[field],field=field,mode=mode,seed=seed)
                out=decode_native_dual_snapshot_tensors_v1(model.mira,{**fit_tensors,field:y},
                    max_weights=budgets["max_weights"])
                row.update(input=meta,skin=skin_comparison_v1(out,base))
            else:
                clean=free_baseline["clean_latent"]
                x=clean.surface.codes if field=="surface_codes" else clean.articulation
                y,meta=perturb_native_latent_v1(x,field=field,mode=mode,seed=seed)
                row["input"]=meta
                z=(CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(clean.surface.cells,y),clean.articulation)
                    if field=="surface_codes" else CoupledMaterialRecordLatentsV1(clean.surface,y))
                f=decode_free_native_dual_core_v1(model,z,**budgets)
                core,b=replay_core_pair(f,free_baseline)
                # Same raw joint and flat slot identity must survive. No fallback.
                out=model.mira.decode_native_dual_skin_v1(f["context"][0],f["out"].xyz[0],
                    core["joint_hidden"],core["joint_xyz"],core["parents"],**free_baseline["oracle_codes"])
                row.update(skin=skin_comparison_v1(out,free_baseline["oracle_skin"]),
                    vertex_max_displacement=float((f["out"].xyz-b["ordered"].xyz).norm(dim=-1).max()),
                    pivot_max_displacement=float((core["joint_xyz"]-b["joint_xyz"]).norm(dim=-1).max()),
                    coordinate_changed_rows=int((core["graph_identity"]["native_coords"]!=
                        b["graph_identity"]["native_coords"]).any(-1).sum()))
            row["status"]="MEASURED_NOT_QUALIFIED"
        except ValueError as e:
            row.update(status="PERTURBATION_HOLD",reason=str(e))
        rows.append(row)
    return rows


def replay_core_pair(f,base):
    if not torch.equal(f["offsets"],base["free_offsets"]):
        raise ValueError("NATIVE_DUAL_SENSITIVITY_FREE_COUNT_HOLD")
    if not torch.equal(f["faces"],base["free_faces"]):
        raise ValueError("NATIVE_DUAL_SENSITIVITY_FREE_FACE_HOLD")
    c,b=f["core"],base["free_core"]
    if (c["graph_identity"]["native_parents"]!=b["graph_identity"]["native_parents"]
            or c["material_order"]!=b["material_order"] or c["parents"]!=b["parents"]):
        raise ValueError("NATIVE_DUAL_SENSITIVITY_FREE_GRAPH_HOLD")
    return c,b
