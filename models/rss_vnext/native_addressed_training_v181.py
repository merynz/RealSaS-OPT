"""Explicit post-V134 diagnostic fit recipe, using the actual native owners.

No production admission, actor-specific parameters, held-command updates,
implicit V134 optimizer migration, or image-conditioned FLOW. A fresh
candidate fit is not a replay of the historical fitted checkpoints.
"""
from dataclasses import dataclass
import math
import numpy as np
import torch
import torch.nn.functional as F
from .material_bind_relation_v1 import NativeMaterialBindRelationV1, basis6d_v1
from .material_record_pose_v1 import native_reference_trs_terms_v1
from .native_local_trs_pose_v1 import native_local_trs_skin_matrices_v1
from .native_indexed_authored_pose_v1 import native_reference_relative_trs_v1
from .animation_ready_mesh import posed_lbs_from_joint_matrices
from .native_addressed_residual_v181 import (
    NativeResidualCodecV181, axis_chart178, axis_target_v181, base_context179,
    support_target_v181, raw_weight_context181, mask179, weight_encode179,
    chart_action177, chart_encode177, require180)
from .factory_reference_layer_bank_v1 import digest_json

TRS=("translation","rotation6d","logscale")

from .experts.axis.native_latent_readout_v181 import apply_native_mechanics_residual_v181

def _finite(x):return bool(torch.isfinite(x).all())

def _robust(x):return F.smooth_l1_loss(x,torch.zeros_like(x),reduction="none",beta=1.)

def _trs(p):return {k:p[k] for k in TRS}

def _mats(parents,bind,p):
    return native_local_trs_skin_matrices_v1(parents,**_trs(p),inverse_bind=bind.inverse_bind())

def _lbs(x,w,m,origin):
    if m.ndim==3:m=m[None]
    return posed_lbs_from_joint_matrices(x[None],w[None],m[None])[0]+origin

def relative_log_spectrum_v181(pred,target):
    a=pred.reshape(-1,4,4)[:,:3,:3].double()
    b=target.detach().reshape(-1,4,4)[:,:3,:3].double()
    s=torch.linalg.svdvals(a@torch.linalg.inv(b))
    logs=((s+.03)/1.03).log();center=logs.mean(-1,keepdim=True)
    return (.5*_robust(center).mean()+_robust(logs-center).mean()).float()

@dataclass(frozen=True)
class FitAnchorV181:
    reference_rmse:float
    motion_rmse:float
    worst_motion_rmse:float
    def __post_init__(self):
        require180(all(math.isfinite(x) and x>=0 for x in
            (self.reference_rmse,self.motion_rmse,self.worst_motion_rmse)),"FIT_ANCHOR")

def update_fit_duals_v181(anchor,current,previous=(0.,0.)):
    """V163 bounded dual-like retention, FIT metrics only."""
    rg=max(0.,current.reference_rmse/max(1.10*anchor.reference_rmse+.002,1e-5)-1.)
    mg=max(0.,current.motion_rmse/max(1.05*anchor.motion_rmse+.002,1e-5)-1.,
           current.worst_motion_rmse/max(1.10*anchor.worst_motion_rmse+.002,1e-5)-1.)
    return min(5.,.9*previous[0]+8.*rg),min(3.,.9*previous[1]+5.*mg)

def fit_command_rows_v181(fit_ids,held_ids,*,seed,steps,poses_per_step=2):
    """Cycle a single deterministic permutation, with complete FIT coverage."""
    fit=tuple(fit_ids);held=tuple(held_ids)
    require180(bool(fit) and len(set(fit))==len(fit) and len(set(held))==len(held)
        and not set(fit)&set(held) and type(steps) is int and steps>0
        and type(poses_per_step) is int and 1<=poses_per_step<=8,"FIT_COMMAND_SPLIT")
    take=min(len(fit),poses_per_step)
    require180(steps*take>=len(fit),"FIT_COMMAND_COVERAGE")
    order=torch.randperm(len(fit),generator=torch.Generator().manual_seed(seed)).tolist()
    return tuple(tuple(order[(s*take+k)%len(fit)] for k in range(take)) for s in range(steps))

def _require_fit_rows(bank,rows):
    ids=bank["fit_ids"]
    require180(bool(ids) and len(set(ids))==len(ids) and not set(ids)&set(bank["held_ids"])
        and 1<=len(rows)<=8 and len(set(rows))==len(rows)
        and all(type(i) is int and 0<=i<len(ids) for i in rows),"FIT_COMMAND_ADDRESS")
    require180(len(bank["fit_xyz"])==len(ids) and all(len(bank["fit_motion"][k])==len(ids) for k in TRS),
        "FIT_COMMAND_PAYLOAD")

def mechanics_objective_v181(bind,pose,bank,idx,rows,*,stage,anchor,dual=(0.,0.)):
    """V159 selected material-action objective and V163 constrained closure.

    Predictions are live owner outputs; source skin/matrices are target-side
    measurement or auxiliary replay only. Commands contain only FIT states.
    Coordinates are raw verified vertex/joint addresses, never matched by NN.
    """
    require180(stage in ("V159_ACTION","V161_SURFACE","V162_CHART","V163_CONSTRAINED"),"MECHANICS_STAGE")
    _require_fit_rows(bank,rows)
    t=bank["target_pose"];q=bank["target_bind"];x=bank["target_bind_xyz"]
    txyz=t["reference_xyz"];parents=bank["parents"]
    area=bank["area"][idx];area=area/area.sum().clamp_min(1e-12)
    w=bank["skin"][idx];sw=bank["target_skin"][idx]
    scale=(x.amax(0)-x.amin(0)).norm().clamp_min(.05)
    source=NativeMaterialBindRelationV1(x[idx],q)
    source_mats=_mats(parents,source,t)
    ref=native_reference_trs_terms_v1(bind,pose,parents=parents,skin=w,
        reference_xyz=bank["decoded_xyz"][idx],reference_joints=bank["z"][:,:3],
        target={**t,"reference_xyz":txyz[idx]},area=bank["area"][idx])
    raw=F.mse_loss(bind.parameters,q)+sum(F.mse_loss(pose[k],t[k]) for k in pose)
    surface=(area*(bind.xyz-x[idx]).square().sum(-1)).sum()
    dw=ref["matrices"][:,:3]-source_mats[:,:3]
    disp=torch.einsum("jkl,nl->njk",dw[:,:,:3],x[idx])+dw[None,:,:,3]
    action=(_robust(disp/scale).sum(-1)*sw*area[:,None]).sum()
    base=.15*raw+surface+2.*action+.5*ref["terms"]["reference_joint_cycle"]+ref["terms"]["reference_source_replay"]
    j=torch.as_tensor(rows,device=idx.device,dtype=torch.long)
    cmd={k:bank["fit_motion"][k][j] for k in TRS}
    p=native_reference_relative_trs_v1(_trs(pose),_trs(t),cmd)
    mats=native_local_trs_skin_matrices_v1(parents,**p,inverse_bind=bind.inverse_bind())
    target=bank["fit_xyz"][j][:,idx]
    d=_lbs(bind.xyz,w,mats,pose["output_origin_offset"])-target
    extent2=(txyz.amax(0)-txyz.amin(0)).square().sum().clamp_min(1e-5)
    mn=torch.maximum(extent2*.0004,extent2.new_tensor(anchor.motion_rmse**2)).clamp_min(1e-5)
    tail=lambda a:.6*a.mean()+.4*a.max()
    if stage=="V159_ACTION":
        # V159 normalization uses the frozen FIT replay anchor.
        v159_norm=torch.maximum(scale.square()*.0025,scale.new_tensor(anchor.motion_rmse**2)).clamp_min(1e-5)
        loss=base+.70*tail((d.square().sum(-1)*area[None]).sum(-1)/v159_norm)
    else:
        rn=torch.maximum(extent2*.0004,extent2.new_tensor(max(anchor.reference_rmse**2,1e-5)))
        refnorm=max(anchor.reference_rmse**2,1e-5)
        re=ref["xyz"]-txyz[idx]
        rs=_lbs(bind.xyz,sw,ref["matrices"],pose["output_origin_offset"])[0]-txyz[idx]
        ds=_lbs(bind.xyz,sw,mats,pose["output_origin_offset"])-target
        def per(e,norm):
            v=e.square().sum(-1)
            return (.5*v.mean(-1)+.5*(v*area).sum(-1))/norm
        rl=per(re,rn);tl=tail(per(d,mn))
        guard=F.relu((re.square().sum(-1).mean()/refnorm).clamp_min(1e-12).sqrt()
                     -(1.10*anchor.reference_rmse+.002)/math.sqrt(refnorm)).square()
        bp=bind.parameters
        chart=torch.stack([_robust((bp[:,:3]-q[:,:3])/scale).mean(),
            _robust(basis6d_v1(bp[:,3:9])-basis6d_v1(q[:,3:9])).mean(),
            _robust(bp[:,9:12]-q[:,9:12]).mean(),_robust(bp[:,12:15]-q[:,12:15]).mean(),
            _robust((pose["translation"]-t["translation"])/scale).mean(),
            _robust(basis6d_v1(pose["rotation6d"])-basis6d_v1(t["rotation6d"])).mean(),
            _robust(pose["logscale"]-t["logscale"]).mean(),
            _robust((pose["output_origin_offset"]-t["output_origin_offset"])/scale).mean()]).mean()
        sm=native_local_trs_skin_matrices_v1(parents,
            **native_reference_relative_trs_v1(_trs(t),_trs(t),cmd),inverse_bind=source.inverse_bind())
        spec=relative_log_spectrum_v181(ref["matrices"],source_mats)
        if stage=="V161_SURFACE":
            norm=torch.maximum(scale.square()*.0025,scale.new_tensor(anchor.motion_rmse**2)).clamp_min(1e-5)
            temporal=lambda e:tail((e.square().sum(-1)*area[None]).sum(-1)/norm)
            loss=base+.70*temporal(d)+.35*temporal(ds)+.30*chart+.20*spec
        else:
            loss=(.25*base+1.2*rl+.8*guard+.70*tl+.18*per(rs,rn)+.30*tail(per(ds,mn))
                +.30*chart+.25*spec+.10*relative_log_spectrum_v181(mats,sm))
            if stage=="V163_CONSTRAINED":
                loss=loss+dual[0]*rl+dual[1]*tl+.15*_robust((pose["output_origin_offset"]-t["output_origin_offset"])/extent2.sqrt().clamp_min(.05)).mean()
    require180(_finite(loss),"MECHANICS_LOSS_NONFINITE")
    return loss

def cardinality_loss_v181(logit,y,hist):
    """V164 selected B_EXACT_MARGIN_ORDINAL; no new auxiliary classifier."""
    require180(logit.ndim==2 and logit.shape[1]>=2 and y.dtype==torch.long
        and y.shape==(len(logit),) and len(y)>0 and bool(((y>=0)&(y<logit.shape[1])).all())
        and hist.ndim==1 and len(hist)>=logit.shape[1] and _finite(logit),"COUNT_LOSS_DOMAIN")
    logit=logit.float();ce=F.cross_entropy(logit,y,reduction="none")
    w=hist[y].float().clamp_min(1).rsqrt()
    z=logit.gather(1,y[:,None]).squeeze(1)
    other=logit.masked_fill(F.one_hot(y,logit.shape[-1]).bool(),-torch.inf).amax(-1)
    margin=F.softplus(1.+other-z)
    levels=torch.arange(logit.shape[-1],device=logit.device)
    ordinal=(logit.softmax(-1)*(levels[None]-y[:,None]).abs()).sum(-1)
    return .85*ce.mean()+.15*(ce*w).sum()/w.sum()+.25*margin.mean()+.1*ordinal.mean()

def _owner_groups(model,stage):
    d=model.tessa.material_domain;axis=model.axis
    from .material_record_refinement_v66 import ADDRESS_ANCHORED_REVISION
    require180(d.record_codec.revision==ADDRESS_ANCHORED_REVISION,"TRAINING_REVISION")
    if stage=="V159_ACTION":
        return [(axis.v156_latent_mechanics,.00015),(d.record_bind_relation.surface,.0001)]
    if stage in ("V161_SURFACE","V162_CHART"):
        return [(axis.v156_latent_mechanics,.00015)]
    if stage=="V163_CONSTRAINED":
        return [(axis.v156_latent_mechanics,.0001)]
    if stage=="V164_CARDINALITY":
        return [(d.record_codec.base.count_head,.0005),(d.record_pointer.length,.0005)]
    raise ValueError("V181_TRAINING_STAGE")

def candidate_owner_optimizer_v181(model,stage):
    """Fresh stage-local optimizer, named scope; do not load V134 moments."""
    groups=_owner_groups(model,stage)
    require180(not any(m.training for m in model.modules()),"TRAINING_FROZEN_MODE")
    active={id(p) for mod,_ in groups for p in mod.parameters()}
    require180(bool(active) and active<=set(map(id,model.parameters())),"TRAINING_OWNER_SCOPE")
    for p in model.parameters():
        p.requires_grad_(id(p) in active);p.grad=None
    names=tuple(n for n,p in model.named_parameters() if id(p) in active)
    return torch.optim.AdamW([dict(params=list(m.parameters()),lr=lr) for m,lr in groups],
                            weight_decay=.001,betas=(.9,.999),eps=1e-8),names

def fit_owner_step_v181(model,opt,actor_banks,*,stage,samples,anchors=None,duals=None):
    """One actor-macro shared optimizer step; caller uses complete FIT schedule.

    Inputs are captured from the actual reviewed projection before any update.
    All sampled indices are actor-local. Modes/buffers/freezed owners cannot
    drift; unknown optional supervision is not fed to these selected losses.
    """
    groups=_owner_groups(model,stage);active={id(p) for m,_ in groups for p in m.parameters()}
    require180(active=={id(p) for g in opt.param_groups for p in g["params"]}
        =={id(p) for p in model.parameters() if p.requires_grad}
        and not any(m.training for m in model.modules())
        and bool(actor_banks) and set(actor_banks)==set(samples),"TRAINING_OPTIMIZER_SCOPE")
    frozen={n:p._version for n,p in model.named_parameters() if id(p) not in active}
    buffers={n:b._version for n,b in model.named_buffers()}
    opt.zero_grad(set_to_none=True);losses=[]
    dev=next(groups[0][0].parameters()).device
    def move(x):
        if isinstance(x,torch.Tensor):return x.detach().to(dev)
        if isinstance(x,dict):return {k:move(v) for k,v in x.items()}
        return x
    for name,b0 in actor_banks.items():
        if stage=="V164_CARDINALITY":
            b=b0
            loss=0.
            for (key,(head,_)) in zip(("record","owner"),groups):
                h,y=b[key];h,y=h.to(dev),y.to(dev)
                i=samples[name][key].to(dev)
                require180(i.ndim==1 and i.dtype==torch.long and len(i)>0 and bool(((i>=0)&(i<len(y))).all()),"COUNT_SAMPLE")
                loss=loss+cardinality_loss_v181(head(h[i]),y[i],torch.bincount(y,minlength=head(h[:1]).shape[-1]))
        else:
            idx,rows=samples[name]
            _require_fit_rows(b0,rows)
            # Move only the selected command rows, not the entire sequence.
            ri=torch.tensor(rows,dtype=torch.long)
            b=move({**b0,"fit_motion":{k:v[ri] for k,v in b0["fit_motion"].items()},
                "fit_xyz":b0["fit_xyz"][ri],"fit_ids":tuple(b0["fit_ids"][i] for i in rows)})
            rows=tuple(range(len(rows)));idx=idx.to(dev)
            require180(idx.ndim==1 and idx.dtype==torch.long and len(idx)>0
                and bool(((idx>=0)&(idx<len(b["decoded_xyz"]))).all()),"MECHANICS_SAMPLE")
            surf=model.tessa.material_domain.record_bind_relation.surface
            bind=NativeMaterialBindRelationV1(b["decoded_xyz"][idx]+surf(b["surface_h"][idx].to(next(surf.parameters()).device)).float().to(dev),b["base_bind"])
            bind,pose=apply_native_mechanics_residual_v181(model.axis.v156_latent_mechanics,b["z"],bind,b["base_pose"])
            loss=mechanics_objective_v181(bind,pose,b,idx,rows,stage=stage,anchor=anchors[name],
                dual=(0.,0.) if duals is None else duals[name])
        require180(_finite(loss),"TRAINING_LOSS")
        (loss/len(actor_banks)).backward();losses.append(float(loss.detach()))
    params=[p for g in opt.param_groups for p in g["params"]]
    require180(all(p.grad is None for p in model.parameters() if id(p) not in active)
        and all(_finite(p.grad) for p in params if p.grad is not None),"TRAINING_GRADIENT_DOMAIN")
    grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
    require180(frozen=={n:p._version for n,p in model.named_parameters() if id(p) not in active}
        and buffers=={n:b._version for n,b in model.named_buffers()},"FROZEN_OWNER_DRIFT")
    return dict(mean_loss=sum(losses)/len(losses),gradient_norm=float(grad),training_admission=False)

@torch.no_grad()
def residual_fit_rows_v181(base,targets):
    """Actual source-aligned charts. AXIS/MIRA are explicit corrected values.

    Training uses the same source-free conditioning as the eventual codec;
    source data is used for the target residual and authoritative encoder
    support only, never to condition a free decoder except through its packet.
    """
    ac=axis_chart178(base);q,o=axis_target_v181(base,targets,ac)
    bc,extent=base_context179(base)
    count,r,raw,w=support_target_v181(targets["skin"],base)
    wc=raw_weight_context181(base,bc,extent,count,r,raw)
    ax=dict(bind=NativeMaterialBindRelationV1(targets["bind_xyz"],targets["bind_parameters"]),
        parents=base["core"]["parents"],pose=targets["pose"])
    ax["inverse"]=ax["bind"].inverse_bind()
    chart=chart_action177(base,ax,targets["skin"])
    rows=dict(axis=(q,ac["context"]),origin=o,mira=(weight_encode179(w,count,"SPHERE"),wc,mask179(count)),
        surface=(chart_encode177(targets["bind_xyz"],chart,"ACTION"),chart["context"]))
    return {k:tuple(t.detach().cpu().clone() for t in v) if isinstance(v,tuple) else v.detach().cpu().clone()
            for k,v in rows.items()}

def train_residual_density_v181(cache,*,fit_ids,held_ids,device="cpu",steps=360):
    """Selected shared ACTION/COORD/SPHERE components, one optimizer at a time.

    Equal actor calibration and cyclic actor updates, FIT only; K-1 masked
    NLL for skin. A refit of the chosen charts, not historical checkpoint
    parity (rejected branches' RNG streams deliberately are not replayed).
    """
    fit=tuple(fit_ids);held=tuple(held_ids)
    require180(bool(fit) and len(set(fit))==len(fit) and bool(held) and len(set(held))==len(held)
        and not set(fit)&set(held) and set(cache)==set(fit) and type(steps) is int and steps>=len(fit),
        "DENSITY_FIT_ONLY_SPLIT")
    cfg=dict(surface=(17748,4096,1024,.0008,3),axis=(17847,256,128,.0006,21),
             mira=(17947,2048,1024,.0008,3))
    stats={};rngs={}
    for key,(seed,cal,batch,lr,width) in cfg.items():
        rng=np.random.default_rng(seed);rngs[key]=rng;xx=[];mm=[]
        for name in fit:
            v=cache[name][key]
            require180(v[0].ndim==2 and v[0].shape[1]==width and len(v[0])>0
                and len(v[1])==len(v[0]) and all(t.device.type=="cpu" and _finite(t) for t in v),"DENSITY_CACHE")
            ix=torch.from_numpy(rng.integers(0,len(v[0]),size=cal))
            xx.append(v[0][ix])
            if key=="mira":mm.append(v[2][ix])
        x=torch.cat(xx)
        if key=="mira":
            mask=torch.cat(mm);n=mask.sum(0);den=n.clamp_min(1)
            m=(x*mask).sum(0)/den;s=(((x-m).square()*mask).sum(0)/den).sqrt()
            m=torch.where(n>0,m,torch.full_like(m,.5))
            s=torch.where(n>0,s.clamp_min(1e-4),torch.full_like(s,.25))
        else:m=x.mean(0);s=x.std(0,unbiased=False).clamp_min(1e-5)
        stats[key]=(m.to(device),s.to(device))
    origin=torch.cat([cache[a]["origin"] for a in fit])
    require180(origin.shape==(len(fit),3) and _finite(origin),"DENSITY_ORIGIN")
    om=origin.mean(0).to(device);os=origin.std(0,unbiased=False).clamp_min(1e-5).to(device)
    # Isolate CPU initialization RNG from upstream native trainer.
    from .native_addressed_residual_v181 import Reversible177,AxisRev178,SkinRev179
    with torch.random.fork_rng(devices=[]):
        codec=NativeResidualCodecV181(surface_mean=stats["surface"][0],surface_std=stats["surface"][1],
            axis_mean=stats["axis"][0],axis_std=stats["axis"][1],skin_mean=stats["mira"][0],skin_std=stats["mira"][1],
            origin_mean=om,origin_std=os).to(device)
        for key,cls in (("surface",Reversible177),("axis",AxisRev178),("mira",SkinRev179)):
            torch.random.default_generator.manual_seed(cfg[key][0])
            setattr(codec,key,cls(*stats[key]).to(device))
    trace={};coverage={}
    for key,(seed,cal,batch,lr,width) in cfg.items():
        model=getattr(codec,key);rng=rngs[key]
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0001)
        logs=[];covered={a:0 for a in fit}
        for i in range(steps):
            a=fit[i%len(fit)];v=cache[a][key]
            ix=torch.from_numpy(rng.integers(0,len(v[0]),size=batch))
            vals=[t[ix].to(device) for t in v]
            z,ld=model.encode(*vals);nll=.5*z.square().sum(-1)-ld
            loss=nll.sum()/vals[2].sum().clamp_min(1) if key=="mira" else nll.mean()
            require180(_finite(loss),"DENSITY_NLL")
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step();covered[a]+=1
            if (i+1)%90==0 or i+1==steps:logs.append(dict(step=i+1,nll=float(loss.detach())))
        trace[key]=logs;coverage[key]=covered
    codec.eval().requires_grad_(False)
    receipt=dict(schema="BUSTED.NativeResidualFitCandidate.v1",fit_ids=list(fit),held_ids=list(held),
        steps_per_component=steps,selected_optimizer_steps=3*steps,coverage=coverage,trace=trace,
        source_model_optimizer_steps=0,training_admission=False,flow_admission=False)
    return codec,{**receipt,"receipt_sha256":digest_json(receipt)}


def fit_bank_digest_v181(bank):
    from .native_face_layer_truth_v1 import tensor_sha256_v1
    def fields(x):
        if isinstance(x,torch.Tensor):return {"tensor_sha256":tensor_sha256_v1(x)}
        if isinstance(x,dict):return {k:fields(v) for k,v in x.items()}
        if isinstance(x,(tuple,list)):return [fields(v) for v in x]
        return x
    return digest_json(fields(bank))

def _verified_fit_banks(model,captures,stage,fit_ids,held_ids):
    from .native_dual_coupled_stationary_v1 import _frozen_pin
    fit=tuple(fit_ids);held=tuple(held_ids)
    require180(bool(fit) and len(set(fit))==len(fit) and len(set(held))==len(held)
        and not set(fit)&set(held) and set(captures)==set(fit),"CANDIDATE_ACTOR_SPLIT")
    parent=_frozen_pin(model);banks={};profiles=set()
    for a in fit:
        c=captures[a];r=c["receipt"];b=c["bank"]
        require180(r["receipt_sha256"]==digest_json({k:v for k,v in r.items() if k!="receipt_sha256"})
            and r["stage"]==stage and r["parent_state"]==parent and not r["training_admission"]
            and r["bank_sha256"]==fit_bank_digest_v181(b),"CANDIDATE_CAPTURE_PIN")
        require180(r["source_profile_sha256"] not in profiles,"DUPLICATE_SOURCE_PROFILE")
        profiles.add(r["source_profile_sha256"]);banks[a]=b
    return banks,parent

def train_verified_residual_density_v181(model,captures,*,fit_ids,held_ids,device="cpu",steps=360):
    """Fit from exact Factory captures, not arbitrary caller-provided arrays."""
    banks,parent=_verified_fit_banks(model,captures,"V181_DENSITY",fit_ids,held_ids)
    codec,r=train_residual_density_v181(banks,fit_ids=fit_ids,held_ids=held_ids,device=device,steps=steps)
    require180(_verified_fit_banks(model,captures,"V181_DENSITY",fit_ids,held_ids)[1]==parent,"DENSITY_PARENT_DRIFT")
    r={k:v for k,v in r.items() if k!="receipt_sha256"}
    r.update(parent_state=parent,source_capture_sha256={a:captures[a]["receipt"]["receipt_sha256"] for a in fit_ids})
    return codec,{**r,"receipt_sha256":digest_json(r)}

@torch.no_grad()
def _fit_bank_metrics(model,b,stage):
    """All FIT commands; no held labels accepted by this evaluator."""
    if stage=="V164_CARDINALITY":
        groups=_owner_groups(model,stage);out={}
        for key,(head,_) in zip(("record","owner"),groups):
            h,y=b[key];dev=next(head.parameters()).device;correct=0;mae=0;ce=0.
            for start in range(0,len(y),4096):
                v=y[start:start+4096].to(dev);logit=head(h[start:start+4096].to(dev)).float()
                p=logit.argmax(-1);correct+=int((p==v).sum());mae+=int((p-v).abs().sum())
                ce+=float(F.cross_entropy(logit,v,reduction="sum"))
            out[key]=dict(accuracy=correct/len(y),mae=mae/len(y),ce=ce/len(y),exact=correct==len(y))
        return out
    head=model.axis.v156_latent_mechanics;surf=model.tessa.material_domain.record_bind_relation.surface
    dev=next(head.parameters()).device
    x=b["decoded_xyz"].to(dev);p=b["base_bind"].to(dev);z=b["z"].to(dev)
    pose={k:v.to(dev) for k,v in b["base_pose"].items()}
    bind=NativeMaterialBindRelationV1(x+surf(b["surface_h"].to(next(surf.parameters()).device)).float().to(dev),p)
    bind,pose=apply_native_mechanics_residual_v181(head,z,bind,pose)
    skin=b["skin"].to(dev);parents=b["parents"]
    t={k:v.to(dev) for k,v in b["target_pose"].items()}
    rm=_mats(parents,bind,pose)
    rr=_lbs(bind.xyz,skin,rm,pose["output_origin_offset"])[0]-t["reference_xyz"]
    ref=float(rr.double().square().sum(-1).mean().sqrt())
    target_bind=NativeMaterialBindRelationV1(b["target_bind_xyz"].to(dev),b["target_bind"].to(dev))
    sm=_mats(parents,target_bind,t)
    singular=torch.linalg.svdvals(rm[:,:3,:3].double())
    condition=float((singular[:,0]/singular[:,-1].clamp_min(1e-30)).max())
    spectrum=float(relative_log_spectrum_v181(rm,sm));source_skin=b["target_skin"].to(dev)
    assert not set(b["fit_ids"])&set(b["held_ids"])
    errs=[];source_errs=[]
    for start in range(0,len(b["fit_ids"]),8):
        rows=tuple(range(start,min(start+8,len(b["fit_ids"]))));_require_fit_rows(b,rows)
        cmd={k:v[list(rows)].to(dev) for k,v in b["fit_motion"].items()}
        m=native_local_trs_skin_matrices_v1(parents,
            **native_reference_relative_trs_v1(_trs(pose),_trs(t),cmd),inverse_bind=bind.inverse_bind())
        r=_lbs(bind.xyz,skin,m,pose["output_origin_offset"])-b["fit_xyz"][list(rows)].to(dev)
        errs.extend(r.double().square().sum(-1).mean(-1).sqrt().tolist())
        rs=_lbs(bind.xyz,source_skin,m,pose["output_origin_offset"])-b["fit_xyz"][list(rows)].to(dev)
        source_errs.extend(rs.double().square().sum(-1).mean(-1).sqrt().tolist())
    br=float((bind.xyz-b["target_bind_xyz"].to(dev)).double().square().sum(-1).mean().sqrt())
    return dict(reference_rmse=ref,motion_rmse=sum(errs)/len(errs),worst_motion_rmse=max(errs),bind_rmse=br,
        source_weight_replay_rmse=sum(source_errs)/len(source_errs),matrix_condition=condition,relative_log_spectrum=spectrum)

def fit_native_owner_candidate_v181(model,captures,*,stage,fit_ids,held_ids=(),device="cpu",
        steps=None,fit_anchors=None):
    """Explicit bounded shared fitting, with best FIT-only overlay selection.

    Historical warm/ridge candidates are not silently synthesized here. The
    caller must start from its separately verified parent. New V163 refits
    require V159 FIT anchors for all actors; retention on held commands and
    actual free replay are independent downstream courts, not selection inputs.
    """
    banks,parent=_verified_fit_banks(model,captures,stage,fit_ids,held_ids)
    groups=_owner_groups(model,stage);fit=tuple(fit_ids)
    count=stage=="V164_CARDINALITY"
    poses=2 if stage=="V159_ACTION" else 4
    coverage=max(math.ceil(max(len(b[k][1]) for k in ("record","owner"))/1024)
        if count else math.ceil(len(b["fit_ids"])/poses) for b in banks.values())
    default={"V161_SURFACE":64,"V162_CHART":96,"V163_CONSTRAINED":80}.get(stage,96)
    budget=max(default,coverage) if steps is None else steps
    require180(type(budget) is int and budget>=coverage,"CANDIDATE_FULL_COVERAGE")
    require180(stage not in ("V161_SURFACE","V162_CHART","V163_CONSTRAINED") or (fit_anchors is not None and set(fit_anchors)==set(fit)),
        "V163_V159_FIT_ANCHORS_REQUIRED")
    rng=torch.Generator().manual_seed({"V159_ACTION":15947,"V161_SURFACE":16147,"V162_CHART":16247,"V163_CONSTRAINED":16347,"V164_CARDINALITY":16447}[stage])
    seq={}
    for a,b in banks.items():
        if count:seq[a]={k:torch.randperm(len(b[k][1]),generator=rng) for k in ("record","owner")}
        else:seq[a]=fit_command_rows_v181(b["fit_ids"],b["held_ids"],seed=int(torch.randint(0,2**31-1,(1,),generator=rng)),steps=budget,poses_per_step=poses)
    def snap(m):return {k:t.detach().cpu().clone() for k,t in m.state_dict().items()}
    initial=[snap(m) for m,_ in groups]
    opt=None
    try:
        # Only active cached heads need accelerator residency.
        for m,_ in groups:m.to(device)
        opt,names=candidate_owner_optimizer_v181(model,stage)
        baseline={a:_fit_bank_metrics(model,b,stage) for a,b in banks.items()}
        anchors=None if count else (fit_anchors if fit_anchors is not None else
            {a:FitAnchorV181(r["reference_rmse"],r["motion_rmse"],r["worst_motion_rmse"]) for a,r in baseline.items()})
        duals={a:(0.,0.) for a in fit};best=[snap(m) for m,_ in groups];selected=[0]*len(groups);logs=[]
        def rank(m,k=None):
            if count:
                q=[r[k] for r in m.values()]
                return (-sum(r["exact"] for r in q),-sum(r["accuracy"] for r in q),
                        sum(r["mae"] for r in q),sum(r["ce"] for r in q))
            gaps=[];score=0.
            for a,r in m.items():
                b=baseline[a]
                limits=b if stage=="V159_ACTION" else vars(anchors[a])
                for k,f in (("reference_rmse",1.10),("motion_rmse",1.05),("worst_motion_rmse",1.10)):
                    gaps.append(max(0.,r[k]/max(f*limits[k]+.002,1e-5)-1.))
                weights=(("reference_rmse",.3),("motion_rmse",.5),("worst_motion_rmse",.2)) if stage=="V159_ACTION" else (
                    ("reference_rmse",.45),("motion_rmse",.30),("source_weight_replay_rmse",.15),("worst_motion_rmse",.10))
                score+=sum(w*r[k]/max(limits.get(k,b[k]),1e-5) for k,w in weights)
            if stage in ("V162_CHART","V163_CONSTRAINED"):
                for k in ("matrix_condition","relative_log_spectrum"):
                    gaps.append(max(0.,sum(r[k] for r in m.values())/max(1.15*sum(r[k] for r in baseline.values()),1e-5)-1.))
            return (sum(g>0 for g in gaps),max(gaps),score/len(m))
        origin_receipt=None
        best_rank=[rank(baseline,k) for k in ("record","owner")] if count else [rank(baseline)]
        if stage=="V163_CONSTRAINED":
            # The selected historical alpha was zero: do not apply a new
            # terminal chart delta here. Origin proposal uses only FIT replay.
            h=model.axis.v156_latent_mechanics.origin
            before=snap(h)
            beta,origin_receipt=_origin_recenter_candidate(model,banks,anchors)
            with torch.no_grad():
                h.weight.add_(beta[:-1].T.to(h.weight));h.bias.add_(beta[-1].to(h.bias))
            proposal={a:_fit_bank_metrics(model,b,stage) for a,b in banks.items()}
            ok=rank(proposal)<best_rank[0] and sum(r["reference_rmse"] for r in proposal.values())<=1.03*sum(r["reference_rmse"] for r in baseline.values())
            origin_receipt["selected"]=bool(ok)
            if ok:best=[snap(g) for g,_ in groups];best_rank[0]=rank(proposal)
            else:h.load_state_dict(before,strict=True)
        for i in range(budget):
            samples={}
            for a,b in banks.items():
                if count:samples[a]={k:p[(torch.arange(min(1024,len(p)))+i*1024)%len(p)] for k,p in seq[a].items()}
                else:samples[a]=(torch.randperm(len(b["decoded_xyz"]),generator=rng)[:min(512,len(b["decoded_xyz"]))],seq[a][i])
            stats=fit_owner_step_v181(model,opt,banks,stage=stage,samples=samples,anchors=anchors,duals=duals)
            if (i+1)%16==0 or i+1==budget:
                m={a:_fit_bank_metrics(model,b,stage) for a,b in banks.items()}
                if stage=="V163_CONSTRAINED":
                    duals={a:update_fit_duals_v181(anchors[a],FitAnchorV181(r["reference_rmse"],r["motion_rmse"],r["worst_motion_rmse"]),duals[a]) for a,r in m.items()}
                # No candidate can be selected before complete command/row coverage.
                if i+1>=coverage:
                    if count:
                        for n,k in enumerate(("record","owner")):
                            q=[r[k] for r in m.values()];p=[r[k] for r in baseline.values()]
                            ok=(sum(r["accuracy"] for r in q)>=sum(r["accuracy"] for r in p)+len(q)*(.005 if k=="record" else .01)
                                and sum(r["exact"] for r in q)>=sum(r["exact"] for r in p)
                                and all(x["accuracy"]>=y["accuracy"]-.005 for x,y in zip(q,p))
                                and sum(r["mae"] for r in q)<=1.02*sum(r["mae"] for r in p)+len(q)*1e-5)
                            if ok and rank(m,k)<best_rank[n]:
                                best[n]=snap(groups[n][0]);best_rank[n]=rank(m,k);selected[n]=i+1
                    else:
                        ok=all(sum(r[k] for r in m.values())<=1.03*sum(r[k] for r in baseline.values())
                            for k in ("reference_rmse","bind_rmse"))
                        if ok and rank(m)<best_rank[0]:
                            best=[snap(g) for g,_ in groups];best_rank[0]=rank(m);selected=[i+1]*len(groups)
                logs.append(dict(step=i+1,stats=stats,fit_metrics=m))
        for (m,_),s in zip(groups,best):m.load_state_dict(s,strict=True)
        final={a:_fit_bank_metrics(model,b,stage) for a,b in banks.items()}
    except BaseException:
        for (m,_),s in zip(groups,initial):m.load_state_dict(s,strict=True)
        raise
    finally:
        for m,_ in groups:m.cpu()
        model.requires_grad_(False)
        for p in model.parameters():p.grad=None
    receipt=dict(schema="BUSTED.NativeOwnerFitCandidate.v1",stage=stage,parent_state=parent,
        source_capture_sha256={a:captures[a]["receipt"]["receipt_sha256"] for a in fit},
        fit_ids=list(fit),held_ids=list(held_ids),parameter_names=list(names),steps=budget,
        minimum_coverage_steps=coverage,selected_steps=selected,history=logs,baseline=baseline,
        selected_fit_metrics=final,origin_proposal=origin_receipt,teacher_admission=False,training_admission=False,
        independent_held_and_free_replay_court_required=True,optimizer_resume_supported=False,
        standalone_historical_hold=stage in ("V161_SURFACE","V162_CHART"))
    return {**receipt,"receipt_sha256":digest_json(receipt)}


def curriculum_phase_v149(round_index):
    """One-based round, one deterministic actor visit per round."""
    require180(type(round_index) is int and round_index>=1,"CURRICULUM_ROUND")
    if round_index<=8:return "GEOMETRY",.0003,.1
    if round_index<=12:return "POINTER_GRAPH_SKIN",.0003,.1
    return "JOINT_RAMP",.0001,min(1.,.1*(round_index-12))

def curriculum_loss_v149(result,round_index):
    """Recovered from 256 historical optimizer receipts.

    Geometry and structure stages are explicit losses, not a blind rescale of
    the full objective. The joint stage preserves optional reviewed channels
    and ramps only authored/reference replay losses. No held terms.
    """
    phase,_,ramp=curriculum_phase_v149(round_index);raw=result["terms"]
    if phase=="GEOMETRY":
        loss=100*raw["position"]+raw["record_count"]+2*raw["record_local_geometry"]
    elif phase=="POINTER_GRAPH_SKIN":
        mandatory=("axis","influence","record_component_balance","record_cross",
            "record_multiplicity","record_stop","record_within","skin")
        loss=sum(raw[k] for k in mandatory)+.05*raw["quantization"]
        if "native_parent_control_frame" in raw:loss=loss+raw["native_parent_control_frame"]
    else:
        weighted=result["weighted_terms"]
        loss=sum(v*(ramp if k in ("authored_pose","reference_cycle","reference_joint_cycle",
                        "reference_source_replay") else 1.) for k,v in weighted.items())
    require180(_finite(loss),"CURRICULUM_LOSS")
    return loss

def latent_parent_loss_v181(head,z,parents,*,step,continuation=False):
    """Selected V155 64-step CE warmup then V94 margin; V156 continuation."""
    from .experts.axis.native_graph_first_candidate_v1 import native_parent_margin_loss_v94
    p=torch.as_tensor(parents,dtype=torch.long,device=z.device);n=len(p)
    require180(len(z)==n and n>=2 and type(step) is int and step>=1,"PARENT_FIT_ADDRESS")
    logits=head(z);labels=torch.where(p<0,n,p)
    ce=F.cross_entropy(logits,labels)
    return ce+(.25*native_parent_margin_loss_v94(logits,p) if continuation or step>64 else 0.)

def mira_recovery_optimizer_v152(model):
    """Actual selected MIRA owners only, including source FSQ encoders."""
    from .native_material_training_v1 import NATIVE_DUAL_MIRA_ACTIVE_PREFIXES
    rates=(6e-5,6e-5,6e-5,3e-4,3e-4,9e-4)
    groups=[]
    for prefix,lr in zip(NATIVE_DUAL_MIRA_ACTIVE_PREFIXES,rates):
        ps=[p for n,p in model.named_parameters() if n.startswith(prefix)]
        require180(bool(ps),"MIRA_RECOVERY_OWNER")
        groups.append(dict(params=ps,lr=lr))
    ids={id(p) for g in groups for p in g["params"]}
    for p in model.parameters():p.requires_grad_(id(p) in ids);p.grad=None
    return torch.optim.AdamW(groups,weight_decay=.001,betas=(.9,.999),eps=1e-8)

def mira_recovery_loss_v152(result):
    """Actual V133 dual-skin target objective, 0.05 FSQ commitment only."""
    raw=result["terms"];loss=raw["skin"]+.05*raw["quantization"]
    require180(_finite(loss),"MIRA_RECOVERY_LOSS")
    return loss


def sampled_mira_forward_v144(mira,b,idx):
    """V144/V152: full source FSQ pooling BEFORE sampling vertex loss."""
    from .mira_sparse_source_fsq_v1 import sparse_source_influence_fsq_latents_v1
    from .experts.mira.native_joint_field_v123 import decode_native_joint_field_v123
    from .experts.mira.native_dual_relation_v1 import native_dual_skin_objective_v1
    latent=sparse_source_influence_fsq_latents_v1(mira.codec,b["indices"][None],b["values"][None],
        torch.cat((b["h"][None],b["xyz"][None]),-1),b["j"][None],surface_vertex_mass=b["mass"])
    codes,ids,hard_code=mira.codec.quantizer(latent)
    quant=F.mse_loss(torch.tanh(latent),hard_code.detach())
    rel=mira.native_dual_relation;t=b["target"][idx];x=b["x"][idx];h=b["h"][idx];j=b["j"];p=b["p"];par=b["par"]
    zj=rel.dual.encode_joints(j,p,par,codes[0]);zv=rel.dual.encode_vertices(h,x,zj,t)
    ss,ww=rel._logits(h,x,j,p,par,codes[0],zv,zj)
    logp=F.log_softmax(ww.float()+F.logsigmoid(ss.float()),dim=-1);q=logp.exp()
    hard,_,_=decode_native_joint_field_v123(ss,ww,cap=12)
    skin=hard.detach()+(q-q.detach())
    return dict(skin=skin,loss=native_dual_skin_objective_v1(ss,ww,t,logp,skin),quant=quant,ids=ids)

class MiraFitSamplerV152:
    """512 cyclic uniform, 256 multi-influence, 128 support error, 128 tail."""
    def __init__(self,target,*,seed):
        require180(target.ndim==2 and len(target)>0,"MIRA_SAMPLE_DOMAIN")
        self.target=target.detach().cpu();self.g=torch.Generator().manual_seed(seed)
        self.n=len(target);self.order=torch.randperm(self.n,generator=self.g);self.cursor=0
        self.multi=torch.where((self.target>0).sum(-1)>1)[0]
        if not len(self.multi):self.multi=torch.arange(self.n)
        self.covered=torch.zeros(self.n,dtype=torch.bool)
    def sample(self,skin):
        p=skin.detach().cpu();t=self.target
        require180(p.shape==t.shape and _finite(p),"MIRA_SAMPLE_PRED")
        tv=(p-t).abs().sum(-1)*.5
        hard=(((p>0)!=(t>0)).sum(-1).float()+tv).topk(min(512,self.n)).indices
        tail=(p-t).abs().amax(-1).topk(min(512,self.n)).indices
        pieces=[];need=512
        while need:
            if self.cursor==self.n:
                self.order=torch.randperm(self.n,generator=self.g);self.cursor=0
            n=min(self.n-self.cursor,need)
            q=self.order[self.cursor:self.cursor+n];pieces.append(q);self.covered[q]=True
            self.cursor+=n;need-=n
        draw=lambda pool,k:pool[torch.randint(len(pool),(k,),generator=self.g)]
        idx=torch.cat((*pieces,draw(self.multi,256),draw(hard,128),draw(tail,128)))
        return idx[torch.randperm(len(idx),generator=self.g)]

def fit_mira_recovery_candidate_v181(model,captures,*,fit_ids,held_ids=(),device="cpu",rounds=32):
    """Shared sampled MIRA candidate; frozen chart, no encoder/AXIS/TESSA update.

    Fit-only snapshot selection and explicit complete uniform coverage. No
    independent held replay or automatic checkpoint/admission promotion.
    """
    banks,parent=_verified_fit_banks(model,captures,"V152_MIRA",fit_ids,held_ids)
    require180(type(rounds) is int and rounds>=max(math.ceil(len(b["target"])/512) for b in banks.values()),
               "MIRA_UNIFORM_COVERAGE")
    from .native_material_training_v1 import NATIVE_DUAL_MIRA_ACTIVE_PREFIXES
    from .native_execution_v1 import native_execution_v1
    names={n:p for n,p in model.named_parameters() if n.startswith(NATIVE_DUAL_MIRA_ACTIVE_PREFIXES)}
    frozen={n:p._version for n,p in model.named_parameters() if n not in names and not n.startswith("mira.")}
    # The MIRA architecture is the existing owner; only its active leaves
    # enter AdamW. Move only that expert, not the large frozen model.
    initial={n:p.detach().cpu().clone() for n,p in names.items()}
    best={**initial};best_round=0;history=[]
    samplers={a:MiraFitSamplerV152(b["target"],seed=15247+i) for i,(a,b) in enumerate(banks.items())}
    def gpu(b):return {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in b.items()}
    def eval_fit():
        pred={};metrics={}
        with torch.no_grad(),native_execution_v1("compact"):
            for a,b in banks.items():
                g=gpu(b);out=sampled_mira_forward_v144(model.mira,g,torch.arange(len(g["target"]),device=device))
                pred[a]=out["skin"].cpu();t=b["target"]
                tv=(pred[a]-t).abs().sum(-1)*.5
                metrics[a]=dict(tv=float(tv.mean()),support=float(((pred[a]>0)==(t>0)).all(-1).float().mean()))
        return metrics,pred
    try:
        model.mira.to(device);op=mira_recovery_optimizer_v152(model);baseline,pred=eval_fit()
        score=lambda m:sum(v["tv"] for v in m.values())/len(m)
        bestscore=score(baseline)
        for i in range(rounds):
            # Pair contributions averaged once per shared update, not 16 actor models.
            order=list(banks);op.zero_grad(set_to_none=True)
            for start in range(0,len(order),2):
                pair=order[start:start+2]
                for a in pair:
                    b=gpu(banks[a]);idx=samplers[a].sample(pred[a]).to(device)
                    with native_execution_v1("compact"):
                        out=sampled_mira_forward_v144(model.mira,b,idx);loss=out["loss"]+.05*out["quant"]
                        require180(_finite(loss),"MIRA_FIT_LOSS");(loss/len(pair)).backward()
                torch.nn.utils.clip_grad_norm_(list(names.values()),1.,error_if_nonfinite=True);op.step();op.zero_grad(set_to_none=True)
            metrics,pred=eval_fit();history.append(dict(round=i+1,fit=metrics))
            ok=all(v["tv"]<=baseline[a]["tv"]+.02 for a,v in metrics.items())
            if all(s.covered.all() for s in samplers.values()) and ok and score(metrics)<bestscore:
                best={n:p.detach().cpu().clone() for n,p in names.items()};bestscore=score(metrics);best_round=i+1
        require180(frozen=={n:p._version for n,p in model.named_parameters() if n not in names and not n.startswith("mira.")},
                   "MIRA_FROZEN_NATIVE_DRIFT")
        with torch.no_grad():
            for n,p in names.items():p.copy_(best[n].to(p))
    except BaseException:
        with torch.no_grad():
            for n,p in names.items():p.copy_(initial[n].to(p))
        raise
    finally:
        model.mira.cpu();model.requires_grad_(False)
        for p in model.parameters():p.grad=None
    r=dict(schema="BUSTED.NativeMiraFitCandidate.v1",parent_state=parent,
        source_capture_sha256={a:captures[a]["receipt"]["receipt_sha256"] for a in fit_ids},rounds=rounds,
        fit_ids=list(fit_ids),held_ids=list(held_ids),selected_round=best_round,
        baseline=baseline,fit_history=history,training_admission=False,independent_held_and_free_replay_court_required=True)
    return {**r,"receipt_sha256":digest_json(r)}


def fit_latent_parent_candidate_v181(model,captures,*,fit_ids,held_ids=(),device="cpu",steps=384,continuation=False):
    """Shared raw latent address relation; macro actor CE with margin warmup."""
    banks,parent=_verified_fit_banks(model,captures,"V155_PARENT",fit_ids,held_ids)
    require180(type(steps) is int and steps>=1,"PARENT_FIT_BUDGET")
    head=model.axis.v155_latent_parent;initial={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    head.to(device).requires_grad_(True);op=torch.optim.AdamW(head.parameters(),lr=.0001 if continuation else .001,weight_decay=.001)
    @torch.no_grad()
    def audit():
        out={}
        for a,b in banks.items():
            p=torch.as_tensor(b["parents"],device=device,dtype=torch.long)
            p=torch.where(p<0,len(p),p);z=head(b["z"].to(device))
            out[a]=dict(accuracy=float((z.argmax(-1)==p).float().mean()),ce=float(F.cross_entropy(z,p)))
        return out
    try:
        baseline=audit();best=initial;best_step=0;history=[]
        def rank(m):return (-sum(x["accuracy"] for x in m.values()),sum(x["ce"] for x in m.values()))
        br=rank(baseline)
        for i in range(1,steps+1):
            op.zero_grad(set_to_none=True)
            for b in banks.values():
                loss=latent_parent_loss_v181(head,b["z"].to(device),b["parents"],step=i,continuation=continuation)
                require180(_finite(loss),"PARENT_FIT_LOSS");(loss/len(banks)).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True);op.step()
            if i%16==0 or i==steps:
                m=audit();history.append(dict(step=i,fit=m))
                if all(v["accuracy"]>=baseline[a]["accuracy"] for a,v in m.items()) and rank(m)<br:
                    best={k:v.detach().cpu().clone() for k,v in head.state_dict().items()};best_step=i;br=rank(m)
        head.load_state_dict(best,strict=True)
    except BaseException:
        head.load_state_dict(initial,strict=True);raise
    finally:
        head.cpu().requires_grad_(False)
        for p in head.parameters():p.grad=None
    r=dict(schema="BUSTED.NativeLatentParentFitCandidate.v1",parent_state=parent,
        source_capture_sha256={a:captures[a]["receipt"]["receipt_sha256"] for a in fit_ids},
        fit_ids=list(fit_ids),held_ids=list(held_ids),steps=steps,selected_step=best_step,fit_history=history,
        teacher_admission=False,training_admission=False,independent_free_graph_court_required=True)
    return {**r,"receipt_sha256":digest_json(r)}


def fit_shared_origin_ridge_v163(X,Y):
    """One shared terminal origin correction, dual FP64 ridge (.01)."""
    require180(X.ndim==2 and Y.shape==(len(X),3) and len(X)>0 and _finite(X) and _finite(Y),
        "ORIGIN_RIDGE_DOMAIN")
    X=X.double();Y=Y.double()
    rms=X.square().mean(0).sqrt().clamp_min(1e-3);Z=X/rms
    K=Z@Z.T/len(Z);lam=(K.diagonal().mean()*.01).clamp_min(1e-12)
    coef=torch.linalg.solve(K+lam*torch.eye(len(K),device=K.device,dtype=K.dtype),Y)
    beta=(Z.T@coef/len(Z))/rms[:,None]
    require180(_finite(beta),"ORIGIN_RIDGE_NONFINITE")
    return beta

@torch.no_grad()
def _origin_recenter_candidate(model,banks,anchors):
    """Selected V163 FIT_RECENTER_SHARED proposal, never one bias per actor.

    Compute exact translation sufficient statistics from existing learned
    bind/AXIS/MIRA replay, then solve the *shared* terminal origin layer.
    The caller compares with unchanged FIT state and may reject the proposal.
    """
    head=model.axis.v156_latent_mechanics;surf=model.tessa.material_domain.record_bind_relation.surface
    dev=next(head.parameters()).device
    X=[];Y=[];holder={}
    hook=head.origin.register_forward_pre_hook(lambda m,args:holder.update(h=args[0].detach()))
    try:
        for a,b in banks.items():
            x=b["decoded_xyz"].to(dev);z=b["z"].to(dev);p=b["base_bind"].to(dev)
            pose={k:v.to(dev) for k,v in b["base_pose"].items()}
            surface=x+surf(b["surface_h"].to(next(surf.parameters()).device)).float().to(dev)
            bind,pose=apply_native_mechanics_residual_v181(head,z,NativeMaterialBindRelationV1(surface,p),pose)
            h=holder["h"].reshape(-1).double()
            require180(h.numel()==head.origin.in_features,"ORIGIN_FEATURE_OWNER")
            X.append(torch.cat((h,h.new_ones(1))))
            w=b["skin"].to(dev);t={k:v.to(dev) for k,v in b["target_pose"].items()};parents=b["parents"]
            origin=pose["output_origin_offset"]
            ref=(_lbs(bind.xyz,w,_mats(parents,bind,pose),origin)[0]-t["reference_xyz"]).double().mean(0)
            means=[]
            for start in range(0,len(b["fit_ids"]),8):
                rows=tuple(range(start,min(start+8,len(b["fit_ids"]))));_require_fit_rows(b,rows)
                cmd={k:v[list(rows)].to(dev) for k,v in b["fit_motion"].items()}
                m=native_local_trs_skin_matrices_v1(parents,
                    **native_reference_relative_trs_v1(_trs(pose),_trs(t),cmd),inverse_bind=bind.inverse_bind())
                means.append((_lbs(bind.xyz,w,m,origin)-b["fit_xyz"][list(rows)].to(dev)).double().mean(1))
            mean=torch.cat(means).mean(0)
            ex=(t["reference_xyz"].amax(0)-t["reference_xyz"].amin(0)).square().sum().clamp_min(1e-5)
            rn=max(anchors[a].reference_rmse**2,1e-5,float(.0004*ex))
            mn=max(anchors[a].motion_rmse**2,1e-5,float(.0004*ex))
            cr=.6/rn;ct=.4/mn
            Y.append(-(cr*ref+ct*mean)/(cr+ct))
    finally:hook.remove()
    X=torch.stack(X);Y=torch.stack(Y);beta=fit_shared_origin_ridge_v163(X,Y)
    pred=X@beta
    # Actor exclusion here is a diagnostic of this small linear solve only.
    loo=[]
    if len(X)>1:
        for i in range(len(X)):
            mask=torch.arange(len(X),device=dev)!=i
            loo.append(float((X[i]@fit_shared_origin_ridge_v163(X[mask],Y[mask])-Y[i]).norm()))
    return beta,dict(actor_rows=len(X),shared_head_fit_rmse=float((pred-Y).square().sum(-1).mean().sqrt()),
        leave_one_actor_out_mean_error=None if not loo else sum(loo)/len(loo),
        independent_actor_admission=False)
