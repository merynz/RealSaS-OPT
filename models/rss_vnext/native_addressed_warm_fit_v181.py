"""Selected V150/V161/V162 refit candidates on real material owners.

The existing Factory capture binder supplies FIT-only banks. These are
diagnostic candidates, not a new training/teacher admission or historical
checkpoint replay. V161/162 were HOLD as standalone replacements.
"""
from dataclasses import fields
from hashlib import sha256
import math
import torch
from .factory_reference_layer_bank_v1 import digest_json
from .material_record_address_v1 import NativeMaterialRecordTargetsV1
from .native_addressed_training_v181 import (
    _verified_fit_banks, _finite, _mats, _lbs, _trs, _require_fit_rows,
    _fit_bank_metrics, FitAnchorV181, fit_command_rows_v181,
    fit_owner_step_v181, candidate_owner_optimizer_v181, relative_log_spectrum_v181,
    apply_native_mechanics_residual_v181)
from .native_addressed_residual_v181 import require180
from .material_bind_relation_v1 import NativeMaterialBindRelationV1,basis6d_v1
from .native_local_trs_pose_v1 import native_local_trs_skin_matrices_v1
from .native_indexed_authored_pose_v1 import native_reference_relative_trs_v1

GEOMETRY_NAMES=("record_codec","record_coupler","articulation_code","articulation_decode")

def geometry_reopen_v150(domain,bank):
    """Cache only pre-record and pre-coupler features; D/Z stay differentiable."""
    require180(set(bank)=={"vertices","surface_features","joint_xyz","joint_features","record_targets"},"V150_BANK_FIELDS")
    r=bank["record_targets"];policy=domain.record_codec.policy
    require180(set(r)=={f.name for f in fields(NativeMaterialRecordTargetsV1) if f.name!="policy"},"V150_RECORD_FIELDS")
    targets=NativeMaterialRecordTargetsV1(policy=policy,**r)
    z=domain._encode_prepared_record_payload_v1(bank["vertices"],bank["surface_features"],
        bank["joint_xyz"],bank["joint_features"],targets)
    opened,ah=domain.decode_native_records_v1(z)
    terms=domain.record_codec.native_loss(opened,bank["vertices"],targets)
    terms["record_count"]=terms.pop("count")
    return z,opened,targets,terms

def geometry_loss_v150(terms):
    loss=100.*terms["position"]+terms["record_count"]+2.*terms["record_local_geometry"]
    require180(_finite(loss),"V150_GEOMETRY_LOSS")
    return loss

def _move(b,device):
    if isinstance(b,torch.Tensor):return b.detach().to(device)
    if isinstance(b,dict):return {k:_move(v,device) for k,v in b.items()}
    return b

def _snap(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

@torch.no_grad()
def geometry_fit_metrics_v150(domain,banks,*,device):
    rows={}
    for actor,bank in banks.items():
        b=_move(bank,device);_,opened,t,terms=geometry_reopen_v150(domain,b)
        pred=opened.realize(t.counts).xyz
        truth=b["vertices"][t.raw_vertex_ids]
        acc=(opened.count_logits.argmax(-1)+1==t.counts).float().mean()
        rows[actor]=dict(geometry_rmse=float((pred-truth).double().square().sum(-1).mean().sqrt()),
            count_accuracy=float(acc),loss=float(geometry_loss_v150(terms)))
        require180(all(math.isfinite(v) for v in rows[actor].values()),"V150_GEOMETRY_METRICS")
    return rows

def geometry_candidate_eligible_v150(current,initial):
    """Historical actor-macro FIT improvement/retention thresholds."""
    require180(bool(initial) and set(current)==set(initial),"V150_COHORT")
    macro=lambda rows,k:sum(r[k] for r in rows.values())/len(rows)
    return (macro(current,"count_accuracy")>=macro(initial,"count_accuracy")+.001
        and macro(current,"geometry_rmse")<=1.01*macro(initial,"geometry_rmse")
        and all(r["count_accuracy"]>=initial[a]["count_accuracy"]-.05
            and r["geometry_rmse"]<=1.10*initial[a]["geometry_rmse"]+.002
            for a,r in current.items()))

def fit_geometry_candidate_v150(model,captures,*,fit_ids,held_ids=(),device="cpu",rounds=24,seed=47):
    """Fresh scoped AdamW equals resetting active moments at entry.

    One shared optimizer, two actor losses averaged per update. Frozen
    upstream cached tensors, no source pointer/AXIS/MIRA loss or held inputs.
    Non-scope historical moments are deliberately not loaded or mutated.
    """
    from .native_execution_v1 import native_execution_v1
    banks,parent=_verified_fit_banks(model,captures,"V150_GEOMETRY",fit_ids,held_ids)
    require180(type(rounds) is int and rounds>=1,"V150_ROUNDS")
    domain=model.tessa.material_domain;modules={k:getattr(domain,k) for k in GEOMETRY_NAMES}
    initial={k:_snap(m) for k,m in modules.items()};best=initial;selected=0;history=[];updates=0
    active_ids={id(p) for m in modules.values() for p in m.parameters()}
    frozen={n:p._version for n,p in model.named_parameters() if id(p) not in active_ids}
    try:
        for m in modules.values():m.to(device).requires_grad_(True).eval()
        params=[p for m in modules.values() for p in m.parameters()]
        require180(len(params)==len(active_ids) and active_ids==set(map(id,params)),"V150_PARAMETER_SCOPE")
        op=torch.optim.AdamW(params,lr=.0003,betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False,fused=False)
        with native_execution_v1("compact"):
            baseline=geometry_fit_metrics_v150(domain,banks,device=device)
            best_rank=(float("inf"),float("inf"))
            for step in range(1,rounds+1):
                order=sorted(banks,key=lambda a:sha256(f"{seed}:{step+16}:{a}".encode()).hexdigest())
                for m in modules.values():m.train()
                for start in range(0,len(order),2):
                    pair=order[start:start+2];op.zero_grad(set_to_none=True)
                    for a in pair:
                        _,_,_,terms=geometry_reopen_v150(domain,_move(banks[a],device))
                        (geometry_loss_v150(terms)/len(pair)).backward()
                    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);op.step();updates+=1
                    require180(all(p.grad is None for p in model.parameters() if id(p) not in active_ids),"V150_FROZEN_GRADIENT")
                for m in modules.values():m.eval()
                if step%4==0 or step==rounds:
                    rows=geometry_fit_metrics_v150(domain,banks,device=device)
                    rank=(sum(r["geometry_rmse"] for r in rows.values())/len(rows),
                          -sum(r["count_accuracy"] for r in rows.values())/len(rows))
                    eligible=geometry_candidate_eligible_v150(rows,baseline)
                    history.append(dict(round=step,updates=updates,fit=rows,eligible=eligible))
                    if eligible and rank<best_rank:
                        best={k:_snap(m) for k,m in modules.items()};selected=step;best_rank=rank
        require180(frozen=={n:p._version for n,p in model.named_parameters() if id(p) not in active_ids},"V150_FROZEN_OWNER_DRIFT")
        for k,m in modules.items():m.load_state_dict(best[k],strict=True)
    except BaseException:
        for k,m in modules.items():m.load_state_dict(initial[k],strict=True)
        raise
    finally:
        for m in modules.values():m.cpu().requires_grad_(False).eval()
        model.requires_grad_(False)
        for p in model.parameters():p.grad=None
    r=dict(schema="BUSTED.NativeCoupledGeometryFitCandidate.v1",parent_state=parent,
        source_capture_sha256={a:captures[a]["receipt"]["receipt_sha256"] for a in banks},
        fit_ids=list(fit_ids),held_ids=list(held_ids),rounds=rounds,updates=updates,selected_round=selected,
        baseline=baseline,history=history,parameter_names=[n for n,p in model.named_parameters() if id(p) in active_ids],
        zero_active_optimizer_moments=True,non_scope_optimizer_state_not_loaded=True,
        teacher_admission=False,training_admission=False,independent_free_replay_court_required=True)
    return {**r,"receipt_sha256":digest_json(r)}

def _design(h):
    return torch.cat((h.double(),torch.ones((len(h),1),device=h.device,dtype=torch.float64)),1)


def coupled_normal_equation_v161(X,Y,G,w):
    """Full 3x3 LBS pullback metric, not three independent regressions."""
    n,d=X.shape
    require180(Y.shape==(n,3) and G.shape==(n,3,3) and w.shape==(n,)
        and all(t.dtype==torch.float64 and _finite(t) for t in (X,Y,G,w)), "V161_NORMAL_DOMAIN")
    G=G*w[:,None,None];H=X.new_zeros((3*d,3*d))
    for i in range(3):
        for j in range(i,3):
            block=X.T@(G[:,i,j,None]*X)
            H[i*d:(i+1)*d,j*d:(j+1)*d]=block
            if i!=j:H[j*d:(j+1)*d,i*d:(i+1)*d]=block.T
    return H,(X.T@torch.einsum("nij,nj->ni",G,Y)).T.reshape(-1)


def solve_ridge_v181(H,rhs,ridge):
    require180(H.ndim==2 and H.shape[0]==H.shape[1]==rhs.shape[0]
        and H.dtype==rhs.dtype==torch.float64 and _finite(H) and _finite(rhs)
        and math.isfinite(ridge) and ridge>0,"WARM_RIDGE_DOMAIN")
    H=(H+H.T)*.5;lam=(H.diagonal().mean()*ridge).clamp_min(1e-12)
    A=H+lam*torch.eye(len(H),device=H.device,dtype=H.dtype)
    L,info=torch.linalg.cholesky_ex(A)
    require180(int(info)==0,"WARM_RIDGE_NOT_SPD")
    x=torch.cholesky_solve(rhs.reshape(len(H),-1),L).reshape(rhs.shape)
    rel=(A@x-rhs).norm()/rhs.norm().clamp_min(1e-12)
    require180(_finite(x) and float(rel)<1e-5,"WARM_RIDGE_RESIDUAL")
    return x,dict(ridge=float(lam),relative_normal_residual=float(rel),dimension=len(H))


def _split(n,gen,dev):
    require180(n>=2,"WARM_PROBE_SIZE")
    p=torch.randperm(n,generator=gen).to(dev);cut=max(1,min(n-1,int(.8*n)))
    return p[:cut],p[cut:]


@torch.no_grad()
def _surface_metric_bank(b,device):
    # Stream FIT commands so no held or complete sequence allocation on GPU.
    x=b["target_bind_xyz"].to(device);w=b["target_skin"].to(device)
    t=_move(b["target_pose"],device)
    inverse=NativeMaterialBindRelationV1(x,b["target_bind"].to(device)).inverse_bind()
    G=torch.zeros((len(x),3,3),device=device,dtype=torch.float64)
    extent=[];floor=[];ix=torch.arange(min(1024,len(x)),device=device)
    for start in range(0,len(b["fit_ids"]),8):
        rows=tuple(range(start,min(start+8,len(b["fit_ids"]))));_require_fit_rows(b,rows)
        cmd={k:v[list(rows)].to(device) for k,v in b["fit_motion"].items()}
        m=native_local_trs_skin_matrices_v1(b["parents"],
            **native_reference_relative_trs_v1(_trs(t),_trs(t),cmd),inverse_bind=inverse)
        L=torch.einsum("vj,sjkl->svkl",w,m[:,:,:3,:3]).double()
        G+=torch.einsum("svki,svkj->vij",L,L)
        y=b["fit_xyz"][list(rows)].to(device)
        extent.extend((y.amax(1)-y.amin(1)).double().square().sum(-1).tolist())
        e=_lbs(x[ix],w[ix],m,t["output_origin_offset"])-y[:,ix]
        floor.extend(e.double().square().sum(-1).mean(-1).sqrt().tolist())
    G/=len(b["fit_ids"])
    require180(_finite(G) and torch.allclose(G,G.transpose(-1,-2),atol=1e-7,rtol=1e-7)
        and max(floor)<1e-4,"V161_SOURCE_REPLAY_OR_METRIC")
    train,probe=_split(len(x),torch.Generator().manual_seed(16147),device)
    return dict(X=b["surface_h"].to(device),base=b["decoded_xyz"].to(device),
        target=x,area=b["area"].to(device).double(),gram=G,train=train,probe=probe,
        scale2=(x.amax(0)-x.amin(0)).double().square().sum().clamp_min(1e-5),
        posed_norm2=max(sum(extent)/len(extent),1e-5),source_floor=max(floor))


@torch.no_grad()
def fit_surface_initialization_v161(model,captures,*,fit_ids,held_ids=(),device="cpu"):
    """Compare coordinate/physical FIT ridge; install only eligible warm state.

    On V143 the explicit linear skip is solved around the *full* live head,
    preserving its nonlinear residual. Historical linear-only notebook
    assertion is not used to replace the already selected residual owner.
    """
    banks,parent=_verified_fit_banks(model,captures,"V161_SURFACE",fit_ids,held_ids)
    head=model.tessa.material_domain.record_bind_relation.surface
    initial=_snap(head);head.to(device)
    def metrics():
        out={}
        for a,g in gpu.items():
            e=(g["base"]+head(g["X"]).float()-g["target"]).double();r={}
            push=torch.einsum("ni,nij,nj->n",e,g["gram"],e).clamp_min(0.)
            for name in ("train","probe"):
                i=g[name];w=g["area"][i];w=w/w.sum().clamp_min(1e-12)
                r[name+"_bind_rmse"]=float((e[i].square().sum(-1)*w).sum().sqrt())
                r[name+"_normalized_action_rmse"]=float(((push[i]*w).sum()/g["posed_norm2"]).sqrt())
            require180(all(math.isfinite(v) for v in r.values()),"V161_METRICS")
            out[a]=r
        return out
    try:
        gpu={a:_surface_metric_bank(b,device) for a,b in banks.items()}
        base=metrics();d=head.weight.shape[1]+1
        require180(head.weight.shape[0]==3 and head.bias.shape==(3,),"V161_SURFACE_SKIP")
        rms2=torch.zeros(d,device=device,dtype=torch.float64)
        for g in gpu.values():
            i=g["train"];w=g["area"][i];w=w/w.sum().clamp_min(1e-12)
            rms2+=(_design(g["X"][i]).square()*w[:,None]).sum(0)/len(gpu)
        rms=rms2.sqrt().clamp_min(1e-3)
        best=initial;best_rank=None;selected=None;reports=[]
        macro=lambda m,k:sum(r[k] for r in m.values())/len(m)
        for physical in (False,True):
            head.load_state_dict(initial,strict=True)
            H=torch.zeros((3*d,3*d),device=device,dtype=torch.float64);rhs=H.new_zeros(3*d)
            for g in gpu.values():
                i=g["train"];X=_design(g["X"][i])/rms
                Y=(g["target"][i]-g["base"][i]-head(g["X"][i]).float()).double()
                w=g["area"][i];w=w/(w.sum().clamp_min(1e-12)*len(gpu))
                G=torch.eye(3,device=device,dtype=torch.float64).expand(len(i),3,3)/g["scale2"]
                if physical:G=.10*G+.90*g["gram"][i]/g["posed_norm2"]
                h,r=coupled_normal_equation_v161(X,Y,G,w);H+=h;rhs+=r
            delta,solve=solve_ridge_v181(H,rhs,1e-4);delta=delta.reshape(3,d)/rms
            head.weight.add_(delta[:,:-1].to(head.weight));head.bias.add_(delta[:,-1].to(head.bias))
            m=metrics();gaps=[max(0.,r["probe_bind_rmse"]/max(1.10*base[a]["probe_bind_rmse"]+.002,1e-5)-1) for a,r in m.items()]
            k="probe_normalized_action_rmse";rank=(sum(g>0 for g in gaps),max(gaps),
                sum(r[k]/max(base[a][k],1e-5) for a,r in m.items())/len(m))
            ok=rank[0]==0 and macro(m,k)<=.98*macro(base,k) and macro(m,"probe_bind_rmse")<=1.02*macro(base,"probe_bind_rmse")
            arm="B_PHYSICAL_ACTION_RIDGE" if physical else "A_COORDINATE_RIDGE"
            reports.append(dict(arm=arm,fit=m,rank=rank,eligible=ok,solve=solve))
            if ok and (best_rank is None or rank<best_rank):best=_snap(head);best_rank=rank;selected=arm
        head.load_state_dict(best,strict=True)
    except BaseException:
        head.load_state_dict(initial,strict=True);raise
    finally:
        head.cpu()
    r=dict(schema="BUSTED.NativeSurfaceWarmInitialization.v1",parent_state=parent,
        source_capture_sha256={a:captures[a]["receipt"]["receipt_sha256"] for a in banks},
        source_replay_floor={a:g["source_floor"] for a,g in gpu.items()},baseline=base,arms=reports,
        selected_arm=selected,linear_skip_around_full_head=True,standalone_historical_hold=True,
        teacher_admission=False,training_admission=False,requires_fresh_capture_for_calibration=True)
    return {**r,"receipt_sha256":digest_json(r)}


@torch.no_grad()
def fit_chart_initialization_v162(model,captures,*,fit_ids,held_ids=(),fit_anchors,device="cpu"):
    """Shared 27-channel terminal solve, alpha-zero control, FIT probe only."""
    from .native_addressed_training_v181 import _robust
    banks,parent=_verified_fit_banks(model,captures,"V162_CHART",fit_ids,held_ids)
    require180(set(fit_anchors)==set(banks),"V162_V159_ANCHORS")
    h=model.axis.v156_latent_mechanics;initial=_snap(h);h.to(device);gpu={};holder={}
    a1=h.bind.register_forward_pre_hook(lambda m,x:holder.update(bind=x[0].detach()))
    a2=h.pose.register_forward_pre_hook(lambda m,x:holder.update(pose=x[0].detach()))
    try:
        rng=torch.Generator().manual_seed(16247)
        for a,b in banks.items():
            z=b["z"].to(device);db,dp,_=h(z)
            require180(torch.equal(holder["bind"],holder["pose"]),"V162_TERMINAL_FEATURE_PARITY")
            q=b["target_bind"].to(device);p=b["base_bind"].to(device)
            t=_move(b["target_pose"],device);base=_move(b["base_pose"],device)
            target=torch.cat((q-p,*(t[k]-base[k] for k in ("translation","rotation6d","logscale"))),-1)
            X=_design(holder["bind"]);Y=(target-torch.cat((db,dp),-1)).double()
            train,probe=_split(len(X),rng,device)
            gpu[a]=dict(X=X,Y=Y,train=train,probe=probe,z=z,q=q,p=p,t=t,base=base,
                scale=(b["target_bind_xyz"].amax(0)-b["target_bind_xyz"].amin(0)).norm().clamp_min(.05).to(device))
    except BaseException:
        h.cpu();raise
    finally:a1.remove();a2.remove()
    def chart():
        result={}
        for a,g in gpu.items():
            db,dp,_=h(g["z"]);p=g["p"]+db;q=g["q"];base=g["base"];t=g["t"];i=g["probe"]
            terms=[_robust((p[i,:3]-q[i,:3])/g["scale"]).mean(),
                _robust(basis6d_v1(p[i,3:9])-basis6d_v1(q[i,3:9])).mean(),
                _robust(p[i,9:12]-q[i,9:12]).mean(),_robust(p[i,12:15]-q[i,12:15]).mean(),
                _robust((base["translation"][i]+dp[i,:3]-t["translation"][i])/g["scale"]).mean(),
                _robust(basis6d_v1(base["rotation6d"][i]+dp[i,3:9])-basis6d_v1(t["rotation6d"][i])).mean(),
                _robust(base["logscale"][i]+dp[i,9:12]-t["logscale"][i]).mean()]
            result[a]=float(torch.stack(terms).mean())
        return result
    try:
        rms=(sum(g["X"][g["train"]].square().mean(0) for g in gpu.values())/len(gpu)).sqrt().clamp_min(1e-3)
        d=len(rms);H=rms.new_zeros((d,d));rhs=rms.new_zeros((d,27))
        for g in gpu.values():
            i=g["train"];X=g["X"][i]/rms;w=1./(len(i)*len(gpu))
            H+=w*X.T@X;rhs+=w*X.T@g["Y"][i]
        delta,solve=solve_ridge_v181(H,rhs,.001);delta=delta.T/rms
        baseline={a:_fit_bank_metrics(model,b,"V162_CHART") for a,b in banks.items()};cb=chart()
        def rank(m):
            gaps=[];score=0.
            for a,r in m.items():
                b=baseline[a];v=vars(fit_anchors[a])
                for k,f in (("reference_rmse",1.10),("motion_rmse",1.05),("worst_motion_rmse",1.10)):
                    gaps.append(max(0.,r[k]/max(f*v[k]+.002,1e-5)-1))
                score+=sum(w*r[k]/max(v.get(k,b[k]),1e-5) for k,w in
                    (("reference_rmse",.45),("motion_rmse",.30),("source_weight_replay_rmse",.15),("worst_motion_rmse",.10)))
            for k in ("matrix_condition","relative_log_spectrum"):
                gaps.append(max(0.,sum(r[k] for r in m.values())/max(1.15*sum(r[k] for r in baseline.values()),1e-5)-1))
            return (sum(g>0 for g in gaps),max(gaps),score/len(m))
        best=initial;best_rank=rank(baseline);selected=0.;reports=[]
        for alpha in (0.,.125,.25,.5,1.):
            h.load_state_dict(initial,strict=True)
            for linear,v in ((h.bind,delta[:15]),(h.pose,delta[15:])):
                linear.weight.add_((alpha*v[:,:-1]).to(linear.weight));linear.bias.add_((alpha*v[:,-1]).to(linear.bias))
            c=chart();m={a:_fit_bank_metrics(model,b,"V162_CHART") for a,b in banks.items()}
            r=rank(m);ok=alpha==0. or sum(c.values())<=.98*sum(cb.values())
            reports.append(dict(alpha=alpha,eligible=ok,rank=r,chart=c,fit=m))
            if ok and r<best_rank:best=_snap(h);best_rank=r;selected=alpha
        h.load_state_dict(best,strict=True)
    except BaseException:
        h.load_state_dict(initial,strict=True);raise
    finally:h.cpu()
    r=dict(schema="BUSTED.NativeAxisChartWarmInitialization.v1",parent_state=parent,
        source_capture_sha256={a:captures[a]["receipt"]["receipt_sha256"] for a in banks},
        solve=solve,arms=reports,selected_alpha=selected,standalone_historical_hold=True,
        teacher_admission=False,training_admission=False,requires_fresh_capture_for_calibration=True)
    return {**r,"receipt_sha256":digest_json(r)}
