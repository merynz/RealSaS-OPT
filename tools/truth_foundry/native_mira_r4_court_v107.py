"""V107: dense MIRA continued fit, support objective, and same-width latent bypass.

All arms begin from the actual retained V106.1 flat influence baseline at
step 192. Fresh optimizer for EVERY arm; no comparison to stale optimizer.
Source support is loss-side or explicitly labelled audit-only, never a
decoder condition. Free latent arms are diagnostic, not model candidates.
"""
from __future__ import annotations
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from models.rss_vnext.native_capacity_profile_v8 import make_busted_native_capacity_config_v8
from models.rss_vnext.unified_character_model import RSSvNextSkinCoupler
from models.rss_vnext.native_material_training_v1 import native_material_skin_loss_v1
from models.rss_vnext.native_execution_v1 import native_execution_v1
from tools.truth_foundry.native_mira_r4_court_v1 import (
    sha, write_json, save_pt, cpu_state, encode, decode, hard_skin, metrics, atlas,
)
from tools.truth_foundry.native_mira_r4_court_v106 import (
    read_pins, load_actor, decorate, detailed, pose_atlas,
)

PREVIOUS_RESULTS_SHA="e122ee45ab0448188b228f2c7f3673119daae146425ce7b09eb4e94a94e31ffe"
PREVIOUS_HEAD="bba512fe4d620017821b53f0a21a19b4e78451db"
ARMS=("CONTINUE_BASE","CONTINUE_SUPPORT_RANK","FREE_HARD","FREE_CONTINUOUS")

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()

def support_rank_loss(p,target,area,joint_support_area):
    """Balance positive support addresses by actor-wide source support area.
    Each exact source-positive joint outranks the strongest exact zero at
    that vertex. No source support restriction in the forward decoder.
    The original dense KL + hard L1 still supervises actual weight values.
    """
    if p.shape!=target.shape or p.ndim!=2 or area.shape!=(len(p),) or joint_support_area.shape!=(p.shape[1],):
        raise ValueError("V107_SUPPORT_RANK_SHAPE")
    with torch.autocast(device_type=p.device.type,enabled=False):
        positive=target.detach()>0
        logp=p.float().clamp_min(1e-12).log()
        largest_negative=logp.masked_fill(positive,float("-inf")).amax(-1,keepdim=True)
        ranking=F.softplus(largest_negative-logp+math.log(2.))
        # A source-positive pair is a known support address in these exact
        # full native skin fields; zeros here are not unreviewed PART labels.
        w=area.detach().float()[:,None]*positive / joint_support_area.detach().float().clamp_min(1e-12)[None,:]
        return (w*ranking).sum()/w.sum().clamp_min(1e-12)

@torch.no_grad()
def support_oracle(p,target):
    """Audit only: exact support, predicted relative weights. Not inference."""
    masked=p*(target>0)
    total=masked.sum(-1,keepdim=True)
    if not bool((total>0).all()):
        return None,int((total<=0).sum())
    return masked/total,0

def codes_for(m,d,free,continuous):
    if free is None:
        return encode(m,d,True,False)
    hard,ids,q=m.codec.quantizer(free)
    commit=F.mse_loss(free.tanh(),q.detach())
    return (free.tanh() if continuous else hard),ids,commit,free

@torch.no_grad()
def evaluate_arm(m,d,free,continuous,ablate=False):
    m.eval()
    rows=torch.arange(d["n"],device=d["h"].device)
    codes,ids,_,z=codes_for(m,d,free,continuous)
    p=decode(m,d,rows,codes,False,full=True)
    result=metrics(d,p,ids)
    a=d["mass"];target=d["skin"];h=hard_skin(p,False)
    result["outside_true_support_mass"]=float(a@((h*(target==0)).sum(-1)))
    result["dense_outside_true_support_mass"]=float(a@((p*(target==0)).sum(-1)))
    q,missing=support_oracle(p,target)
    result["oracle_support_zero_mass_rows"]=missing
    if q is not None:
        om=metrics(d,q,ids)
        result["source_support_oracle_audit"]={k:om[k] for k in ("tv","holdout_rmse","holdout_area_rmse","top1")}
    else:
        result["source_support_oracle_audit"]=None
    if ablate:
        for name,alt in (("roll",codes.roll(1,dims=1)),("identical",codes[:,:1].expand_as(codes)),
                         ("zero",torch.zeros_like(codes)),("hard",m.codec.quantizer(z)[0]),("continuous",z.tanh())):
            q=decode(m,d,rows,alt,False,full=True)
            result["code_"+name]=dict(change_tv=float(a@((q-p).abs().sum(-1)*.5)),
                target_tv=float(a@((hard_skin(q,False)-target).abs().sum(-1)*.5)))
    return result,p.detach()

def run(root,previous,out,steps=256,query=512):
    if not torch.cuda.is_available():raise RuntimeError("V107_REQUIRES_GPU")
    if not 64<=steps<=512 or not 128<=query<=1024:raise ValueError("V107_BUDGET")
    prior_path=previous/"RESULTS.json";prior=json.loads(prior_path.read_text())
    prior_status=json.loads((previous/"STATUS.json").read_text())
    prior_pin=json.loads((previous/"EXECUTION_PIN.json").read_text())
    if (sha(prior_path)!=PREVIOUS_RESULTS_SHA or prior_status.get("status")!="PASS_V106_RUN_ONLY"
            or prior_status.get("results_sha256")!=PREVIOUS_RESULTS_SHA
            or prior_pin.get("repository_head")!=PREVIOUS_HEAD
            or prior.get("training_admission") is not False):
        raise ValueError("V107_PRIOR_RUN_PIN")
    pins,manifest=read_pins(root)
    if manifest!=prior["source_extraction"] or {k:list(v) for k,v in pins.items()}!=prior["source_pins"]:
        raise ValueError("V107_SOURCE_EXTRACTION_DRIFT")
    cfg=make_busted_native_capacity_config_v8(native_graph_readout_policy="FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1")
    device=torch.device("cuda")
    out.mkdir(parents=True,exist_ok=True)
    result=dict(schema="BUSTED.NativeMIRAR4Court.v107",previous_results_sha256=PREVIOUS_RESULTS_SHA,
        previous_repository_head=PREVIOUS_HEAD,source_pins=pins,source_extraction=manifest,
        steps=steps,query=query,source_geometry_and_historical_carrier_fixed=True,
        source_skin_decoder_mask=False,oracle_evaluation_only=True,free_latents_diagnostic_only=True,
        fresh_optimizer_all_arms=True,heldout_actor_generalization=False,training_admission=False,
        teacher_admission=False,actors={})
    write_json(out/"STATUS.json",dict(status="RUNNING",training_admission=False))
    for actor in ("Valkyra","Hatssut"):
        d=load_actor(root,actor,device,cfg,pins);decorate(d,root,pins[actor][2])
        cpath=previous/actor/"INFLUENCE_BASE"/"BEST.pt"
        csha=digest(cpath)
        old=torch.load(cpath,map_location="cpu",weights_only=True)
        expected=prior["actors"][actor]["arms"]["INFLUENCE_BASE"]
        if old["step"]!=192 or expected["best_step"]!=192 or abs(old["metrics"]["tv"]-expected["metrics"]["tv"])>1e-8:
            raise ValueError("V107_PRIOR_CHECKPOINT_RECEIPT")
        initial=old["model"];del old
        torch.manual_seed(107)
        probe=RSSvNextSkinCoupler(cfg).to(device);probe.load_state_dict(initial,strict=True);probe.eval()
        with torch.no_grad(),native_execution_v1("compact"):
            start,_=evaluate_arm(probe,d,None,False)
            _,_,_,initial_z=encode(probe,d,True,False)
            initial_z=initial_z.detach().clone()
        for k in ("tv","top1","holdout_rmse","holdout_area_rmse"):
            if abs(start[k]-expected["metrics"][k])>2e-5:
                raise ValueError(("V107_PRIOR_CHECKPOINT_REPLAY",actor,k,start[k],expected["metrics"][k]))
        del probe;torch.cuda.empty_cache()
        eligible=torch.where(d["mass"]>0)[0].cpu()
        rng=torch.Generator().manual_seed(107)
        schedule=[eligible[torch.randperm(len(eligible),generator=rng)[:min(query,len(eligible))]].to(device)
                  for _ in range(steps)]
        support_area=d["mass"]@(d["skin"]>0).float()
        ar=dict(vertices=d["n"],joints=d["j"],source_replay_rmse=d["source_rmse"],
                starting_checkpoint_sha256=csha,starting_metrics=start,arms={})
        result["actors"][actor]=ar
        for name in ARMS:
            started=time.monotonic()
            ad=out/actor/name;ad.mkdir(parents=True,exist_ok=True)
            torch.manual_seed(107)
            m=RSSvNextSkinCoupler(cfg).to(device);m.load_state_dict(initial,strict=True);m.requires_grad_(False)
            m.spatial_decoder.requires_grad_(True)
            free=None
            continuous=name=="FREE_CONTINUOUS"
            if name.startswith("FREE_"):
                free=torch.nn.Parameter(initial_z.clone())
                groups=[dict(params=list(m.spatial_decoder.parameters()),lr=1e-3),
                        dict(params=[free],lr=1e-2)]
            else:
                mods=(m.codec.vertex_encode,m.codec.joint_encode,m.codec.latent_head)
                for mod in mods:mod.requires_grad_(True)
                groups=[dict(params=[p for p in m.parameters() if p.requires_grad],lr=1e-3)]
            opt=torch.optim.AdamW(groups,weight_decay=.01)
            ps=[p for g in opt.param_groups for p in g["params"]]
            def snapshot(step,score):
                return dict(model=cpu_state(m),free_latent=None if free is None else free.detach().cpu(),
                            optimizer=opt.state_dict(),step=step,metrics=score,arm=name)
            history=[]
            with native_execution_v1("compact"):
                score,_=evaluate_arm(m,d,free,continuous)
                if not continuous and abs(score["tv"]-start["tv"])>2e-5:
                    raise ValueError("V107_MATCHED_START_DRIFT")
                best=score["tv"];history.append(dict(step=0,**score));save_pt(ad/"BEST.pt",snapshot(0,score))
                for step,rows in enumerate(schedule,1):
                    m.train();opt.zero_grad(set_to_none=True)
                    codes,_,commit,_=codes_for(m,d,free,continuous)
                    p=decode(m,d,rows,codes,False)
                    mass=d["mass"][rows];mass=mass/mass.sum()
                    target=d["skin"][rows]
                    sk=native_material_skin_loss_v1(p,hard_skin(p,True),target,mass)
                    rank=support_rank_loss(p,target,mass,support_area) if name=="CONTINUE_SUPPORT_RANK" else p.new_zeros(())
                    loss=sk+rank+(0 if continuous else .05*commit)
                    if not bool(torch.isfinite(loss)):raise RuntimeError("V107_NONFINITE_LOSS")
                    loss.backward()
                    if not all(bool(torch.isfinite(v.grad).all()) for v in ps if v.grad is not None):
                        raise RuntimeError("V107_NONFINITE_GRAD")
                    opt.step()
                    row=dict(step=step,loss=float(loss.detach()),skin_loss=float(sk.detach()),
                             support_rank_loss=float(rank.detach()),commitment=float(commit.detach()))
                    if step%32==0 or step==steps:
                        score,p=evaluate_arm(m,d,free,continuous);row.update(score)
                        if score["tv"]<best:best=score["tv"];save_pt(ad/"BEST.pt",snapshot(step,score))
                        print(actor,name,step,"TV",score["tv"],"leakage",score["outside_true_support_mass"],flush=True)
                    history.append(row);write_json(ad/"HISTORY.json",history)
                save_pt(ad/"LATEST.pt",snapshot(steps,score))
                ck=torch.load(ad/"BEST.pt",map_location="cpu",weights_only=True)
                m.load_state_dict(ck["model"],strict=True)
                if free is not None:
                    with torch.no_grad():free.copy_(ck["free_latent"])
                final,p=evaluate_arm(m,d,free,continuous,ablate=True)
                if abs(final["tv"]-ck["metrics"]["tv"])>2e-5:raise RuntimeError("V107_BEST_REPLAY_DRIFT")
                atlas(d,p,ad/"ATLAS.png");state=pose_atlas(d,p,ad/"POSE_ATLAS.png")
                detail=detailed(d,p);write_json(ad/"DISTRIBUTION.json",detail)
                np.savez_compressed(ad/"SKIN.npz",source=d["skin"].cpu().numpy(),predicted=hard_skin(p,False).cpu().numpy(),
                                    dense=p.cpu().numpy(),groups=d["groups"].cpu().numpy())
                ar["arms"][name]=dict(best_step=ck["step"],metrics=final,distribution=detail,
                    free_latent_diagnostic=free is not None,rendered_holdout_state_index=state,
                    elapsed_sec=time.monotonic()-started)
                write_json(out/"RESULTS.json",result)
            del m,opt,ps,groups,ck,p,free
            torch.cuda.empty_cache()
        del d,schedule,initial,initial_z
        torch.cuda.empty_cache()
    write_json(out/"STATUS.json",dict(status="PASS_V107_RUN_ONLY",training_admission=False,
                                     results_sha256=sha(out/"RESULTS.json")))
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("inputs","previous","out"):parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--steps",type=int,default=256);parser.add_argument("--query",type=int,default=512)
    a=parser.parse_args()
    try:run(a.inputs,a.previous,a.out,a.steps,a.query)
    except BaseException as e:
        a.out.mkdir(parents=True,exist_ok=True)
        write_json(a.out/"STATUS.json",dict(status="HOLD_V107",error=repr(e),training_admission=False))
        raise
