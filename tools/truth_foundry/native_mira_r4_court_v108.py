"""V108: qualify explicit geometry and support addressing in existing MIRA.

Warm-start only real encoded V107 baseline (never free actor latents).
No source labels in decoder. Matched query schedule, fresh optimizer, same
native support policy and exact prior checkpoint replay. Candidate head
state is isolated until actual evidence supports owner integration.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from models.rss_vnext.native_capacity_profile_v8 import make_busted_native_capacity_config_v8
from models.rss_vnext.unified_character_model import RSSvNextSkinCoupler
from models.rss_vnext.native_material_training_v1 import native_material_skin_loss_v1
from models.rss_vnext.native_execution_v1 import native_execution_v1
from models.rss_vnext.mira_native_joint_support_field_v1 import (
    native_pair_geometry_v1, NativeJointSupportFieldV1, support_field_loss_v1, combine_skin_support_v1,
)
from tools.truth_foundry.native_mira_r4_court_v1 import (
    sha, write_json, save_pt, cpu_state, encode, hard_skin, metrics, atlas,
)
from tools.truth_foundry.native_mira_r4_court_v106 import (
    read_pins, load_actor, decorate, detailed, pose_atlas,
)
from tools.truth_foundry.native_mira_r4_court_v107 import digest,support_oracle

PREVIOUS_SHA="56d894999f05327a23915245750d2a59116668a358b0c929ea6eaf2a2bd1b2e8"
PREVIOUS_HEAD="3f4b541a1103072d893d6cc428b603a0bf1f0700"
ARMS=("CONTINUE_BASE","PIVOT_PRIOR","GEOMETRY_GATE","GEOMETRY_GATE_SUP")

def decode(m,d,rows,codes,head,name):
    valid=torch.ones((1,d["j"]),device=codes.device,dtype=torch.bool)
    logits=m.spatial_decoder(d["h"][:,rows],d["xyz"][:,rows],d["jh"],codes,valid,
        vertex_normals=d["normals"][:,rows],return_weights=False).unnormalized_logits[0]
    if head is None:return logits.softmax(-1),None
    pivot_only=name=="PIVOT_PRIOR"
    s=[]
    for ix in rows.split(512):
        s.append(head(d["pair_geometry"][ix],d["h"][0,ix],d["jh"][0],codes[0],pivot_only=pivot_only))
    support=torch.cat(s,dim=0)
    return combine_skin_support_v1(logits,support,pivot_only=pivot_only),support

@torch.no_grad()
def evaluate(m,d,head,name,ablate=False):
    m.eval()
    if head is not None:head.eval()
    rows=torch.arange(d["n"],device=d["h"].device)
    codes,ids,_,z=encode(m,d,True,False)
    p,s=decode(m,d,rows,codes,head,name)
    a=d["mass"];t=d["skin"];h=hard_skin(p,False)
    result=metrics(d,p,ids)
    result["outside_true_support_mass"]=float(a@((h*(t==0)).sum(-1)))
    result["dense_outside_true_support_mass"]=float(a@((p*(t==0)).sum(-1)))
    q,missing=support_oracle(p,t)
    result["oracle_support_zero_mass_rows"]=missing
    om=metrics(d,q,ids) if q is not None else None
    result["source_support_oracle_audit"]=None if om is None else {k:om[k] for k in ("tv","holdout_rmse","holdout_area_rmse","top1")}
    if head is not None:
        result["pivot_gain"]=float(head.pivot_gain)
        result["support_field_loss"]=float(support_field_loss_v1(s,t,a))
        if name!="PIVOT_PRIOR":
            pos=t>0
            result["support_positive_recall"]=float(a@(((s>=0)&pos).sum(-1)/pos.sum(-1)))
            neg=~pos
            result["support_negative_false_positive_rate"]=float(a@(((s>=0)&neg).sum(-1)/neg.sum(-1).clamp_min(1)))
    if ablate:
        for label,alt in (("roll",codes.roll(1,dims=1)),("identical",codes[:,:1].expand_as(codes)),
                          ("zero",torch.zeros_like(codes)),("continuous",z.tanh())):
            q,_=decode(m,d,rows,alt,head,name)
            result["code_"+label]=dict(change_tv=float(a@((q-p).abs().sum(-1)*.5)),
                target_tv=float(a@((hard_skin(q,False)-t).abs().sum(-1)*.5)))
        if head is not None:
            q,_=decode(m,d,rows,codes,None,name)
            result["remove_support_field_audit"]=dict(change_tv=float(a@((q-p).abs().sum(-1)*.5)),target_tv=float(a@((hard_skin(q,False)-t).abs().sum(-1)*.5)))
    return result,p.detach()

def run(root,previous,out,steps=192,query=512):
    if not torch.cuda.is_available():raise RuntimeError("V108_REQUIRES_GPU")
    if not 64<=steps<=512 or not 128<=query<=1024:raise ValueError("V108_BUDGET")
    prior_path=previous/"RESULTS.json";prior=json.loads(prior_path.read_text())
    status=json.loads((previous/"STATUS.json").read_text());pin=json.loads((previous/"EXECUTION_PIN.json").read_text())
    if (sha(prior_path)!=PREVIOUS_SHA or status.get("results_sha256")!=PREVIOUS_SHA
            or status.get("status")!="PASS_V107_RUN_ONLY" or pin.get("repository_head")!=PREVIOUS_HEAD
            or prior.get("training_admission") is not False):
        raise ValueError("V108_PRIOR_PIN")
    pins,manifest=read_pins(root)
    if manifest!=prior["source_extraction"] or {k:list(v) for k,v in pins.items()}!=prior["source_pins"]:
        raise ValueError("V108_SOURCE_PIN")
    cfg=make_busted_native_capacity_config_v8(native_graph_readout_policy="FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1")
    device=torch.device("cuda");out.mkdir(parents=True,exist_ok=True)
    result=dict(schema="BUSTED.NativeMIRAR4Court.v108",previous_results_sha256=PREVIOUS_SHA,previous_repository_head=PREVIOUS_HEAD,
        source_pins=pins,source_extraction=manifest,steps=steps,query=query,source_geometry_and_historical_carrier_fixed=True,
        source_skin_decoder_mask=False,oracle_evaluation_only=True,free_latents=False,fresh_optimizer_all_arms=True,
        heldout_actor_generalization=False,training_admission=False,teacher_admission=False,actors={})
    write_json(out/"STATUS.json",dict(status="RUNNING",training_admission=False))
    for actor in ("Valkyra","Hatssut"):
        d=load_actor(root,actor,device,cfg,pins);decorate(d,root,pins[actor][2])
        d["pair_geometry"]=native_pair_geometry_v1(d["xyz"][0],d["pivots"],d["parents"],d["geo"])
        cpath=previous/actor/"CONTINUE_BASE"/"BEST.pt";old=torch.load(cpath,map_location="cpu",weights_only=True)
        expected=prior["actors"][actor]["arms"]["CONTINUE_BASE"]
        if (old["arm"]!="CONTINUE_BASE" or old["free_latent"] is not None or old["step"]!=expected["best_step"]
                or abs(old["metrics"]["tv"]-expected["metrics"]["tv"])>1e-8):
            raise ValueError("V108_PREVIOUS_CHECKPOINT_RECEIPT")
        initial=old["model"];del old
        torch.manual_seed(108)
        probe=RSSvNextSkinCoupler(cfg).to(device);probe.load_state_dict(initial,strict=True)
        with torch.no_grad(),native_execution_v1("compact"):
            start,_=evaluate(probe,d,None,"CONTINUE_BASE")
            codes,_,_,_=encode(probe,d,True,False)
            code_width=codes.shape[-2]*codes.shape[-1]
        for k in ("tv","top1","holdout_rmse","holdout_area_rmse"):
            if abs(start[k]-expected["metrics"][k])>2e-5:raise ValueError(("V108_PRIOR_REPLAY",actor,k,start[k],expected["metrics"][k]))
        del probe,codes;torch.cuda.empty_cache()
        eligible=torch.where(d["mass"]>0)[0].cpu();rng=torch.Generator().manual_seed(108)
        schedule=[eligible[torch.randperm(len(eligible),generator=rng)[:min(query,len(eligible))]].to(device) for _ in range(steps)]
        ar=dict(vertices=d["n"],joints=d["j"],source_replay_rmse=d["source_rmse"],starting_checkpoint_sha256=digest(cpath),
            starting_metrics=start,arms={})
        result["actors"][actor]=ar
        for name in ARMS:
            ad=out/actor/name;ad.mkdir(parents=True,exist_ok=True);started=time.monotonic()
            torch.manual_seed(108)
            m=RSSvNextSkinCoupler(cfg).to(device);m.load_state_dict(initial,strict=True);m.requires_grad_(False)
            for mod in (m.codec.vertex_encode,m.codec.joint_encode,m.codec.latent_head,m.spatial_decoder):mod.requires_grad_(True)
            head=None if name=="CONTINUE_BASE" else NativeJointSupportFieldV1(d["h"].shape[-1],d["jh"].shape[-1],code_width).to(device)
            if name=="PIVOT_PRIOR":
                head.requires_grad_(False);head.pivot_gain.requires_grad_(True)
            ps=[p for p in m.parameters() if p.requires_grad]+([] if head is None else [p for p in head.parameters() if p.requires_grad])
            opt=torch.optim.AdamW(ps,lr=1e-3,weight_decay=.01)
            def snapshot(step,score):
                return dict(model=cpu_state(m),support_field=None if head is None else cpu_state(head),
                    optimizer=opt.state_dict(),step=step,metrics=score,arm=name)
            history=[]
            with native_execution_v1("compact"):
                score,_=evaluate(m,d,head,name)
                if abs(score["tv"]-start["tv"])>2e-5:raise ValueError("V108_MATCHED_START_DRIFT")
                best=score["tv"];history.append(dict(step=0,**score));save_pt(ad/"BEST.pt",snapshot(0,score))
                for step,rows in enumerate(schedule,1):
                    m.train()
                    if head is not None:head.train()
                    opt.zero_grad(set_to_none=True)
                    codes,_,commit,_=encode(m,d,True,False)
                    p,s=decode(m,d,rows,codes,head,name)
                    area=d["mass"][rows];area=area/area.sum();target=d["skin"][rows]
                    sk=native_material_skin_loss_v1(p,hard_skin(p,True),target,area)
                    sl=support_field_loss_v1(s,target,area) if name=="GEOMETRY_GATE_SUP" else p.new_zeros(())
                    loss=sk+.05*commit+sl
                    if not bool(torch.isfinite(loss)):raise RuntimeError("V108_NONFINITE_LOSS")
                    loss.backward()
                    if not all(bool(torch.isfinite(v.grad).all()) for v in ps if v.grad is not None):raise RuntimeError("V108_NONFINITE_GRAD")
                    opt.step()
                    row=dict(step=step,loss=float(loss.detach()),skin_loss=float(sk.detach()),support_loss=float(sl.detach()),commitment=float(commit.detach()))
                    if step%32==0 or step==steps:
                        score,p=evaluate(m,d,head,name);row.update(score)
                        if score["tv"]<best:best=score["tv"];save_pt(ad/"BEST.pt",snapshot(step,score))
                        print(actor,name,step,"TV",score["tv"],"holdout",score["holdout_rmse"],"leakage",score["outside_true_support_mass"],flush=True)
                    history.append(row);write_json(ad/"HISTORY.json",history)
                save_pt(ad/"LATEST.pt",snapshot(steps,score))
                ck=torch.load(ad/"BEST.pt",map_location="cpu",weights_only=True);m.load_state_dict(ck["model"],strict=True)
                if head is not None:head.load_state_dict(ck["support_field"],strict=True)
                final,p=evaluate(m,d,head,name,ablate=True)
                if abs(final["tv"]-ck["metrics"]["tv"])>2e-5:raise RuntimeError("V108_BEST_REPLAY_DRIFT")
                atlas(d,p,ad/"ATLAS.png");state=pose_atlas(d,p,ad/"POSE_ATLAS.png")
                detail=detailed(d,p);write_json(ad/"DISTRIBUTION.json",detail)
                np.savez_compressed(ad/"SKIN.npz",source=d["skin"].cpu().numpy(),predicted=hard_skin(p,False).cpu().numpy(),dense=p.cpu().numpy(),groups=d["groups"].cpu().numpy())
                ar["arms"][name]=dict(best_step=ck["step"],metrics=final,distribution=detail,rendered_holdout_state_index=state,elapsed_sec=time.monotonic()-started)
                write_json(out/"RESULTS.json",result)
            del m,head,opt,ps,ck,p,codes,s,loss,sk,sl,mod
            torch.cuda.empty_cache()
        del d,initial,schedule
        torch.cuda.empty_cache()
    write_json(out/"STATUS.json",dict(status="PASS_V108_RUN_ONLY",training_admission=False,results_sha256=sha(out/"RESULTS.json")))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("inputs","previous","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--steps",type=int,default=192);p.add_argument("--query",type=int,default=512)
    a=p.parse_args()
    try:run(a.inputs,a.previous,a.out,a.steps,a.query)
    except BaseException as e:
        a.out.mkdir(parents=True,exist_ok=True)
        write_json(a.out/"STATUS.json",dict(status="HOLD_V108",error=repr(e),training_admission=False))
        raise
