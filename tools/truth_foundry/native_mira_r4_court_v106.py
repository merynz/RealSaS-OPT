"""V106 diagnostic extension of V105 using existing MIRA owners.
No production policy change. Four independent actor fits with identical
initialization/schedules per comparison. Dense factors must be extracted
from pinned historical owner, not synthetic or target-derived features.
"""
import argparse,copy,hashlib,json,math,time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from models.axis.rig_program_model_v6 import AXISSequenceV6,RigProgramEventV6 as E,RigTokenKindV6 as K
from models.rss_vnext.native_capacity_profile_v8 import make_busted_native_capacity_config_v8
from models.rss_vnext.unified_character_model import RSSvNextSkinCoupler
from models.rss_vnext.mira_sparse_source_fsq_v1 import sparse_source_fsq_latents_v1,sparse_source_influence_fsq_latents_v1
from models.rss_vnext.native_material_training_v1 import native_material_skin_loss_v1
from models.rss_vnext.hierarchical_skin_field_v1 import axis_joint_group_ids_v1
from models.rss_vnext.skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
from models.rss_vnext.humanoid_reciprocal_skin_v1 import surface_bone_geodesic_for_policy_v1
from models.rss_vnext.animation_ready_mesh import _normals_indexed
from models.rss_vnext.sparse_skin_support_v1 import sparse_skin_support_v1
from models.rss_vnext.native_execution_v1 import native_execution_v1

import csv
from tools.truth_foundry.native_mira_r4_court_v1 import (
    PINS as SMALL_PINS, sha, write_json, save_pt, cpu_state, encode, decode,
    hard_skin, metrics, evaluate, gradients, atlas,
)
DENSE_STRUCT={
    "Valkyra":("542e75e7a54ea7323d37edb10018eeb1da66920a6fa6f60ad63a2e51186942fe","SK365"),
    "Hatssut":("9707a495c57c504c9dbfd104a752ecb87db8e71769b5c57cafd4afffe7aaacbf","SK204"),
}
SOURCE_CKPT="c2ab632689cccbb96d9928b13c6688133c3026f8a78b07a949ed4eb5ded53e92"
REVIEW_PIN="df886cae9f8651bcdb7a6d3ef659a9537bf1e8d4b4d1dbbfd6ed5153bcbc24fc"
ARMS=(
    ("INFLUENCE_BASE",True,False,"base"),
    ("INFLUENCE_CARDINALITY",True,False,"cardinality"),
    ("INFLUENCE_LBS",True,False,"pose"),
    ("GLOBAL_BASE",False,False,"base"),
    ("INFLUENCE_V97_GROUPED",True,True,"base"),
)
def load_actor(root,name,device,cfg,pins):
    fp=root/(name+"_FACTORS.npz");sp=root/(name+"_STRUCTURE.json")
    a,b,actor=pins[name]
    if sha(fp)!=a or sha(sp)!=b:raise ValueError("V105_SOURCE_PIN:"+name)
    z=np.load(fp,allow_pickle=False);s=json.loads(sp.read_text())
    if s["actor"]!=actor or s["owner_parity"] is not True or s["executable_authority"] is not False:
        raise ValueError("V105_STRUCTURE_PIN")
    t=lambda k,dtype=torch.float32:torch.as_tensor(z[k].copy(),device=device,dtype=dtype)
    parents=tuple(int(x) for x in z["parents"]);j=len(parents);n=len(z["skin_source"])
    paths=tuple(tuple(p) for p in s["native_paths"]);parts=tuple(s["part_by_chain"])
    if (len(parts)!=len(paths) or sorted(s["native_order"])!=list(range(j))
        or Counter((p,i) for i,p in enumerate(parents) if p>=0)!=
           Counter((a,b) for p in paths for a,b in zip(p,p[1:]))):
        raise ValueError("V105_STRUCTURE_GRAPH_DRIFT")
    # Existing parser is the sole group map owner. Only reviewed V97 model
    # PROPOSALS enter; no source PART IDs or source group count in the decoder.
    order=tuple(s["native_order"])
    inverse={v:i for i,v in enumerate(order)}
    causal=tuple(-1 if parents[v]<0 else inverse[parents[v]] for v in order)
    if any(p>=i or p< -1 for i,p in enumerate(causal)):
        raise ValueError("V106_V97_ORDER_NOT_CAUSAL")
    local=tuple(tuple(inverse[v] for v in path) for path in paths)
    seq=AXISSequenceV6.from_events([E(K.JOINT,pointer_a=p) for p in causal]+
        [E(K.CHAIN,pointer_a=p[0],pointer_b=p[-1],pointer_c=c) for p,c in zip(local,parts)],device=device)
    from models.rss_vnext.axis_mechanical_part_graph_v1 import decode_axis_mechanical_part_graph_v1
    parsed=decode_axis_mechanical_part_graph_v1(seq)
    if parsed.chain_paths!=local or parsed.part_by_chain!=parts:
        raise ValueError("V106_GROUP_PATH_DRIFT")
    groups=axis_joint_group_ids_v1(seq)[torch.tensor(order,device=device).argsort()]
    faces=t("faces",torch.long)
    ref=int(z["reference_index"]);states=list(z["state_ids"])
    hold=[ref]+[states.index(x) for x in z["holdout_ids"]]
    fit=[states.index(x) for x in z["fit_ids"]]
    if not fit or set(hold)&set(fit):raise ValueError("V105_SPLIT_DRIFT")
    truth=t("reference_holdout_truth",torch.float64)
    xyz=truth[:1].float()
    h=t("vertex_context");jh=t("joint_hidden")
    skin=t("skin_source");bind=t("bind_xyz_source",torch.float64)
    worlds=t("world_source",torch.float64);ib=t("inverse_bind_source",torch.float64)
    offset=t("origin_source",torch.float64)
    if h.shape!=(1,n,cfg.iris.local_feature_dim) or jh.shape!=(1,j,cfg.control_hidden_dim):
        raise ValueError("V105_FEATURE_WIDTH")
    if not torch.allclose(skin.sum(-1),torch.ones(n,device=device),atol=1e-6,rtol=0):
        raise ValueError("V105_SOURCE_SKIN")
    homogeneous=torch.cat((bind,torch.ones_like(bind[:,:1])),dim=-1)
    matrices=worlds@ib[None]
    def replay(w,ids):
        return torch.einsum("vj,sjkl,vl->svk",w.double(),matrices[ids],homogeneous)[...,:3]+offset
    residual=replay(skin,hold)-truth
    rmse=float(residual.square().mean().sqrt())
    if rmse>1e-6:raise ValueError("V105_SOURCE_REPLAY")
    normals=_normals_indexed(xyz,faces)
    mass=tessa_vertex_surface_mass_v1(xyz,faces)[0]
    feat=torch.cat((h,xyz),dim=-1)
    pivots=(worlds[ref,:,:3,3]+offset).float()
    geo,comp=surface_bone_geodesic_for_policy_v1(policy=cfg.surface_geodesic_policy,
        vertex_xyz=xyz[0],faces=faces,joint_xyz=pivots,joint_parents=parents,
        return_component_ids=True,allow_forest=True)
    k=int((skin>0).sum(-1).max())
    weights,indices=skin.topk(k,dim=-1)
    return dict(n=n,j=j,h=h,jh=jh,xyz=xyz,faces=faces,skin=skin,mass=mass,feat=feat,
        parents=parents,pivots=pivots,groups=groups,geo=geo,comp=comp,normals=normals,
        indices=indices[None],weights=weights[None],matrices=matrices,homogeneous=homogeneous,
        offset=offset,hold=hold,fit=fit,truth=truth,replay=replay,source_rmse=rmse,order=order)

def read_pins(root):
    manifest=json.loads((root/"DENSE_EXTRACTION.json").read_text())
    if manifest.get("checkpoint_sha256")!=SOURCE_CKPT or manifest.get("repository_commit")!="92d46d39d8bb60fe12fc5a907931172300af3d8a":
        raise ValueError("V106_HISTORICAL_OWNER_PIN")
    pins=dict(SMALL_PINS)
    for name,(sp,actor) in DENSE_STRUCT.items():
        row=manifest["actors"][name]
        if row["actor"]!=actor or row["source_verified"] is not True or not 0<=row["source_replay_rmse"]<=1e-6:
            raise ValueError("V106_DENSE_FACTOR_PROVENANCE")
        checks=row["checkpoint_checks"]
        keys={"reference_prediction","bind_prediction","skin_prediction","reference_replay","reference_joints_prediction"}
        if set(checks)!=keys or any(not math.isfinite(v) or v<0 for v in checks.values()) or row["checkpoint_max_abs"]!=max(checks.values()):
            raise ValueError("V106_HISTORICAL_CHECKS_INVALID")
        if row["checkpoint_max_abs"]>5e-4:
            # The failed historical skin output is NOT a V106 input. Admit
            # only a repeated, source-verified frozen carrier for this
            # isolated fresh MIRA fit. Never label historical replay PASS.
            # Restrict to the exact failed SK204 witness, not a generic
            # relaxation of the checkpoint or product admission gates.
            audit=row.get("carrier_repeat_checks",{})
            if (name!="Hatssut" or actor!="SK204"
                or row.get("historical_eval_sha256")!="a25cebd6380899a771b1a718d9f032ab08289a78863c03c9422d890662170675"
                or manifest.get("recovery_policy")!="V106_1_FROZEN_CARRIER_ONLY"
                or manifest.get("historical_skin_replay_admission") is not False
                or row.get("historical_skin_replay_parity") is not False
                or row.get("factor_scope")!="FROZEN_CARRIER_ONLY_HISTORICAL_SKIN_HOLD"
                or row.get("same_mode_repeated") is not True
                or row.get("old_skin_used_as_input") is not False
                or row.get("source_identity_exact") is not True
                or row.get("checkpoint_state_unchanged") is not True
                or any(checks[k]>5e-4 for k in ("reference_prediction","bind_prediction","reference_joints_prediction"))
                or set(audit)!={"vertex_context","joint_hidden"}
                or any(not math.isfinite(v) or not 0<=v<=5e-5 for v in audit.values())):
                raise ValueError("V106_DENSE_FACTOR_PROVENANCE")
        elif row.get("historical_skin_replay_parity",True) is not True:
            raise ValueError("V106_PARITY_RECEIPT_CONTRADICTION")
        pins[name]=(row["factor_sha256"],sp,actor)
    return pins,manifest

def decorate(d,root,actor):
    # Source labels are evaluation-only; never condition the decoder.
    ledger=root/"V85_REVIEW_LEDGER.csv"
    if sha(ledger)!=REVIEW_PIN:raise ValueError("V106_REVIEW_PIN")
    rows=[r for r in csv.DictReader(ledger.open()) if r["actor"]==actor]
    if len(rows)!=d["j"] or sorted(int(r["projected_joint"]) for r in rows)!=list(range(d["j"])):
        raise ValueError("V106_REVIEW_ADDRESS")
    if any(int(r["parent"])!=d["parents"][int(r["projected_joint"])] for r in rows):
        raise ValueError("V106_REVIEW_PARENT_DRIFT")
    d["review_parts"]={}
    for r in rows:
        k=int(r["declared_part_candidate"])
        if k>=0:
            name=f"part_{k}"
            d["review_parts"].setdefault(name,[]).append(int(r["projected_joint"]))
        if r["morphology_candidate"].lower()=="wing":
            d["review_parts"].setdefault("reviewed_wing",[]).append(int(r["projected_joint"]))
    d["cardinality"]=(d["skin"]>0).sum(-1)
    d["cardinality_mass"]={int(k):float(d["mass"][d["cardinality"]==k].sum()) for k in d["cardinality"].unique()}
    d["diag2"]=float((d["xyz"][0].amax(0)-d["xyz"][0].amin(0)).square().sum())
    if not d["diag2"]>0:raise ValueError("V106_GEOMETRY_SCALE")

def objective(d,rows,p,mode,step):
    mass=d["mass"][rows];mass=mass/mass.sum()
    area=mass
    if mode=="cardinality":
        # Half original quadrature, half equal total source cardinality
        # strata mass. Only training loss sees source cardinality.
        counts=d["cardinality"][rows]
        bal=mass.clone()
        for k,v in d["cardinality_mass"].items():
            if v>0:bal=torch.where(counts==k,mass/v,bal)
        bal=bal/bal.sum()
        area=.5*(mass+bal)
    hard=hard_skin(p,True)
    sk=native_material_skin_loss_v1(p,hard,d["skin"][rows],area)
    pose=p.new_zeros(())
    if mode=="pose":
        state=d["fit"][(step-1)%len(d["fit"])]
        q=torch.einsum("jkl,vl->jvk",d["matrices"][state].float(),d["homogeneous"][rows].float())[...,:3]
        delta=torch.einsum("vj,jvc->vc",hard-d["skin"][rows],q)
        pose=(mass*delta.square().sum(-1)).sum()/d["diag2"]
    return sk,pose

@torch.no_grad()
def detailed(d,p):
    h=hard_skin(p,False);t=d["skin"];a=d["mass"];tv=(h-t).abs().sum(-1)*.5
    q={"cardinality":{},"reviewed_parts":{},"native_joints":[]}
    for k in d["cardinality_mass"]:
        mask=d["cardinality"]==k;w=a*mask;total=w.sum()
        if float(total)>0:q["cardinality"][str(k)]={"vertices":int(mask.sum()),"area":float(total),"area_tv":float(w@tv/total)}
    err=d["replay"](h,d["hold"])-d["truth"]
    per_vertex=err[1:].square().mean((0,2))
    for key,js in d["review_parts"].items():
        src=t[:,js].sum(-1);pred=h[:,js].sum(-1);w=a*src;total=w.sum()
        q["reviewed_parts"][key]={"joints":js,"source_influence_mass":float(total),
          "predicted_influence_mass":float(a@pred),"mass_l1":float(a@(src-pred).abs()),
          "conditional_skin_tv":None if float(total)==0 else float(w@tv/total),
          "holdout_rmse":None if float(total)==0 else float((w.double()@per_vertex/total).sqrt())}
    for j in range(d["j"]):
        src=t[:,j];pred=h[:,j];support=(src>0).float()
        q["native_joints"].append({"joint":j,"source_support_area":float(a@support),
         "source_mass":float(a@src),"predicted_mass":float(a@pred),
         "mass_l1":float(a@(src-pred).abs()),"outside_true_support_mass":float(a@(pred*(1-support)))})
    return q

@torch.no_grad()
def pose_atlas(d,p,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    h=hard_skin(p,False)
    src=d["truth"].cpu().numpy()
    pred=d["replay"](h,d["hold"]).cpu().numpy()
    f=d["faces"].cpu().numpy()
    k=1+int(np.argmax(((src[1:]-src[0])**2).mean(axis=(1,2))))
    fig,axs=plt.subplots(2,2,figsize=(10,10),constrained_layout=True)
    for r,(i,j,dep) in enumerate(((0,1,2),(2,1,0))):
        lo=src[k][:,[i,j]].min(0);hi=src[k][:,[i,j]].max(0);pad=.08*max(hi-lo)
        lo-=pad;hi+=pad
        for ax,xyz,title in zip(axs[r],(src[k],pred[k]),("Source holdout","Learned skin holdout")):
            tri=xyz[f];order=np.argsort(tri[:,:,dep].mean(1))
            ax.add_collection(PolyCollection(tri[order][:,:,[i,j]],facecolors="#a9b7c5",edgecolors="#5c6d7a",linewidths=.08))
            ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect("equal");ax.axis("off");ax.set_title(title)
    fig.savefig(path,dpi=130);plt.close(fig)
    return d["hold"][k]

def run(root,out,steps=192,query=512):
    if not torch.cuda.is_available():raise RuntimeError("V106_REQUIRES_GPU")
    if not 96<=steps<=384 or not 128<=query<=1024:raise ValueError("V106_BUDGET")
    pins,manifest=read_pins(root)
    cfg=make_busted_native_capacity_config_v8(native_graph_readout_policy="FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1")
    device=torch.device("cuda");torch.manual_seed(105)
    initial=cpu_state(RSSvNextSkinCoupler(cfg))
    out.mkdir(parents=True,exist_ok=True)
    result=dict(schema="BUSTED.NativeMIRAR4Court.v106",source_pins=pins,source_extraction=manifest,
        steps=steps,query=query,source_geometry_and_historical_carrier_fixed=True,
        heldout_actor_generalization=False,source_skin_decoder_mask=False,
        training_admission=False,teacher_admission=False,actors={})
    write_json(out/"STATUS.json",dict(status="RUNNING",training_admission=False))
    for actor in ("Valkyra","Hatssut","Knight","Asuka"):
        d=load_actor(root,actor,device,cfg,pins);decorate(d,root,pins[actor][2])
        eligible=torch.where(d["mass"]>0)[0].cpu()
        rng=torch.Generator().manual_seed(105)
        schedule=[eligible[torch.randperm(len(eligible),generator=rng)[:min(query,len(eligible))]].to(device) for _ in range(steps)]
        ar=dict(source_replay_rmse=d["source_rmse"],vertices=d["n"],joints=d["j"],
            native_order=d["order"],predicted_v97_groups=d["groups"].tolist(),arms={})
        result["actors"][actor]=ar
        for name,influence,grouped,mode in (ARMS if actor in DENSE_STRUCT else ARMS[:3]):
            ad=out/actor/name;ad.mkdir(parents=True,exist_ok=True)
            m=RSSvNextSkinCoupler(cfg).to(device);m.load_state_dict(initial,strict=True)
            m.requires_grad_(False)
            mods=[m.codec.vertex_encode,m.codec.joint_encode,m.codec.latent_head,m.spatial_decoder]
            if grouped:mods.extend((m.skeleton_context,m.hierarchical_skin))
            for mod in mods:mod.requires_grad_(True)
            ps=[p for p in m.parameters() if p.requires_grad]
            opt=torch.optim.AdamW(ps,lr=1e-3,weight_decay=.01)
            history=[];best=float("inf");started=time.monotonic()
            with native_execution_v1("compact"):
                score,_=evaluate(m,d,influence,False,grouped)
                history.append(dict(step=0,**score));best=score["tv"]
                save_pt(ad/"BEST.pt",dict(model=cpu_state(m),optimizer=opt.state_dict(),step=0,metrics=score,arm=name))
                for step,rows in enumerate(schedule,1):
                    m.train();opt.zero_grad(set_to_none=True)
                    codes,ids,commit,_=encode(m,d,influence,False)
                    p=decode(m,d,rows,codes,grouped)
                    sk,pose=objective(d,rows,p,mode,step)
                    loss=sk+.05*commit+pose
                    if not bool(torch.isfinite(loss)):raise RuntimeError("V106_NONFINITE_LOSS")
                    audit=gradients(m,d,rows,p,sk,step) if step in (1,96,steps) else None
                    loss.backward()
                    if not all(bool(torch.isfinite(v.grad).all()) for v in ps if v.grad is not None):
                        raise RuntimeError("V106_NONFINITE_GRAD")
                    opt.step()
                    row=dict(step=step,loss=float(loss.detach()),skin_loss=float(sk.detach()),pose_loss=float(pose.detach()),commitment=float(commit.detach()))
                    if audit is not None:row["gradient_audit"]=audit
                    if step%32==0 or step==steps:
                        score,p=evaluate(m,d,influence,False,grouped,ablate=step==steps);row.update(score)
                        ck=dict(model=cpu_state(m),optimizer=opt.state_dict(),step=step,metrics=score,arm=name)
                        save_pt(ad/"LATEST.pt",ck)
                        if score["tv"]<best:best=score["tv"];save_pt(ad/"BEST.pt",ck)
                        print(actor,name,step,"TV",score["tv"],"holdout",score["holdout_rmse"],flush=True)
                    history.append(row);write_json(ad/"HISTORY.json",history)
                ck=torch.load(ad/"BEST.pt",map_location="cpu",weights_only=True)
                m.load_state_dict(ck["model"],strict=True)
                final,p=evaluate(m,d,influence,False,grouped,ablate=True)
                if abs(final["tv"]-ck["metrics"]["tv"])>2e-5:raise RuntimeError("V106_BEST_REPLAY_DRIFT")
                atlas(d,p,ad/"ATLAS.png")
                pose_state=pose_atlas(d,p,ad/"POSE_ATLAS.png")
                detail=detailed(d,p);write_json(ad/"DISTRIBUTION.json",detail)
                np.savez_compressed(ad/"SKIN.npz",source=d["skin"].cpu().numpy(),predicted=hard_skin(p,False).cpu().numpy(),
                    dense=p.cpu().numpy(),groups=d["groups"].cpu().numpy())
                ar["arms"][name]=dict(best_step=ck["step"],metrics=final,distribution=detail,
                    rendered_holdout_state_index=pose_state,elapsed_sec=time.monotonic()-started)
                write_json(out/"RESULTS.json",result)
            del m,opt,ps,mods,ck,p
            torch.cuda.empty_cache()
        del d,schedule
        torch.cuda.empty_cache()
    write_json(out/"STATUS.json",dict(status="PASS_V106_RUN_ONLY",training_admission=False,results_sha256=sha(out/"RESULTS.json")))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--inputs",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=192);p.add_argument("--query",type=int,default=512)
    a=p.parse_args()
    try:run(a.inputs,a.out,a.steps,a.query)
    except BaseException as e:
        a.out.mkdir(parents=True,exist_ok=True)
        write_json(a.out/"STATUS.json",dict(status="HOLD_V106",error=repr(e),training_admission=False))
        raise
