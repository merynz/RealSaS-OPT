"""V105 isolated real actor MIRA R4 capacity court (GPU, no product admission).

Same historical carrier rows and native address order, exact source geometry,
source graph, source skin encoder supervision, existing full-width codec and
decoder owners. Frozen H/AXIS features are from the failed R1b checkpoint;
success is not a claim about a newly generated carrier. Pose holdout is
evaluation only. No optimizer state/checkpoint from the old fit is altered.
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

PINS={
 "Knight":("82f7c3c3abb93302eb00c78028a84e5e03d8cb475b5e2c0eac3ccc3f84b3b9c4","961ec09e4d1b1f07c056f719b2e4714909afbb9204ee857c0b200dfdddfc02eb","48bf215c0588fbe9a34b"),
 "Asuka":("793169aaa19ed9f7ee31887898b6c52dec856f4b6b96300c35539ccbeac4cb14","bcf5a6f052a5196ef3bd67a91267f26f7c6ac0bc073110987888eaada1998439","SKH20261122-016"),
}
ARMS=(
 ("HARD_GLOBAL_LR3E4",False,False,False,3e-4),
 ("HARD_GLOBAL_LR1E3",False,False,False,1e-3),
 ("CONTINUOUS_GLOBAL_LR1E3",False,True,False,1e-3),
 ("HARD_INFLUENCE_LR1E3",True,False,False,1e-3),
 ("HARD_INFLUENCE_V97_GROUPED_LR1E3",True,False,True,1e-3),
)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write_json(p,o):
    q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(o,indent=2,allow_nan=False)+"\n");q.replace(p)
def save_pt(p,o):
    q=p.with_suffix(p.suffix+".tmp");torch.save(o,q);q.replace(p)
def cpu_state(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

def load_actor(root,name,device,cfg):
    fp=root/(name+"_FACTORS.npz");sp=root/(name+"_STRUCTURE.json")
    a,b,actor=PINS[name]
    if sha(fp)!=a or sha(sp)!=b:raise ValueError("V105_SOURCE_PIN:"+name)
    z=np.load(fp,allow_pickle=False);s=json.loads(sp.read_text())
    if s["actor"]!=actor or s["owner_parity"] is not True or s["executable_authority"] is not False:
        raise ValueError("V105_STRUCTURE_PIN")
    t=lambda k,dtype=torch.float32:torch.as_tensor(z[k].copy(),device=device,dtype=dtype)
    parents=tuple(int(x) for x in z["parents"]);j=len(parents);n=len(z["skin_source"])
    paths=tuple(tuple(p) for p in s["native_paths"]);parts=tuple(s["part_by_chain"])
    if (len(parts)!=len(paths) or s["native_order"]!=list(range(j))
        or Counter((p,i) for i,p in enumerate(parents) if p>=0)!=
           Counter((a,b) for p in paths for a,b in zip(p,p[1:]))):
        raise ValueError("V105_STRUCTURE_GRAPH_DRIFT")
    # Existing parser is the sole group map owner. Only reviewed V97 model
    # PROPOSALS enter; no source PART IDs or source group count in the decoder.
    seq=AXISSequenceV6.from_events([E(K.JOINT,pointer_a=p) for p in parents]+
        [E(K.CHAIN,pointer_a=p[0],pointer_b=p[-1],pointer_c=c) for p,c in zip(paths,parts)],device=device)
    groups=axis_joint_group_ids_v1(seq)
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
        offset=offset,hold=hold,fit=fit,truth=truth,replay=replay,source_rmse=rmse)

def encode(m,d,influence,continuous):
    f=sparse_source_influence_fsq_latents_v1 if influence else sparse_source_fsq_latents_v1
    z=f(m.codec,d["indices"],d["weights"],d["feat"],d["jh"],surface_vertex_mass=d["mass"][None])
    hard,ids,q=m.codec.quantizer(z)
    codes=z.tanh() if continuous else hard
    commitment=F.mse_loss(z.tanh(),q.detach())
    return codes,ids,commitment,z

def decode(m,d,rows,codes,grouped,*,full=False):
    valid=torch.ones((1,d["j"]),device=codes.device,dtype=torch.bool)
    logits=m.spatial_decoder(d["h"][:,rows],d["xyz"][:,rows],d["jh"],codes,valid,
        vertex_normals=d["normals"][:,rows],return_weights=False).unnormalized_logits[0]
    if not grouped:return logits.softmax(-1)
    if full:
        return m._skin_group_weights_v1(joint_logits=logits,vertex_features=d["feat"][0],
            joint_features=d["jh"][0],joint_group_ids=d["groups"],vertex_xyz=d["xyz"][0],
            faces=d["faces"],joint_xyz=d["pivots"],joint_parents=d["parents"])
    # Bounded training query subset. Geometry geodesic/connected components
    # are computed on the whole source surface once, then indexed. Global
    # reciprocal context is sampled in this fit; full owner replay evaluates.
    jh=m.skeleton_context(d["jh"],d["parents"],d["groups"])[0]
    return m.hierarchical_skin(joint_logits=logits,vertex_features=d["feat"][0,rows],
        joint_features=jh,joint_group_ids=d["groups"],bone_geodesic=d["geo"][rows],
        vertex_component_ids=d["comp"][rows],vertex_mass=d["mass"][rows])

def hard_skin(p,training):
    return sparse_skin_support_v1(p,max_influences=12,straight_through=training)

@torch.no_grad()
def metrics(d,p,ids):
    target=d["skin"];w=d["mass"];hard=hard_skin(p,False)
    tv=(hard-target).abs().sum(-1)*.5
    dense_tv=(p-target).abs().sum(-1)*.5
    ent=-(hard*hard.clamp_min(1e-30).log()).sum(-1)
    support=(target>0)
    recall=((hard>0)&support).sum(-1)/support.sum(-1)
    err=d["replay"](hard,d["hold"])-d["truth"]
    top=hard.argmax(-1)==target.argmax(-1)
    return dict(tv=float(w@tv),dense_tv=float(w@dense_tv),
        top1=float(w@top.float()),top1_count=float(top.float().mean()),
        effective_support=float(w@ent.exp()),source_effective_support=float(w@(-(target*target.clamp_min(1e-30).log()).sum(-1)).exp()),
        true_mass_in_support=float(w@((hard>0)*target).sum(-1)),support_recall=float(w@recall),
        ref_rmse=float(err[0].square().mean().sqrt()),holdout_rmse=float(err[1:].square().mean().sqrt()),
        holdout_area_rmse=float((err[1:].square().mean(-1)*w).sum(-1).mean().sqrt()),
        unique_ids=int(ids.unique().numel()),unique_joint_code_tuples=int(ids[0].unique(dim=0).shape[0]))

@torch.no_grad()
def evaluate(m,d,influence,continuous,grouped,ablate=False):
    m.eval()
    rows=torch.arange(d["n"],device=d["h"].device)
    codes,ids,_,z=encode(m,d,influence,continuous)
    p=decode(m,d,rows,codes,grouped,full=True);out=metrics(d,p,ids)
    if ablate:
        for name,alt in (("roll",codes.roll(1,dims=1)),("identical",codes[:,:1].expand_as(codes)),
                         ("zero",torch.zeros_like(codes)),("hard",m.codec.quantizer(z)[0]),("continuous",z.tanh())):
            q=decode(m,d,rows,alt,grouped,full=True)
            out["code_"+name]=dict(change_tv=float(d["mass"]@((q-p).abs().sum(-1)*.5)),
                target_tv=float(d["mass"]@((hard_skin(q,False)-d["skin"]).abs().sum(-1)*.5)))
    return out,p.detach()

def gradients(m,d,rows,p,skin_loss,step):
    # Separate loss-side source matrix consequence; no holdout commands in fit.
    state=d["fit"][step%len(d["fit"])]
    q=torch.einsum("jkl,vl->jvk",d["matrices"][state].float(),d["homogeneous"][rows].float())[...,:3]
    y=torch.einsum("vj,jvc->vc",hard_skin(p,True),q)
    truth=torch.einsum("vj,jvc->vc",d["skin"][rows],q)
    a=d["mass"][rows];a=a/a.sum()
    pose=(a*(y-truth).square().sum(-1)).sum()
    ps=(m.codec.latent_head.weight,m.spatial_decoder.pair_score[-1].weight)
    gs=torch.autograd.grad(skin_loss,ps,retain_graph=True,allow_unused=True)
    gp=torch.autograd.grad(pose,ps,retain_graph=True,allow_unused=True)
    result={}
    for name,x,z in zip(("latent_head","pair_score"),gs,gp):
        if x is None or z is None:result[name]={"skin_norm":None if x is None else float(x.norm()),"pose_norm":None if z is None else float(z.norm()),"cosine":None}
        else:result[name]=dict(skin_norm=float(x.norm()),pose_norm=float(z.norm()),
            cosine=float(F.cosine_similarity(x.flatten(),z.flatten(),dim=0)))
    return result

def atlas(d,p,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x=d["xyz"][0].cpu().numpy();target=d["skin"];hard=hard_skin(p,False)
    a=target.argmax(-1).cpu().numpy();b=hard.argmax(-1).cpu().numpy()
    tv=((target-hard).abs().sum(-1)*.5).cpu().numpy()
    fig,axs=plt.subplots(2,3,figsize=(12,8),constrained_layout=True)
    cmap=plt.get_cmap("turbo",d["j"])
    for r,(i,k) in enumerate(((0,1),(2,1))):
        for ax,c,title in zip(axs[r],(a,b,tv),("Source top-1","Learned top-1","Vertex TV")):
            ax.scatter(x[:,i],x[:,k],s=2,c=c,cmap="magma" if title=="Vertex TV" else cmap,
                vmin=0,vmax=1 if title=="Vertex TV" else d["j"]-1)
            ax.set_aspect("equal");ax.set_title(title);ax.axis("off")
    fig.savefig(path,dpi=140);plt.close(fig)

def run(root,out,steps=96,query=512):
    if not torch.cuda.is_available():raise RuntimeError("V105_REQUIRES_GPU")
    if not 32<=steps<=192 or not 128<=query<=1024:raise ValueError("V105_BUDGET")
    cfg=make_busted_native_capacity_config_v8(native_graph_readout_policy="FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1")
    device=torch.device("cuda");torch.manual_seed(105)
    initial=cpu_state(RSSvNextSkinCoupler(cfg))
    out.mkdir(parents=True,exist_ok=True)
    result=dict(schema="BUSTED.NativeMIRAR4Court.v1",source_pins=PINS,steps=steps,query=query,
        source_geometry_and_historical_carrier_fixed=True,heldout_actor_generalization=False,
        source_skin_decoder_mask=False,teacher_admission=False,training_admission=False,actors={})
    write_json(out/"STATUS.json",dict(status="RUNNING",training_admission=False))
    for actor in PINS:
        d=load_actor(root,actor,device,cfg)
        eligible=torch.where(d["mass"]>0)[0].cpu()
        rng=torch.Generator().manual_seed(105)
        schedule=[eligible[torch.randperm(len(eligible),generator=rng)[:min(query,len(eligible))]].to(device) for _ in range(steps)]
        ar=dict(source_replay_rmse=d["source_rmse"],vertices=d["n"],joints=d["j"],
                predicted_v97_groups=d["groups"].tolist(),arms={})
        result["actors"][actor]=ar
        for name,influence,continuous,grouped,lr in ARMS:
            ad=out/actor/name;ad.mkdir(parents=True,exist_ok=True)
            m=RSSvNextSkinCoupler(cfg).to(device);m.load_state_dict(initial,strict=True)
            m.requires_grad_(False)
            mods=[m.codec.vertex_encode,m.codec.joint_encode,m.codec.latent_head,m.spatial_decoder]
            if grouped:mods.extend((m.skeleton_context,m.hierarchical_skin))
            for mod in mods:mod.requires_grad_(True)
            ps=[p for p in m.parameters() if p.requires_grad]
            opt=torch.optim.AdamW(ps,lr=lr,weight_decay=.01)
            history=[];best=None;started=time.monotonic()
            with native_execution_v1("compact"):
                score,_=evaluate(m,d,influence,continuous,grouped)
                history.append(dict(step=0,**score))
                # Checkpoint at step zero and after each completed evaluation.
                save_pt(ad/"BEST.pt",dict(model=cpu_state(m),optimizer=opt.state_dict(),step=0,metrics=score,arm=name))
                best=score["tv"]
                for step,rows in enumerate(schedule,1):
                    m.train();opt.zero_grad(set_to_none=True)
                    codes,ids,commit,_=encode(m,d,influence,continuous)
                    p=decode(m,d,rows,codes,grouped)
                    mass=d["mass"][rows];mass=mass/mass.sum()
                    sk=native_material_skin_loss_v1(p,hard_skin(p,True),d["skin"][rows],mass)
                    loss=sk if continuous else sk+.05*commit
                    if not bool(torch.isfinite(loss)):raise RuntimeError("V105_NONFINITE_LOSS")
                    audit=gradients(m,d,rows,p,sk,step) if step in (1,steps) else None
                    before=m.codec.latent_head.weight.detach().clone()
                    loss.backward()
                    if not all(bool(torch.isfinite(p.grad).all()) for p in ps if p.grad is not None):
                        raise RuntimeError("V105_NONFINITE_GRAD")
                    opt.step()
                    row=dict(step=step,loss=float(loss.detach()),skin_loss=float(sk.detach()),commitment=float(commit.detach()),
                         latent_relative_update=float((m.codec.latent_head.weight.detach()-before).norm()/before.norm().clamp_min(1e-12)))
                    if audit is not None:row["gradient_audit"]=audit
                    if step%32==0 or step==steps:
                        score,p=evaluate(m,d,influence,continuous,grouped,ablate=step==steps);row.update(score)
                        ck=dict(model=cpu_state(m),optimizer=opt.state_dict(),step=step,metrics=score,arm=name)
                        save_pt(ad/"LATEST.pt",ck)
                        if score["tv"]<best:best=score["tv"];save_pt(ad/"BEST.pt",ck)
                        print(actor,name,step,"TV",score["tv"],"top1",score["top1"],"holdout",score["holdout_rmse"],flush=True)
                    history.append(row);write_json(ad/"HISTORY.json",history)
                ck=torch.load(ad/"BEST.pt",map_location="cpu",weights_only=True)
                m.load_state_dict(ck["model"],strict=True)
                final,p=evaluate(m,d,influence,continuous,grouped,ablate=True)
                if abs(final["tv"]-ck["metrics"]["tv"])>2e-5:raise RuntimeError("V105_BEST_REPLAY_DRIFT")
                atlas(d,p,ad/"ATLAS.png")
                np.savez_compressed(ad/"SKIN.npz",source=d["skin"].cpu().numpy(),predicted=hard_skin(p,False).cpu().numpy(),
                    dense=p.cpu().numpy(),groups=d["groups"].cpu().numpy())
                ar["arms"][name]=dict(best_step=ck["step"],metrics=final,elapsed_sec=time.monotonic()-started)
                write_json(out/"RESULTS.json",result)
            del m,opt,ps,mods,ck,p
            torch.cuda.empty_cache()
    write_json(out/"STATUS.json",dict(status="PASS_V105_RUN_ONLY",training_admission=False))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--inputs",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=96);p.add_argument("--query",type=int,default=512)
    a=p.parse_args()
    try:run(a.inputs,a.out,a.steps,a.query)
    except Exception as e:
        a.out.mkdir(parents=True,exist_ok=True)
        write_json(a.out/"STATUS.json",dict(status="HOLD_V105",error=repr(e),training_admission=False))
        raise
