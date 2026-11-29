"""Measure native affine-vs-rigid pose replay without inventing rig operators.

Nonuniform bind matrices alone do not prove that posed LBS requires affine
motion. Distinguish per-influence bind-point disagreement from non-rigid
relative joint motion. This court reports numeric evidence only, not release.
"""
from pathlib import Path
import json
import numpy as np
from .native_teacher_replay_v3 import sha,load,need
from .native_scope_frame_review_v1 import display_frame_candidate_v1


def compare_rigid_bind_replay_v1(*,source_xyz,rest_xyz,weights,joint_indices,
        inverse_bind,bind_world,posed_world,expected_posed,max_pairs=2_000_000):
    x,b,w,ji,ib,W,P,gt=map(np.asarray,(source_xyz,rest_xyz,weights,joint_indices,
        inverse_bind,bind_world,posed_world,expected_posed))
    n=len(x);j=len(W)
    need(x.shape==b.shape==(n,3) and n>0 and w.ndim==2 and w.shape[0]==n
        and w.shape==ji.shape and ji.dtype.kind in "iu" and ji.min()>=0 and ji.max()<j
        and ib.shape==W.shape==(j,4,4) and P.ndim==4 and P.shape[1:]==W.shape
        and len(P)>0 and gt.shape==(len(P),n,3)
        and all(np.isfinite(a).all() for a in (x,b,w,ib,W,P,gt))
        and all(np.allclose(a[...,3,:],[0,0,0,1],atol=1e-7,rtol=0) for a in (ib,W,P))
        and (w>=0).all() and np.allclose(w.sum(1),1,atol=1e-6,rtol=0)
        and type(max_pairs) is int and max_pairs>=1
        and len(P)*n*w.shape[1]<=max_pairs,"RIGID_BIND_REPLAY_DOMAIN_OR_BUDGET_HOLD")
    x,b,w,ib,W,P,gt=[np.asarray(a,np.float64) for a in (x,b,w,ib,W,P,gt)]
    xh=np.c_[x,np.ones(n)];bh=np.c_[b,np.ones(n)]
    used=np.unique(ji[w>0])
    need((np.linalg.det(W[:,:3,:3])>1e-18).all(),"RIGID_BIND_SINGULAR_REST_HOLD")
    rel=P@np.linalg.inv(W)
    u,s,vh=np.linalg.svd(rel[...,:3,:3]);R=u@vh
    need((np.linalg.det(R[:,used])>0).all(),"RIGID_BIND_REFLECTION_HOLD")
    rigid=rel.copy()
    rigid[...,:3,:3]=R
    # Preserve each native joint's pivot position at both times.
    rigid[...,:3,3]=P[...,:3,3]-np.einsum("tpij,pj->tpi",R,W[:,:3,3])
    native_bind=np.einsum("vkij,vj->vki",(W@ib)[ji],xh)
    exact=np.einsum("tvkij,vj->tvki",(P@ib)[:,ji],xh)
    exact=(exact[...,:3]*w[None,:,:,None]).sum(2)
    per_influence_rigid=np.einsum("tvkij,vkj->tvki",rigid[:,ji],native_bind)
    per_influence_rigid=(per_influence_rigid[...,:3]*w[None,:,:,None]).sum(2)
    common_affine=np.einsum("tvkij,vj->tvki",rel[:,ji],bh)
    common_affine=(common_affine[...,:3]*w[None,:,:,None]).sum(2)
    common_rigid=np.einsum("tvkij,vj->tvki",rigid[:,ji],bh)
    common_rigid=(common_rigid[...,:3]*w[None,:,:,None]).sum(2)
    def norm(a):return np.linalg.norm(a,axis=-1)
    return dict(native_replay_abs_error=np.abs(exact-gt).reshape(-1),
        bind_point_deviation=norm(native_bind[...,:3]-b[:,None])[w>0],
        relative_singular_deviation=np.max(np.abs(s[:,used]-1),axis=-1).reshape(-1),
        per_influence_rigid_error=norm(per_influence_rigid-exact).reshape(-1),
        common_affine_error=norm(common_affine-gt).reshape(-1),
        common_rigid_error=norm(common_rigid-gt).reshape(-1))


def review_native_pose_blocks_v1(actor,*,clip_paths,max_pairs=2_000_000):
    """Hash-bound source clip subset; no morph/rigid-primitive approximations."""
    root=Path(actor).resolve()
    r=json.loads((root/"RECEIPT.json").read_text())
    need(r["teacher_admission"] is False and r["model_batch_bound"] is False,
         "RIGID_BIND_NATIVE_RECEIPT")
    names=("NATIVE_GEOMETRY.npz","NATIVE_SKIN.npz","CAMERAS.json","ADDRESS_TABLE.json")
    def checked(name):
        p=(root/name).resolve()
        need(p.is_relative_to(root) and p.is_file() and sha(p)==r["files"].get(name),
             "RIGID_BIND_HASH_DRIFT:"+name)
        return p
    g,s=load(checked(names[0])),load(checked(names[1]))
    cameras=json.loads(checked(names[2]).read_text())
    addresses=json.loads(checked(names[3]).read_text())
    v,f=g["vertices_reference_yup"],g["triangles"]
    selected=np.isin(g["native_face_ids"],g["selected_face_ids"])
    C=np.asarray(display_frame_candidate_v1(v,f[selected],cameras)["canonical_from_reference_yup"])
    T=C@g["source_to_reference"]
    W=T@g["world_gltf"]
    b=v@C[:3,:3].T+C[:3,3]
    lookup={int(n):i for i,n in enumerate(g["native_node_ids"])}
    seen=np.zeros(len(v),bool)
    prepared=[]
    for a in addresses:
        pre=a["prefix"]
        need(a.get("skin") not in (None,-1),"RIGID_BIND_UNSKINNED_PRIMITIVE_HOLD")
        need(s[pre+"_morph_position_deltas"].shape[0]==0,"RIGID_BIND_MORPH_HOLD")
        start,count=a["vertex_start"],a["vertex_count"];ix=slice(start,start+count)
        need(start>=0 and count>0 and start+count<=len(v) and not seen[ix].any(),"RIGID_BIND_PRIMITIVE_COVERAGE")
        seen[ix]=True
        rows=np.asarray([lookup[int(n)] for n in s[pre+"_palette_native_nodes"]])
        prepared.append((pre,ix,rows))
    need(seen.all() and bool(clip_paths) and len(set(clip_paths))==len(clip_paths),"RIGID_BIND_COVERAGE")
    metrics={};frames=0;clip_hashes={}
    for name in clip_paths:
        need(name.startswith("clips/") and name.endswith(".npz"),"RIGID_BIND_CLIP_PATH")
        p=checked(name);clip_hashes[name]=sha(p);z=load(p)
        P=T@z["world_gltf"]
        gt=z["posed_vertices_reference"].astype(np.float64)@C[:3,:3].T+C[:3,3]
        need(P.shape==(len(gt),len(W),4,4) and gt.shape==(len(P),len(v),3),"RIGID_BIND_CLIP_DOMAIN")
        frames+=len(P)
        for pre,ix,rows in prepared:
            out=compare_rigid_bind_replay_v1(source_xyz=s[pre+"_source_position"],
                rest_xyz=b[ix],weights=s[pre+"_weight_normalized"],
                joint_indices=s[pre+"_joint_skin_local"],inverse_bind=s[pre+"_inverse_bind_gltf"],
                bind_world=W[rows],posed_world=P[:,rows],expected_posed=gt[:,ix],max_pairs=max_pairs)
            for k,a in out.items():metrics.setdefault(k,[]).append(a)
    summary={}
    for k,blocks in metrics.items():
        a=np.concatenate(blocks)
        summary[k]=dict(count=len(a),p50=float(np.quantile(a,.5)),p95=float(np.quantile(a,.95)),
            p99=float(np.quantile(a,.99)),max=float(a.max()))
    return dict(schema="BUSTED.NativeRigidBindPoseReview.v1",native_receipt_sha256=sha(root/"RECEIPT.json"),
        clip_sha256=clip_hashes,frames=frames,vertices=len(v),metrics=summary,
        native_affine_preserved=True,rigid_program_admitted=False,teacher_admission=False,
        model_batch_bound=False)
