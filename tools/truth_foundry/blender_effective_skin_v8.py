"""Blender single-armature indexed LBS source candidate, not teacher admission.

The extractor supplies original vertex groups and independently evaluated
Blender world vertices for at least two distinct states. No topology-changing
modifier, envelope, dual quaternion, morph or masked armature is admitted.
The raw group coefficients remain exact; the effective deform palette
weights are source-engine normalized only where independently replayed.
"""
from __future__ import annotations
from hashlib import sha256
import numpy as np
from scipy.sparse import coo_matrix

def _need(ok,why):
    if not ok:raise ValueError("FACTORY_BLEND_SOURCE_"+why)

def _pin(a):
    a=np.ascontiguousarray(a)
    return sha256(str(a.dtype).encode()+repr(a.shape).encode()+a.tobytes()).hexdigest()

def _matrix(a):
    a=np.asarray(a,np.float64)
    _need(a.shape[-2:]==(4,4) and np.isfinite(a).all()
          and np.allclose(a[...,3,:],[0,0,0,1],atol=1e-8,rtol=0)
          and np.all(abs(np.linalg.det(a[...,:3,:3]))>1e-12),"AFFINE_DOMAIN")
    return a

def _xyz(m,x):
    return x@m[:3,:3].T+m[:3,3]

def effective_blender_skin_v8(*,rest_report,rest_arrays,pose_report,pose_arrays,
        mesh_key,armature_key,tolerance=2e-5):
    _need(0<tolerance<=2e-5,"TOLERANCE_DOMAIN")
    def objects(r):
        _need(r.get("numeric_extraction_complete") is True and r.get("teacher_admission") is False,"EXTRACTION_DOMAIN")
        by={x["key"]:x for x in r["objects"]}
        _need(len(by)==len(r["objects"]) and mesh_key in by and armature_key in by,"OBJECT_ADDRESS")
        return by[mesh_key],by[armature_key]
    m,a=objects(rest_report);mp,ap=objects(pose_report)
    _need(rest_report.get("state_kind")=="REST_POSE" or "REST" in rest_report.get("state_kind",""),"REST_STATE_REQUIRED")
    _need(m["type"]==mp["type"]=="MESH" and a["type"]==ap["type"]=="ARMATURE"
          and m["name"]==mp["name"] and a["name"]==ap["name"]
          and m["vertex_groups"]==mp["vertex_groups"] and a["bones"]==ap["bones"]
          and m["modifiers"]==mp["modifiers"] and not m["shape_keys"] and not mp["shape_keys"],
          "SOURCE_STRUCTURE_DRIFT")
    mods=m["modifiers"]
    _need(len(mods)==1,"MODIFIER_STACK_HOLD")
    mod=mods[0]
    _need(mod["type"]=="ARMATURE" and mod["object"]==a["name"] and mod["use_vertex_groups"]
          and not mod["use_bone_envelopes"] and not mod["use_deform_preserve_volume"]
          and not mod["vertex_group"] and not mod["invert_vertex_group"],"ARMATURE_MODE_HOLD")
    def arr(k):return np.asarray(rest_arrays[mesh_key+"_"+k])
    x=arr("local_xyz");f=arr("triangles");poly=arr("triangle_polygon");loops=arr("triangle_loops")
    ip=arr("weight_indptr");ig=arr("weight_group");raw=arr("weight_values")
    n=len(x);groups=m["vertex_groups"];bones=a["bones"];names=[b["name"] for b in bones]
    _need(n>0 and x.shape==(n,3) and np.isfinite(x).all() and f.ndim==2 and f.shape[1]==3
          and f.dtype.kind in "iu" and np.all((f>=0)&(f<n)) and poly.shape==(len(f),)
          and loops.shape==f.shape and len(set(names))==len(names) and len(set(groups))==len(groups)
          and ip.shape==(n+1,) and ip.dtype.kind in "iu" and ip[0]==0 and ip[-1]==len(raw)
          and np.all(np.diff(ip)>=0) and ig.shape==raw.shape and ig.dtype.kind in "iu"
          and np.all((ig>=0)&(ig<len(groups))) and np.isfinite(raw).all() and np.all(raw>=0),"ARRAY_DOMAIN")
    for k in ("local_xyz","triangles","triangle_polygon","triangle_loops","weight_indptr","weight_group","weight_values"):
        _need(np.array_equal(arr(k),pose_arrays[mesh_key+"_"+k]),"SOURCE_ARRAY_DRIFT")
    lookup={b["name"]:i for i,b in enumerate(bones) if b["deform"]}
    mapped=np.asarray([lookup.get(groups[g],-1) for g in ig],np.int64)
    rows=np.repeat(np.arange(n),np.diff(ip));valid=(mapped>=0)&(raw>0)
    w=coo_matrix((raw[valid],(rows[valid],mapped[valid])),shape=(n,len(bones))).tocsr()
    w.sum_duplicates();w.sort_indices()
    sums=np.asarray(w.sum(1)).ravel();_need(np.all(sums>0),"UNSUPPORTED_VERTEX_HOLD")
    r=np.repeat(np.arange(n),np.diff(w.indptr));effective=w.data/sums[r]
    b=_matrix([v["rest_matrix"] for v in bones]);inv=np.linalg.inv(b)
    def replay(m,a,arrays):
        aw=_matrix(a["matrix_world"]);mw=_matrix(m["matrix_world"])
        p={v["name"]:v["matrix"] for v in a["pose_bones"]}
        _need(set(p)==set(names) and len(a["pose_bones"])==len(names),"POSE_PALETTE_DRIFT")
        pose=_matrix([p[k] for k in names]);act=aw[None]@pose@inv@np.linalg.inv(aw)[None]@mw[None]
        q=np.einsum("nij,nj->ni",act[w.indices,:3,:3],x[r])+act[w.indices,:3,3]
        pred=np.zeros((n,3),np.float64);np.add.at(pred,r,q*effective[:,None])
        unnormalized=np.zeros_like(pred);np.add.at(unnormalized,r,q*w.data[:,None])
        y=np.asarray(arrays[mesh_key+"_evaluated_world_xyz"],np.float64)
        _need(y.shape==x.shape and np.isfinite(y).all() and np.array_equal(f,arrays[mesh_key+"_evaluated_triangles"]),"EVALUATED_ADDRESS_HOLD")
        err=np.linalg.norm(pred-y,axis=1)
        _need(float(err.max())<=tolerance,"EFFECTIVE_LBS_REPLAY_HOLD")
        return y,dict(max_l2=float(err.max()),rms_l2=float(np.sqrt(np.mean(err**2))),
            raw_deform_lbs_max_l2=float(np.max(np.linalg.norm(unnormalized-y,axis=1))),evaluated_xyz_sha256=_pin(y))
    y0,r0=replay(m,a,rest_arrays);y1,r1=replay(mp,ap,pose_arrays)
    displacement=float(np.max(np.linalg.norm(y0-y1,axis=1)))
    _need(displacement>10*tolerance,"DISTINCT_DEFORMATION_EVIDENCE_REQUIRED")
    out=dict(raw_group_indptr=ip.copy(),raw_group_indices=ig.copy(),raw_group_weights=raw.copy(),
        effective_indptr=w.indptr.astype(np.int64),effective_joint_indices=w.indices.astype(np.int64),
        effective_weights=effective,raw_deform_sums=sums,bind_local_xyz=x.copy(),faces=f.copy(),
        source_polygon_ids=poly.copy(),source_loop_ids=loops.copy())
    return dict(schema="BUSTED.BlenderEffectiveSkinCandidate.v8",arrays=out,
        array_sha256={k:_pin(v) for k,v in out.items()},bone_names=names,group_names=groups,
        policy="BLENDER_LINEAR_ARMATURE_DEFORM_GROUP_NORMALIZATION_V8",
        rest_replay=r0,pose_replay=r1,measured_pose_displacement=displacement,
        ignored_nondeform_positive_entries=int(((mapped<0)&(raw>0)).sum()),
        source_rights_qualified=False,independent_pose_review_required=True,teacher_admission=False)
