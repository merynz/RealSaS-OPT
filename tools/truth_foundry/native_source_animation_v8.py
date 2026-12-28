"""F10 glTF source animation -> existing native authored-pose candidate.

Source TRS keyframes are evaluated in their native hierarchy, in seconds.
No retargeting, canonical pose substitution, skin transfer, or admission.
Independent world and posed XYZ evidence is still required by the binder.
"""
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from .native_source_scene_v8 import (
    SCHEMA, SourceGLTF, _checked_accessor, _local, _need, _sha,
    pinned_native_gltf_snapshot_v8,
)
from .native_reference_render_plan_v1 import array_digest_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json


def _sample(keys, values, t, interpolation, rotation):
    # glTF holds the first/last value outside an individual sampler range.
    i = int(np.searchsorted(keys, t, side="right")) - 1
    cubic = interpolation == "CUBICSPLINE"
    v = values[:, 1] if cubic else values
    if i < 0 or i == len(keys)-1 or interpolation == "STEP":
        out = v[max(0, i)].copy()
    else:
        dt = keys[i+1]-keys[i]
        u = (t-keys[i])/dt
        if cubic:
            out = ((2*u**3-3*u**2+1)*v[i] + (u**3-2*u**2+u)*dt*values[i,2]
                   + (-2*u**3+3*u**2)*v[i+1] + (u**3-u**2)*dt*values[i+1,0])
        elif rotation:
            out = Slerp([0., 1.], Rotation.from_quat(v[i:i+2]))([u]).as_quat()[0]
        else:
            out = (1-u)*v[i]+u*v[i+1]
    if rotation:
        norm = np.linalg.norm(out)
        _need(np.isfinite(norm) and norm>1e-12, "ANIMATION_QUATERNION_HOLD")
        out /= norm
    _need(np.isfinite(out).all(), "ANIMATION_NONFINITE")
    return out


def validated_native_trs_tracks_v8(g, clip, nodes, times, *, max_key_rows=1_000_000, enforce_trs_hull=True):
    """Exact old source-TRS channel/range checks, no source authority."""
    n=len(nodes)
    _need(not clip.get("extensions") and (clip.get("channels") or enforce_trs_hull is False), "ANIMATION_CLIP_HOLD")
    tracks={}; rows=0; lo=float("inf"); hi=-float("inf")
    for ch in clip["channels"]:
        target=ch["target"]; k=target.get("node"); kind=target.get("path")
        _need(not ch.get("extensions") and not target.get("extensions")
              and type(k) is int and 0<=k<n and kind in ("translation","rotation","scale")
              and "matrix" not in nodes[k] and (k,kind) not in tracks, "ANIMATION_CHANNEL_HOLD")
        sid=ch["sampler"]
        _need(type(sid) is int and 0<=sid<len(clip["samplers"]), "ANIMATION_SAMPLER_ADDRESS")
        s=clip["samplers"][sid]; interp=s.get("interpolation","LINEAR")
        _need(not s.get("extensions") and interp in ("LINEAR","STEP","CUBICSPLINE"),
              "ANIMATION_INTERPOLATION_HOLD")
        keys=_checked_accessor(g,s["input"],max_key_rows)
        width=4 if kind=="rotation" else 3
        values=_checked_accessor(g,s["output"],max_key_rows)
        _need(keys.dtype==np.float32 and keys.shape[1]==1 and values.dtype==np.float32
              and values.shape==(len(keys)*(3 if interp=="CUBICSPLINE" else 1),width),
              "ANIMATION_ACCESSOR_DOMAIN")
        rows+=len(keys)+len(values)
        _need(rows<=max_key_rows, "ANIMATION_KEY_BUDGET")
        keys=keys[:,0].astype(np.float64); values=values.astype(np.float64)
        _need(keys[0]>=0 and np.all(np.diff(keys)>0), "ANIMATION_KEY_ORDER")
        if interp=="CUBICSPLINE": values=values.reshape(len(keys),3,width)
        if kind=="rotation":
            q=values[:,1] if interp=="CUBICSPLINE" else values
            _need(np.all(abs(np.linalg.norm(q,axis=1)-1)<1e-5), "ANIMATION_KEY_QUATERNION")
        tracks[k,kind]=(keys,values,interp)
        lo=min(lo,float(keys[0])); hi=max(hi,float(keys[-1]))
    if enforce_trs_hull:
        _need(times[0]>=lo and times[-1]<=hi, "ANIMATION_CLIP_TIME_HOLD")
    return tracks


def evaluate_native_gltf_animation_v8(source, *, raw_candidate, clip_index, times,
        max_bytes=512*1024**2, max_key_rows=1_000_000, max_matrix_values=8_000_000):
    """Return exact source node-world and palette action candidates (FP64)."""
    ident=raw_candidate["identity"]; a=raw_candidate["arrays"]
    _need(ident.get("schema")==SCHEMA and raw_candidate["candidate_sha256"]==digest_json(ident)
          and ident["arrays"]=={k:array_digest_v1(v) for k,v in a.items()}
          and raw_candidate.get("teacher_admission") is False, "ANIMATION_RAW_PARENT_DRIFT")
    times=np.asarray(times)
    _need(times.ndim==1 and 1<=len(times)<=4096 and times.dtype.kind in "fiu"
          and np.isfinite(times).all() and np.all(times>=0) and np.all(np.diff(times.astype(np.float64))>0)
          and type(max_key_rows) is int and 1<=max_key_rows<=1_000_000
          and type(max_matrix_values) is int and 1<=max_matrix_values<=8_000_000,
          "ANIMATION_TIME_OR_BUDGET")
    times=times.astype(np.float64)
    with pinned_native_gltf_snapshot_v8(source,source_sha256=ident["source_asset_sha256"],
            dependencies=ident["dependencies"],max_bytes=max_bytes) as (p,d):
        g=SourceGLTF(p); nodes=d["nodes"]; n=len(nodes)
        parent=[g.parents.get(i,-1) for i in range(n)]
        original_local=a.get("original_source_local",a["source_local"])
        _need(not d.get("extensionsRequired") and 0<n<=16384
              and all(-1<=k<n for k in parent)
              and np.array_equal(parent,a["parent_ids"])
              and np.array_equal(np.stack([_local(row) for row in nodes]),original_local),
              "ANIMATION_SOURCE_SCENE_DRIFT")
        pal=a["palette_node_ids"]; j=len(pal)
        _need(len(times)*(n+j)*16<=max_matrix_values, "ANIMATION_MATRIX_BUDGET")
        # Resolve the same full forest, including non-palette ancestors.
        children=[[] for _ in nodes]; order=[]
        for k,v in enumerate(parent):
            if v==-1: order.append(k)
            else: children[v].append(k)
        for k in order: order.extend(children[k])
        _need(len(order)==n, "ANIMATION_PARENT_CYCLE")
        clips=d.get("animations",[])
        _need(type(clip_index) is int and 0<=clip_index<len(clips), "ANIMATION_CLIP_ADDRESS")
        clip=clips[clip_index]
        tracks=validated_native_trs_tracks_v8(g, clip, nodes, times, max_key_rows=max_key_rows)
        worlds=np.empty((len(times),n,4,4),np.float64)
        for i,t in enumerate(times):
            local=original_local.copy()
            changed={}
            for (k,kind),(keys,values,interp) in tracks.items():
                if k not in changed: changed[k]=deepcopy(nodes[k])
                changed[k][kind]=_sample(keys,values,t,interp,kind=="rotation").tolist()
            for k,row in changed.items(): local[k]=_local(row)
            for k in order:
                worlds[i,k]=local[k] if parent[k]==-1 else worlds[i,parent[k]]@local[k]
        if "reference_coordinate_gauge" in ident:
            from .native_source_gauge_v8 import transport_original_world_v8
            worlds=transport_original_world_v8(raw_candidate,worlds)
        actions=worlds[:,pal]@a["inverse_bind"][None]
    _need(np.isfinite(worlds).all() and np.isfinite(actions).all(), "ANIMATION_WORLD_NONFINITE")
    base=dict(schema="BUSTED.NativeSourceAnimationCandidate.v8",
        raw_source_candidate_sha256=raw_candidate["candidate_sha256"],clip_index=clip_index,
        clip_sha256=digest_json(clip),times_seconds=times.tolist(),
        pose_scope="NATIVE_GLTF_TRS_AFFINE_SOURCE_ACTION_NOT_RIGID_FK_QUALIFICATION",
        world_sha256=array_digest_v1(worlds),action_sha256=array_digest_v1(actions))
    return dict(identity=base,candidate_sha256=digest_json(base),world=worlds,actions=actions,
                teacher_admission=False)


def prepare_gltf_authored_pose_candidate_v8(source, *, raw_candidate, teacher, axis_nodes,
        clip_index, times, independent_world, independent_xyz, known,
        independent_evaluator_sha256, max_work=128_000_000):
    """Bind source clip/time to the existing F10 loss-only teacher candidate."""
    import torch
    from .native_factory_conditional_v8 import prepare_authored_pose_candidate_v8
    from .native_mechanical_teacher_binding_v1 import verify_native_skin_palette_v1
    measured=evaluate_native_gltf_animation_v8(source,raw_candidate=raw_candidate,
        clip_index=clip_index,times=times)
    a=raw_candidate["arrays"]; w=teacher.source_face_witness
    pal=a["palette_node_ids"].tolist(); axis=list(axis_nodes)
    iw,ix,k=map(np.asarray,(independent_world,independent_xyz,known))
    p=len(measured["world"]); n=len(a["bind_vertices"])
    _need(_sha(independent_evaluator_sha256) and len(axis)==len(pal) and set(axis)==set(pal)
          and teacher.native_skin_joint_order_sha256==digest_json(axis)
          and w.source_asset_sha256==raw_candidate["identity"]["source_asset_sha256"]
          and np.array_equal(w.vertices.detach().cpu().numpy(),a["bind_vertices"])
          and np.array_equal(w.faces.detach().cpu().numpy(),a["faces"])
          and iw.shape==measured["world"].shape and iw.dtype.kind=="f" and np.isfinite(iw).all()
          and np.max(abs(iw-measured["world"]))<=2e-5
          and ix.shape==(p,n,3) and ix.dtype.kind=="f" and np.isfinite(ix).all()
          and k.shape==(p,n) and k.dtype==np.bool_ and k.any(1).all(),
          "ANIMATION_INDEPENDENT_WORLD_OR_ADDRESS_HOLD")
    dev=w.vertices.device
    verify_native_skin_palette_v1(source_palette=pal,axis_nodes=axis,
        indptr=torch.from_numpy(a["indptr"]).to(dev),columns=torch.from_numpy(a["columns"]).to(dev),
        weights=torch.from_numpy(a["weights"].astype(np.float32)).to(dev),native_skin=teacher.native_skin)
    m=measured["actions"][:,[pal.index(v) for v in axis]]
    pose_ids=tuple(digest_json(dict(animation=measured["candidate_sha256"],index=i,
                                  time=measured["identity"]["times_seconds"][i])) for i in range(p))
    # Keep FP64 source actions/independent observations. The existing model
    # loss performs its explicit FP32 calculation and the F10 replay checks
    # the actual teacher skin against these independently evaluated points.
    result=prepare_authored_pose_candidate_v8(teacher=teacher,
        matrices=torch.from_numpy(m).to(dev),posed_xyz=torch.from_numpy(ix.copy()).to(dev),
        vertex_mask=torch.from_numpy(k.copy()).to(dev),native_joint_order_sha256=digest_json(axis),
        source_pose_ids=pose_ids,independent_evaluator_sha256=independent_evaluator_sha256,max_work=max_work)
    result["identity"].update(source_animation_candidate_sha256=measured["candidate_sha256"],
        independent_world_sha256=array_digest_v1(iw),clip_index=clip_index,
        times_seconds=measured["identity"]["times_seconds"])
    result["candidate_sha256"]=digest_json(result["identity"])
    return result
