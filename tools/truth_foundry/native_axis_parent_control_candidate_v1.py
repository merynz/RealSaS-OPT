"""Typed native parent-control candidates from pinned FRAME/motion evidence.

Keeps reference-chart geometric frame and parent-local control frame
separate. The old near-conformal gate is NOT relaxed for its SO(3)
interpretation. No legal DOF or teacher admission.
"""
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_local_trs_pose_v1 import native_local_trs_worlds_v1
from models.rss_vnext.native_parent_control_v1 import (
    native_parent_rotation_control_v1,parent_rotation_delta_v1,parent_delta_in_chart_v1)
from .native_reference_render_plan_v1 import array_digest_v1
from .native_trs_supervision_candidate_v1 import _replay
from .native_trs_record_v1 import _FIELDS
from .native_axis_frame_motion_candidate_v1 import SCHEMA,HINGE_ROLES,FRAME_MIN_BEND_SINE,FRAME_MAX_LINE_ANGLE_DEG,FRAME_MIN_LINE_CONCENTRATION


def _need(ok,reason):
    if not ok:raise ValueError("NATIVE_AXIS_PARENT_CONTROL_"+reason)


def _unit(x):
    n=np.linalg.norm(x)
    _need(np.isfinite(n) and n>1e-10,"BASIS")
    return x/n


def prepare_native_axis_parent_control_candidate_v1(binder,arrays,frame_identity,frame_arrays,*,
        expected_binder_sha256,expected_frame_motion_sha256):
    _need(digest_json(binder)==expected_binder_sha256==frame_identity["binder_sha256"]
        and digest_json(frame_identity)==expected_frame_motion_sha256
        and frame_identity["schema"]==SCHEMA
        and all(frame_identity[k] is False for k in ("axis_frame_teacher_qualified","legal_dof_qualified",
            "teacher_admission","training_admission"))
        and binder["teacher_admission"] is False
        and binder["sampled_replay_within_existing_reference_tolerance"] is True,"LINEAGE")
    z={k:np.asarray(v) for k,v in arrays.items()};f={k:np.asarray(v) for k,v in frame_arrays.items()}
    _need(set(z)==set(binder["arrays"])==_FIELDS
        and all(array_digest_v1(v)==binder["arrays"][k] for k,v in z.items())
        and set(f)==set(frame_identity["array_sha256"])
        and all(array_digest_v1(v)==frame_identity["array_sha256"][k] for k,v in f.items()),"ARRAY_PIN")
    parents=tuple(z["parents"].tolist());j=len(parents);n=len(binder["state_ids"]);ri=binder.get("reference_state_index",0)
    _need(list(parents)==binder["source_graph"]["axis_parents"]
        and z["node_ids"].tolist()==binder["source_graph"]["axis_nodes"]
        and binder["state_ids"][ri]==frame_identity["reference_state_id"]
        and frame_identity["action_count"]==j and frame_identity["state_count"]==n,"STATE")
    tensors={k:torch.from_numpy(z[k].copy()) for k in ("translation","rotation6d","logscale")}
    with torch.no_grad():
        w=native_local_trs_worlds_v1(parents,**tensors)
    W=w.numpy();X=W[ri,:,:3,3]+z["output_origin_offset"]
    _need(np.allclose(X,f["reference_joint_xyz"],atol=1e-10,rtol=0),"REFERENCE_DRIFT")
    mask=np.zeros(j,bool);local=np.zeros((j,6),np.float64);chart=np.zeros_like(local)
    parent_linear=np.zeros((j,3,3),np.float64);line=np.zeros((j,3),np.float64)
    prior_mask=f["anatomical_hinge_frame_candidate_mask"]
    ids=f["role_ids"];roles={int(role):k for k,role in enumerate(ids) if role>=0}
    rows=[];ridx=np.repeat(np.arange(len(z["bind_vertices"])),np.diff(z["indptr"]))
    base=_replay(z["bind_vertices"],ridx,z["columns"],z["weights"],W[ri]@z["inverse_bind"],z["output_origin_offset"])
    _need(np.max(np.linalg.norm(base-z["reference_xyz"],axis=-1))<=2e-5,"REFERENCE_LBS")
    for h,(proximal,role,distal) in zip(frame_identity["hinge_rows"],HINGE_ROLES):
        k=h.get("action")
        # Only the already corroborated rows and the explicit affine hold
        # class. Other failed evidence remains partial, no threshold tuning.
        affine_only=(k is not None and h.get("parent_condition",0)>1.0001
            and h["parent_condition"]<=1e8 and h.get("axis_to_plane_deg") is not None
            and h["axis_to_plane_deg"]<=FRAME_MAX_LINE_ANGLE_DEG
            and h.get("bend_sine",0)>=FRAME_MIN_BEND_SINE
            and h.get("distinct_excursion_count",0)>=2
            and h["spectrum"][0]>=FRAME_MIN_LINE_CONCENTRATION)
        if k is None or not (prior_mask[k] or affine_only):
            rows.append(dict(role=h["role"],status="RETAIN_PARTIAL_OR_WITHHELD"));continue
        _need(roles.get(role)==k and proximal in roles and distal in roles
            and parents[k]==roles[proximal] and parents[roles[distal]]==k
            and h["intermediate_action_count"]==0 and f["reference_bend_normal_known"][k],"LANDMARK_ADDRESS")
        a=roles[proximal];c=roles[distal];pa=parents[k];A=W[ri,pa,:3,:3]
        _need(np.linalg.det(A)>0 and np.linalg.cond(A)<=1e8,"PARENT_DOMAIN")
        u=_unit(np.linalg.solve(A,X[k]-X[a]));v=_unit(np.linalg.solve(A,X[c]-X[k]))
        normal=_unit(np.cross(u,v))
        _need(np.allclose(normal,f["reference_bend_normal_parent"][k],atol=1e-10,rtol=0),"BEND_NORMAL_DRIFT")
        local[k]=np.r_[normal,u]
        y=_unit(X[k]-X[a]);x=_unit(np.linalg.solve(A.T,normal));x=_unit(x-y*(x@y))
        chart[k]=np.r_[x,y];parent_linear[k]=A;line[k]=_unit(A@normal);mask[k]=True
        _need(not prior_mask[k] or np.allclose(chart[k],f["anatomical_hinge_frame_6d"][k],atol=1e-10,rtol=0),"OLD_FRAME_DRIFT")
        desc=[]
        for q in range(j):
            p=q
            while p>=0 and p!=k:p=parents[p]
            if p==k:desc.append(q)
        outside=np.setdiff1d(np.arange(j),desc)
        fk_err=skin_err=unaffected=0.
        # Signed trials are computational interventions, not authored
        # controls or measured physical limits. All retained states for FK.
        for degrees in (-10.,10.):
            axis=torch.from_numpy(normal.copy()).expand(n,3)
            theta=torch.full((n,),np.deg2rad(degrees),dtype=torch.float64)
            with torch.no_grad():
                out=native_parent_rotation_control_v1(parents,**tensors,action=k,axis_parent=axis,radians=theta)
                D=parent_rotation_delta_v1(axis,theta)
                C=parent_delta_in_chart_v1(w[:,pa,:3,:3],D).numpy()
            wn=out["worlds"].numpy()
            _need(np.array_equal(out["rotation6d"].numpy()[:,outside],z["rotation6d"][:,outside]),"UNRELATED_ROTATION_DRIFT")
            T=np.broadcast_to(np.eye(4),(n,4,4)).copy();T[:,:3,:3]=C
            pivot=W[:,k,:3,3];T[:,:3,3]=pivot-np.einsum("nij,nj->ni",C,pivot)
            fk_err=max(fk_err,float(np.max(abs(wn[:,desc]-T[:,None]@W[:,desc]))))
            unaffected=max(unaffected,float(np.max(abs(wn[:,outside]-W[:,outside]))))
            # Independently transform only descendant influence contributions,
            # never the whole blended vertex. Exact same native CSR addresses.
            bm=W[ri]@z["inverse_bind"];nm=wn[ri]@z["inverse_bind"]
            actual=_replay(z["bind_vertices"],ridx,z["columns"],z["weights"],nm,z["output_origin_offset"])
            pred=base.copy();sel=np.isin(z["columns"],desc)
            r=ridx[sel];col=z["columns"][sel];m=bm[col]
            q=np.einsum("nij,nj->ni",m[:,:3,:3],z["bind_vertices"][r])+m[:,:3,3]
            shift=(q-pivot[ri])@C[ri].T+pivot[ri]-q
            np.add.at(pred,r,shift*z["weights"][sel,None])
            skin_err=max(skin_err,float(np.max(np.linalg.norm(pred-actual,axis=-1))))
        _need(fk_err<=2e-8 and skin_err<=2e-8 and unaffected<=1e-10,"CONTROL_REPLAY")
        rows.append(dict(role=h["role"],action=k,status="PARENT_CONTROL_CANDIDATE",
            prior_frame_candidate=bool(prior_mask[k]),affine_only_recovery=bool(affine_only),
            parent_condition=float(np.linalg.cond(A)),axis_plane_separation_deg=float(np.rad2deg(np.arccos(np.clip(line[k]@x,-1,1)))),
            descendant_count=len(desc),fk_max_abs=fk_err,lbs_max_l2=skin_err,unaffected_max_abs=unaffected))
    _need(np.all(mask[prior_mask]),"PRIOR_FRAME_LOST")
    payload=dict(parent_control_frame_6d=local,reference_chart_geometric_frame_6d=chart,
        reference_parent_linear=parent_linear,reference_chart_axis_direction=line,control_candidate_mask=mask)
    identity=dict(schema="BUSTED.NativeAxisParentControlCandidate.v1",binder_sha256=expected_binder_sha256,
        frame_motion_sha256=expected_frame_motion_sha256,reference_state_id=frame_identity["reference_state_id"],
        action_count=j,state_count=n,control_candidate_count=int(mask.sum()),
        prior_frame_count=int(prior_mask.sum()),affine_recovered_count=int((mask&~prior_mask).sum()),rows=rows,
        array_sha256={k:array_digest_v1(v) for k,v in payload.items()},
        parent_control_convention="LEFT_DELTA_PARENT_LOCAL_R_PRESERVE_T_S_V1",
        reference_chart_frame_is_control_basis=False,trial_angles_deg=[-10.,10.],
        physical_limits_qualified=False,axis_frame_teacher_qualified=False,legal_dof_qualified=False,
        teacher_admission=False,training_admission=False)
    return dict(identity=identity,binding_sha256=digest_json(identity),arrays=payload)
