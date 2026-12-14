"""Typed native AXIS parent-control evidence and loss.

Only selected positive control frames are supervised. Unknown is not
negative availability, a zero rotation or a locked DOF. Reference chart
FRAME remains a separate ABI. No candidate grants product authority.
"""
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from .native_reference_render_plan_v1 import array_digest_v1

SCHEMA="BUSTED.NativeAxisParentControlCandidate.v1"
CONVENTION="LEFT_DELTA_PARENT_LOCAL_R_PRESERVE_T_S_V1"


def _need(ok,reason):
    if not ok:raise ValueError("NATIVE_AXIS_PARENT_CONTROL_BIND_"+reason)


def verify_native_parent_control_target_v1(record,*,structural_sha256,role_binding,
        frame_identity,expected_frame_motion_sha256,identity,arrays,expected_binding_sha256):
    """Exact externally pinned owner output; no re-running successful FK court."""
    j=len(record.parents)
    _need(type(identity) is dict and type(frame_identity) is dict
        and identity.get("schema")==SCHEMA
        and frame_identity.get("schema")=="BUSTED.NativeAxisFrameMotionCandidate.v1"
        and digest_json(identity)==expected_binding_sha256
        and digest_json(frame_identity)==expected_frame_motion_sha256==identity["frame_motion_sha256"]
        and identity["binder_sha256"]==frame_identity["binder_sha256"]==record.candidate_sha256
        and frame_identity["structural_binding_sha256"]==structural_sha256
        and frame_identity["axis_role_binding_sha256"]==role_binding["binding_sha256"]
        and identity["reference_state_id"]==frame_identity["reference_state_id"]==record.reference_state_id
        and identity["action_count"]==frame_identity["action_count"]==j
        and identity["state_count"]==frame_identity["state_count"]==len(record.state_ids)
        and identity["parent_control_convention"]==CONVENTION
        and all(identity[k] is False for k in ("reference_chart_frame_is_control_basis",
            "physical_limits_qualified","axis_frame_teacher_qualified","legal_dof_qualified",
            "teacher_admission","training_admission"))
        and all(frame_identity[k] is False for k in ("axis_frame_teacher_qualified",
            "legal_dof_qualified","teacher_admission","training_admission")),"LINEAGE")
    z={k:np.asarray(v) for k,v in arrays.items()}
    shapes=dict(parent_control_frame_6d=(j,6),reference_chart_geometric_frame_6d=(j,6),
        reference_parent_linear=(j,3,3),reference_chart_axis_direction=(j,3),control_candidate_mask=(j,))
    _need(set(z)==set(shapes)==set(identity["array_sha256"])
        and all(v.shape==shapes[k] and array_digest_v1(v)==identity["array_sha256"][k]
            and v.dtype==(np.bool_ if k=="control_candidate_mask" else np.float64)
            and np.isfinite(v).all() for k,v in z.items()),"ARRAY_PIN")
    mask=z["control_candidate_mask"];frames=z["parent_control_frame_6d"]
    roles=np.asarray(role_binding["role_ids"])
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import ROLE_NAMES_V2
    _need(roles.shape==(j,) and roles.dtype==np.int64,"ROLE_DOMAIN")
    rows=identity["rows"];previous=frame_identity["hinge_rows"]
    _need(len(rows)==len(previous)==4 and len({r["role"] for r in rows})==4,"ROWS")
    ix=[];old=0;affine=0
    for row,prior in zip(rows,previous):
        _need(row["role"]==prior["role"],"ROLE_DRIFT")
        if row["status"]=="RETAIN_PARTIAL_OR_WITHHELD":
            _need(prior["status"]!="CORROBORATED_HINGE_FRAME_CANDIDATE","PRIOR_LOST")
            continue
        _need(row["status"]=="PARENT_CONTROL_CANDIDATE","ROW_STATUS")
        k=row["action"]
        _need(type(k) is int and 0<=k<j and record.parents[k]>=0 and k==prior["action"]
            and row["role"] in ROLE_NAMES_V2 and roles[k]==ROLE_NAMES_V2.index(row["role"])
            and row["role"] in ("elbow_l","elbow_r","knee_l","knee_r")
            and row["prior_frame_candidate"]==(prior["status"]=="CORROBORATED_HINGE_FRAME_CANDIDATE")
            and row["affine_only_recovery"]==(not row["prior_frame_candidate"])
            and 0<=row["fk_max_abs"]<=2e-8 and 0<=row["lbs_max_l2"]<=2e-8
            and 0<=row["unaffected_max_abs"]<=1e-10,"ACTION_ADDRESS")
        ix.append(k);old+=int(row["prior_frame_candidate"]);affine+=int(row["affine_only_recovery"])
    _need(sorted(ix)==np.flatnonzero(mask).tolist()
        and len(ix)==identity["control_candidate_count"]
        and old==identity["prior_frame_count"]==frame_identity["anatomical_hinge_frame_candidate_count"]
        and affine==identity["affine_recovered_count"],"MASK")
    _need(all(not np.any(v[~mask]) for k,v in z.items() if k!="control_candidate_mask"),"UNKNOWN_PAYLOAD")
    for name in ("parent_control_frame_6d","reference_chart_geometric_frame_6d"):
        q=z[name][mask].reshape(-1,2,3)
        _need(np.allclose(q@q.transpose(0,2,1),np.eye(2),atol=1e-9,rtol=0),"FRAME_BASIS")
    A=z["reference_parent_linear"][mask]
    _need(np.all(np.linalg.det(A)>0) and np.all(np.linalg.cond(A)<=1e8),"PARENT_LINEAR")
    direction=np.einsum("nij,nj->ni",A,frames[mask,:3])
    direction/=np.linalg.norm(direction,axis=-1,keepdims=True)
    _need(np.allclose(direction,z["reference_chart_axis_direction"][mask],atol=1e-9,rtol=0),"AXIS_TRANSPORT")
    return dict(binding_sha256=expected_binding_sha256,frame_6d=frames.copy(),
        known=mask.copy(),candidate_count=len(ix),teacher_admission=False)


def native_parent_control_candidate_loss_v1(predicted,verified):
    """Direct six-vector regression; only positive reviewed rows contribute."""
    target=torch.as_tensor(verified["frame_6d"],device=predicted.device,dtype=predicted.dtype)
    known=torch.as_tensor(verified["known"],device=predicted.device,dtype=torch.bool)
    _need(predicted.shape==target.shape==known.shape+(6,)
        and predicted.is_floating_point() and bool(torch.isfinite(predicted).all())
        and int(known.sum())==verified["candidate_count"]
        and verified["teacher_admission"] is False,"LOSS_DOMAIN")
    if not bool(known.any()):
        return None
    return torch.nn.functional.smooth_l1_loss(predicted[known],target[known].detach())
