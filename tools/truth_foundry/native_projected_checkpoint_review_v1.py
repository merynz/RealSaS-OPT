"""V134 shared-native checkpoint review on reverified source pilot actors.

This consumes a separate registered CPU evaluation session. No optimizer
step, no RNG restore, no admission, and no actor-specific checkpoint substitute.
"""
from hashlib import sha256
from pathlib import Path
import json
import os
import torch

from .native_factory_training_session_v8 import _file_sha
from .native_projected_train_pilot_v1 import NativeProjectedPilotSessionV1,_finite,_sha_pin
from models.rss_vnext.native_material_training_v1 import _execute_projected_native_trs_bound_v1
from models.rss_vnext.native_execution_v1 import native_execution_v1
from models.rss_vnext.native_dual_coupled_stationary_v1 import (
    _frozen_pin,_limits,seal_native_dual_coupled_target_v1,review_native_dual_coupled_stationary_v1)
from models.rss_vnext.mira_native_dual_snapshot_v1 import seal_native_dual_snapshot_v1,read_native_dual_snapshot_v1
from models.rss_vnext.native_dual_latent_sensitivity_v1 import (
    validate_sensitivity_arms_v1,skin_comparison_v1,review_native_dual_sensitivity_v1)
from models.axis.rig_program_model_v6 import RigTokenKindV6

BUDGET_KEYS={"max_weights","max_faces","max_steps_per_owner","max_candidate_slots"}


def _need(ok,reason):
    if not ok:raise ValueError("NATIVE_PROJECTED_CHECKPOINT_REVIEW_"+reason)


def _atomic(path,data):
    path=Path(path)
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("xb") as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def _json(path,value):
    _atomic(path,json.dumps(value,sort_keys=True,indent=2,allow_nan=False).encode())


def _load_frozen_checkpoint(session,path,expected_sha256):
    """Review-only strict weights load; intentionally not session.restore()."""
    _need(type(session) is NativeProjectedPilotSessionV1 and session.combined,"COMBINED_SESSION")
    session._check()
    t=session.trainer;model=t.model
    _need(session.cursor==0 and not t.optimizer.state
        and set(session._bound_actors)==set(session.plan["selected"])
        and model.axis.config.factorized_native_graph
        and all(p.device.type=="cpu" for p in model.parameters()),"FRESH_CPU_REGISTERED_SESSION")
    _need(_sha_pin(expected_sha256) and _file_sha(path)==expected_sha256,"CHECKPOINT_PIN")
    q=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    c=q["cursor"];state=model.state_dict()
    _need(set(q)=={"schema","plan_sha256","cursor","model","optimizer","optimizer_binding_sha256",
        "torch_version","cpu_rng","cuda_rng"}
        and q["schema"]==session.checkpoint_schema and q["plan_sha256"]==session.pin
        and q["optimizer_binding_sha256"]==t.binding.binding_sha256
        and q["torch_version"]==str(torch.__version__)
        and type(c) is int and 0<c<=len(session.schedule) and c%len(session.plan["selected"])==0
        and set(q["model"])==set(state)
        and all(v.shape==state[k].shape and v.dtype==state[k].dtype and _finite(v)
                for k,v in q["model"].items()),"CHECKPOINT_ABI")
    session._validate_checkpoint_optimizer(q["optimizer"],t.optimizer.state_dict(),c)
    for n,p in model.named_parameters():
        if not p.requires_grad:
            _need(torch.equal(q["model"][n],p.detach().cpu()),"FROZEN_BASE_DRIFT")
    # This disposable session can no longer step/checkpoint/restore.
    session.evaluation_consumed=True
    model.load_state_dict(q["model"],strict=True)
    _need(_file_sha(path)==expected_sha256,"CHECKPOINT_READ_DRIFT")
    del q,state
    model.eval().requires_grad_(False)
    return model,c,_frozen_pin(model)


def _fit_metrics(result,bound):
    target=bound["skin"].detach().cpu()
    pred=result["skin"][0].detach().cpu()
    parents=tuple(bound["targets"]["parents"]);j=len(parents)
    logits=result["native_graph_parent_logits"]
    arg=logits.argmax(-1).cpu()
    expect=torch.tensor([j if x==-1 else x for x in parents])
    seq=bound["sequence"]
    ids=torch.where(seq.kind_ids[0]==int(RigTokenKindV6.JOINT))[0]
    coord=result["native_graph_coord_logits"].argmax(-1).cpu()
    truth=seq.coord_indices[0,ids].cpu()
    return dict(skin=skin_comparison_v1(pred,target),raw_parent_correct=int((arg==expect).sum()),
        raw_joint_coordinate_correct=int((coord==truth).all(-1).sum()),joint_count=j,
        loss=float(result["loss"]),terms={k:float(v) for k,v in result["terms"].items()})


@torch.no_grad()
def review_native_projected_checkpoint_v134(session,*,checkpoint_path,expected_checkpoint_sha256,
        output_dir,actors,budgets,limits,sensitivity_arms,seed=1347,progress=None):
    """One exact shared checkpoint, independent per-actor fit/free/stability rows.

    Register all plan actors via the unchanged F16 gate in a fresh CPU session
    before calling. A subset may be inspected, but is not all-cohort evidence.
    Progress callback receives small report rows only, not source tensors.
    """
    _need(type(actors) in (list,tuple) and bool(actors) and len(set(actors))==len(actors)
        and all(a in session.plan["selected"] and Path(a).name==a and a not in (".","..") for a in actors)
        and type(budgets) is dict and set(budgets)==BUDGET_KEYS
        and all(type(v) is int and v>0 for v in budgets.values())
        and type(seed) is int and seed>=0 and (progress is None or callable(progress)),"REVIEW_POLICY")
    limits=_limits(limits)
    arms=validate_sensitivity_arms_v1(sensitivity_arms)
    root=Path(output_dir)
    _need(not root.exists(),"OUTPUT_EXISTS")
    model,c,pin=_load_frozen_checkpoint(session,checkpoint_path,expected_checkpoint_sha256)
    root.mkdir(parents=True,exist_ok=False)
    report=dict(schema="BUSTED.NativeProjectedCheckpointReview.v1",checkpoint_sha256=expected_checkpoint_sha256,
        plan_sha256=session.pin,checkpoint_cursor=c,completed_rounds=c//len(session.plan["selected"]),
        selected=list(session.plan["selected"]),reviewed=list(actors),**pin,budgets=budgets,limits=limits,
        sensitivity_arms=arms,seed=seed,independent_actor_validation=False,flow_admission=False,
        compiler_admission=False,status="RUNNING",rows=[])
    _json(root/"REPORT.json",report)
    for actor in actors:
        directory=root/actor;directory.mkdir()
        source,bound=session._bound_actors[actor]
        row=dict(actor=actor,source_profile_sha256=source["profile_sha256"],
            projected_binding_sha256=bound["binding_sha256"])
        try:
            # Reuse the real registered combined actor, not public historical
            # config equality in the standalone projected diagnostic.
            with native_execution_v1("compact"):
                result=_execute_projected_native_trs_bound_v1(model,source,bound,
                    stationary_capture=True,post_graph_role_v81="post_graph_role_policy" in session.plan["optimizer"],
                    parent_margin_v94="parent_margin_policy" in session.plan)
            _need(_frozen_pin(model)==pin,"CAPTURE_STATE_DRIFT")
            result["native_dual_coupled_state_pin"]=pin
            row["native_fit"]=_fit_metrics(result,bound)
            identity=result["native_dual_snapshot_inputs"]["identity"]
            snap=seal_native_dual_snapshot_v1(model.mira,diagnostic_result=result,
                checkpoint_sha256=expected_checkpoint_sha256,max_weights=budgets["max_weights"])
            sp=sha256(snap).hexdigest()
            target=seal_native_dual_coupled_target_v1(model,diagnostic_result=result,
                snapshot_bytes=snap,trusted_snapshot_sha256=sp,
                trusted_checkpoint_sha256=expected_checkpoint_sha256,expected_identity=identity,
                max_weights=budgets["max_weights"])
            tp=sha256(target).hexdigest()
            _atomic(directory/"MIRA_FIT_SNAPSHOT.npz",snap)
            _atomic(directory/"COUPLED_DZ_TARGET.npz",target)
            row.update(snapshot_sha256=sp,target_sha256=tp,identity=identity)
            del result
            _,fit_t=read_native_dual_snapshot_v1(snap,trusted_snapshot_sha256=sp,
                trusted_checkpoint_sha256=expected_checkpoint_sha256,expected_identity=identity,
                max_weights=budgets["max_weights"])
            try:
                free=review_native_dual_coupled_stationary_v1(model,target_bytes=target,snapshot_bytes=snap,
                    trusted_target_sha256=tp,trusted_snapshot_sha256=sp,
                    trusted_checkpoint_sha256=expected_checkpoint_sha256,expected_identity=identity,
                    limits=limits,**budgets)
                row["free"]=dict(status="STATIONARY_CANDIDATE",receipt=free["receipt"])
            except ValueError as exc:
                free=None
                row["free"]=dict(status="HOLD",reason=str(exc))
            row["sensitivity"]=review_native_dual_sensitivity_v1(model,fit_tensors=fit_t,free_baseline=free,
                arms=arms,seed=seed,budgets=budgets)
            row["status"]="MEASURED_NOT_ADMITTED"
            del fit_t,free,snap,target
        except ValueError as exc:
            if "STATE_DRIFT" in str(exc):
                raise
            row.update(status="NATIVE_CAPTURE_HOLD",reason=str(exc))
        _need(_frozen_pin(model)==pin,"POST_ACTOR_STATE_DRIFT")
        _json(directory/"REVIEW.json",row)
        report["rows"].append(row)
        _json(root/"REPORT.json",report)
        if progress is not None:progress(row)
    report.update(status="REVIEW_COMPLETE_NOT_ADMITTED",
        full_selected_cohort_reviewed=set(actors)==set(session.plan["selected"]),
        all_16_source_actors_reviewed=len(actors)==16,
        native_measured=sum(r["status"]=="MEASURED_NOT_ADMITTED" for r in report["rows"]),
        stationary_candidates=sum(r.get("free",{}).get("status")=="STATIONARY_CANDIDATE" for r in report["rows"]))
    _json(root/"REPORT.json",report)
    return report
