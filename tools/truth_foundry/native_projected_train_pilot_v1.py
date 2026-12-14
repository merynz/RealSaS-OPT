"""Explicitly scoped native affine-TRS AE pilot; not a production admission.

Uses the existing projected F16 objective and NativeMaterialTrainerV1's
finite-gradient/AdamW commit. Retained source VAL/TRAIN purpose is immutable.
A distinct reviewed plan pins the cohort, schedule and optimizer; no registry
rows, image/FLOW execution or independent actor-validation claim.
"""
from dataclasses import asdict
from hashlib import sha256
import math
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_material_training_v1 import (
    NativeMaterialTrainerV1,NativeTRSDiagnosticWeightsV1,NATIVE_STAGE,_execute_projected_native_trs_bound_v1)
from models.rss_vnext.native_execution_v1 import native_execution_v1
from .native_factory_objective_v8 import prepare_factory_projected_native_trs_candidate_v8
from .native_projected_f16_runtime_replay_v1 import verify_projected_f16_runtime_replay_v1,_FILES

PLAN_SHA256="adc819c84d2807e02db5774b69ca5d951cf81c30b9db8a25e6f4a83fd380cb26"

def _need(ok,why):
    if not ok:raise ValueError("NATIVE_PROJECTED_PILOT_"+why)

def validate_native_projected_pilot_manifest_v1(manifest,*,expected_plan_sha256):
    _need(expected_plan_sha256==PLAN_SHA256 and type(manifest) is dict
        and set(manifest)=={"plan","plan_sha256","actors"},"PLAN_PIN")
    p=manifest["plan"];rows=manifest["actors"]
    _need(digest_json(p)==manifest["plan_sha256"]==expected_plan_sha256
        and p["schema"]=="BUSTED.NativeProjectedTrainPilotPlan.v1"
        and p["purpose"]=="NATIVE_AE_EXPERIMENT_ONLY"
        and p["source_receipts_immutable"] is True
        and p["production_training_admission"] is False
        and p["independent_actor_validation"] is False
        and len(rows)==16 and set(rows)==set(p["cohort"]),"COHORT_PIN")
    _need(all(r["actor"]==a and r["pilot_use"]=="NATIVE_AE_FIT_ONLY"
        and digest_json(r)==p["cohort"][a] and r["source_purpose"]["split"] in ("VAL","TRAIN")
        and r["fit_count"]>0 and r["holdout_count"]>0 for a,r in rows.items())
        and len({r["source_purpose"]["source_asset_sha256"] for r in rows.values()})==16,"ACTOR_PIN")
    _need(len(p["selected"])==len(set(p["selected"]))==16
        and set(p["selected"])==set(rows) and p["rounds"]==256
        and p["schedule_policy"]=="FIRST_ROUND_PINNED_THEN_SHA256_ACTOR_ORDER_V1"
        and p["sampling_policy"]=="PER_ACTOR_CYCLIC_WINDOW_SEED_V1"
        and p["execution_mode"]=="compact" and p["precision"]=="FP32"
        and p["pointer_policy"]=="V65_HYBRID_256_UNIQUE_PAIR_MULTIPLICITY_V1"
        and p["pointer_multiplicity_weight"]==1.0 and p["initial_run_target_round"]==32,"SCHEDULE")
    return p

def _historical_pilot_config_matches_v1(config,expected):
    # Frozen V65 plan never activates graph-first or changes its source pin.
    if getattr(config,"material_native_graph_readout_policy","CAUSAL_JOINT_V1")!="CAUSAL_JOINT_V1":
        return False
    current=asdict(config)
    if digest_json(current)==expected:return True
    current.pop("material_native_graph_readout_policy",None)
    return digest_json(current)==expected


def verify_native_projected_pilot_actor_v1(config,*,manifest,expected_plan_sha256,actor,
        source_invocation,delivery,gradient_row,projection_review_bytes,
        expected_projection_review_byte_sha256,file_bytes,axis3_review=None):
    """Replay real F16 at actor registration; only six core projection files enter
    the cross-runtime comparer. Full delivery identity remains pinned by plan."""
    p=validate_native_projected_pilot_manifest_v1(manifest,expected_plan_sha256=expected_plan_sha256)
    _need(actor in p["selected"] and _historical_pilot_config_matches_v1(config,p["config_sha256"]),"ACTOR_CONFIG")
    row=manifest["actors"][actor];s=source_invocation;profile=s["profile"];kw=s["objective_inputs"]
    rec=kw["record"];fit=tuple(kw["fit_state_ids"]);hold=tuple(kw["holdout_state_ids"])
    _need(digest_json(profile)==s["profile_sha256"]==row["source_profile_sha256"]
        and profile["source_purpose"]==row["source_purpose"]
        and profile["config_sha256"]==p["config_sha256"]
        and rec.candidate_sha256==row["binder_sha256"]
        and rec.source_candidate_sha256==row["source_candidate_sha256"]
        and rec.source_asset_sha256==row["source_purpose"]["source_asset_sha256"]
        and list(fit)==profile["fit_state_ids"] and list(hold)==profile["holdout_state_ids"]
        and len(set(fit))==len(fit)==row["fit_count"]
        and len(set(hold))==len(hold)==row["holdout_count"]
        and not set(fit)&set(hold) and set(fit)|set(hold)==set(rec.motion_state_ids)
        and digest_json(dict(fit=list(fit),holdout=list(hold)))==row["state_split_sha256"]
        and all(profile[k] is False for k in ("model_executed","teacher_admission","training_admission"))
        and profile["policy"]["seed"]==kw.get("seed",0)
        and profile["policy"]["negative_budget"]==kw.get("negative_budget",262144)
        and profile["policy"]["weights"]==vars(kw.get("weights") if kw.get("weights") is not None else NativeTRSDiagnosticWeightsV1()),"SOURCE_PROFILE")
    _need(digest_json(delivery)==row["projected_delivery_sha256"]
        and digest_json(gradient_row)==row["gradient_row_sha256"]
        and delivery["actor"]==gradient_row["actor"]==actor
        and delivery["source_profile_sha256"]==row["source_profile_sha256"]
        and delivery["projected_binding_sha256"]==row["projected_binding_sha256"]
        and delivery["source_split"]==row["source_purpose"]["split"]
        and gradient_row["status"]=="PASS_LOSS_GRADIENT_DIAGNOSTIC_ONLY"
        and gradient_row["model_executed"] is True and gradient_row["training_admission"] is False
        and sha256(projection_review_bytes).hexdigest()==expected_projection_review_byte_sha256,"DELIVERY_PIN")
    # Validate the immutable source review through existing owner, not through
    # a replacement trainer or generated registry record.
    bound=prepare_factory_projected_native_trs_candidate_v8(config=config,source_invocation=s,
        projection_review_bytes=projection_review_bytes,
        expected_projection_review_byte_sha256=expected_projection_review_byte_sha256)
    _need(bound["projection"]["identity"]["review_byte_sha256"]==expected_projection_review_byte_sha256
        and bound["source_verified"]["bound"]["identity"]["source_purpose"]==row["source_purpose"],
        "BOUND_SOURCE")
    core={**delivery,"files":{k:delivery["files"][k] for k in _FILES}}
    audit=verify_projected_f16_runtime_replay_v1(bound,delivery=core,file_bytes=file_bytes,
        expected_source_split=row["source_purpose"]["split"])
    _need(audit["passed"],"RUNTIME_REPLAY:"+str(audit["errors"]))
    if axis3_review is not None:
        # Explicit diagnostic opt-in. Original bound identity and sequence
        # remain immutable; no candidate is automatically a source teacher.
        from .native_factory_objective_v8 import prepare_factory_axis3_review_candidate_v8
        _need(type(axis3_review) is dict and set(axis3_review).issubset({
            "ledger_bytes","expected_ledger_sha256","split_native_nodes","reviewed_body_updates"})
            and {"ledger_bytes","expected_ledger_sha256"}.issubset(axis3_review),"AXIS3_REVIEW_INPUT")
        bound=dict(bound,axis3_review_candidate=prepare_factory_axis3_review_candidate_v8(
            config=config,bound=bound,actor=actor,**axis3_review))
    return bound,audit

def _finite(v):
    if not isinstance(v,torch.Tensor):return False
    if not (v.is_floating_point() or v.is_complex()):return True
    return all(bool(torch.isfinite(t).all()) for t in v.detach().reshape(-1).split(262144))

class NativeProjectedPilotSessionV1:
    """Actual optimizer session using the same verified projected objective.

    No retry after a failed or partial update. The notebook owns durable
    checkpoint storage and distinct no-grad evaluation, not the registry.
    """
    def __init__(self,trainer,manifest,*,expected_plan_sha256):
        self.plan=validate_native_projected_pilot_manifest_v1(manifest,expected_plan_sha256=expected_plan_sha256)
        self.manifest=manifest;self.pin=expected_plan_sha256;self.trainer=trainer;self.failed=False
        _need(type(trainer) is NativeMaterialTrainerV1 and trainer.stage==NATIVE_STAGE
            and trainer.global_step==0 and not trainer.optimizer.state
            and type(trainer.optimizer) is torch.optim.AdamW
            and _historical_pilot_config_matches_v1(trainer.model.cfg,self.plan["config_sha256"]),"TRAINER")
        from models.rss_vnext.material_hybrid_pair_pointer_v1 import MaterialHybridPairPointerV1
        from models.rss_vnext.material_record_codec_v1 import MaterialRecordCodecV1
        _need(type(trainer.model.tessa.material_domain.record_codec) is MaterialRecordCodecV1,
            "HISTORICAL_PILOT_CODEC_ABI")
        pointer=trainer.model.tessa.material_domain.record_pointer
        _need(type(pointer) is MaterialHybridPairPointerV1 and pointer.policy==self.plan["pointer_policy"]
            and pointer.neighbors==256 and pointer.budget==128
            and pointer.max_score_elements==4194304 and pointer.max_local_elements==8388608
            and pointer.multiplicity_weight==self.plan["pointer_multiplicity_weight"],"POINTER_POLICY")
        self._groups=trainer.optimizer.state_dict()["param_groups"]
        for g in self._groups:
            spec=self.plan["optimizer"]
            _need(g["lr"]==spec["lr"] and list(g["betas"])==spec["betas"] and g["eps"]==spec["eps"]
                and g["weight_decay"]==spec["weight_decay"] and g["foreach"] is False and g["fused"] is False
                and not g["amsgrad"] and not g["maximize"] and not g["differentiable"] and not g["capturable"],
                "OPTIMIZER_POLICY")
        self._frozen={n:p._version for n,p in trainer.model.named_parameters() if not p.requires_grad}
        self._modes={n:m.training for n,m in trainer.model.named_modules()}
        self.schedule=tuple(a for epoch in range(self.plan["rounds"])
            for a in (self.plan["selected"] if epoch==0 else sorted(self.plan["selected"],
                key=lambda x:sha256(f"{self.pin}:{epoch}:{x}".encode()).hexdigest())))
        self.cursor=0
        self._bound_actors={}

    def _check(self):
        t=self.trainer
        validate_native_projected_pilot_manifest_v1(self.manifest,expected_plan_sha256=self.pin)
        _need(not self.failed and self.cursor==t.global_step
            and self._groups==t.optimizer.state_dict()["param_groups"]
            and self._modes=={n:m.training for n,m in t.model.named_modules()}
            and self._frozen=={n:p._version for n,p in t.model.named_parameters() if not p.requires_grad},
            "SESSION_DRIFT")
        t._validate_step(None,None)

    def register_actor(self,*,actor,source_invocation,**evidence):
        """Reverify once in this process, before any optimizer step.
        The session owns the private CPU evidence cache; never move that cache
        in-place or serialize it as a substitute for source receipts."""
        self._check()
        _need(self.cursor==0 and actor not in self._bound_actors,"REGISTER")
        bound,audit=verify_native_projected_pilot_actor_v1(self.trainer.model.cfg,manifest=self.manifest,
            expected_plan_sha256=self.pin,actor=actor,source_invocation=source_invocation,**evidence)
        self._bound_actors[actor]=(source_invocation,bound)
        return audit

    def step(self,*,actor):
        self._check()
        _need(set(self._bound_actors)==set(self.plan["selected"]),"COHORT_NOT_BOUND")
        source_invocation,bound=self._bound_actors[actor]
        _need(self.cursor<len(self.schedule) and actor==self.schedule[self.cursor],"SCHEDULE_CURSOR")
        t=self.trainer;seed=self.cursor//len(self.plan["selected"])
        t.optimizer.zero_grad(set_to_none=True)
        try:
            with native_execution_v1("compact"):
                result=_execute_projected_native_trs_bound_v1(t.model,source_invocation,bound,sampling_seed=seed)
                loss=result["loss"]
                _need(loss.ndim==0 and loss.requires_grad and bool(torch.isfinite(loss))
                    and result["training_admission"] is False and result["teacher_admission"] is False,
                    "LOSS")
                fit=source_invocation["objective_inputs"]["fit_state_ids"]
                expected=tuple(fit[(seed*8+k)%len(fit)] for k in range(min(8,len(fit))))
                _need(result["authored_state_ids"]==expected,"FIT_WINDOW")
                report=dict(actor=actor,sampling_seed=seed,authored_state_ids=list(expected),
                    loss=float(loss.detach()),raw={k:float(v.detach()) for k,v in result["terms"].items()},
                    weighted={k:float(v.detach()) for k,v in result["weighted_terms"].items()},
                    axis_parts={k:float(v.detach()) for k,v in result["weighted_axis_parts"].items()},
                    runtime_binding_sha256=bound["binding_sha256"])
                loss.backward()
                del loss,result
                grad={n:p.grad for n,p in t.model.named_parameters() if p.requires_grad and p.grad is not None}
                # At most one scalar witness per core owner, selected from
                # an actually nonzero gradient, not a version-counter claim.
                witnesses={}
                for n,param in t.model.named_parameters():
                    group="tessa" if n.startswith("tessa.material_domain.") else n.split(".")[0]
                    if group not in ("tessa","axis","mira") or group in witnesses or n not in grad:continue
                    g=grad[n].detach().reshape(-1)
                    idx=int(g.abs().argmax())
                    if float(g[idx])!=0:
                        witnesses[group]=(n,param,idx,float(param.detach().reshape(-1)[idx]))
                report["optimizer_step_receipt"]=t._commit_step(grad,None,False)
                report["scalar_update_witness"]={g:dict(parameter=n,index=i,before=x,
                    after=float(param.detach().reshape(-1)[i])) for g,(n,param,i,x) in witnesses.items()}
                del grad,witnesses
            _need(all(_finite(p) for p in t.model.parameters() if p.requires_grad)
                and all(_finite(v) for state in t.optimizer.state.values() for v in state.values()),
                "POST_UPDATE_NONFINITE")
            _need(self._frozen=={n:p._version for n,p in t.model.named_parameters() if not p.requires_grad},
                "FROZEN_PARAMETER_MUTATION")
            report.update(pilot_plan_sha256=self.pin,optimizer_step=t.global_step,
                optimizer_step_performed=True,production_training_admission=False,
                teacher_admission=False,training_admission=False,source_receipts_immutable=True)
            self.cursor+=1
            t.optimizer.zero_grad(set_to_none=True)
            return report
        except BaseException:
            self.failed=True
            t.optimizer.zero_grad(set_to_none=True)
            raise


    def checkpoint(self,path):
        """Full-state atomic checkpoint at completed actor-round boundaries."""
        import os
        from pathlib import Path
        from .native_factory_training_session_v8 import _file_sha,_validate_optimizer
        self._check()
        _need(self.cursor>0 and self.cursor%len(self.plan["selected"])==0,"CHECKPOINT_BOUNDARY")
        t=self.trainer;opt=t.optimizer.state_dict()
        _validate_optimizer(opt,opt,t.optimizer,self.cursor)
        state=t.model.state_dict()
        _need(all(_finite(v) for v in state.values()),"CHECKPOINT_NONFINITE")
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(path.suffix+".tmp")
        try:
            with tmp.open("wb") as f:
                torch.save(dict(schema="BUSTED.NativeProjectedPilotCheckpoint.v1",plan_sha256=self.pin,
                    cursor=self.cursor,model=state,optimizer=opt,
                    optimizer_binding_sha256=t.binding.binding_sha256,torch_version=str(torch.__version__),
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),f)
                f.flush();os.fsync(f.fileno())
            pin=_file_sha(tmp);os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)
        return pin

    def restore(self,path,*,expected_sha256):
        """Same plan/config ABI only. Rebind real source evidence first."""
        from .native_factory_training_session_v8 import _file_sha,_validate_optimizer
        self._check();t=self.trainer
        _need(self.cursor==0 and not t.optimizer.state and _file_sha(path)==expected_sha256
            and set(self._bound_actors)==set(self.plan["selected"]),"RESTORE_PIN")
        q=torch.load(path,map_location="cpu",weights_only=True)
        c=q["cursor"];state=t.model.state_dict()
        _need(q["schema"]=="BUSTED.NativeProjectedPilotCheckpoint.v1" and q["plan_sha256"]==self.pin
            and q["torch_version"]==str(torch.__version__) and q["optimizer_binding_sha256"]==t.binding.binding_sha256
            and type(c) is int and 0<c<=len(self.schedule) and c%len(self.plan["selected"])==0
            and set(q["model"])==set(state)
            and all(v.shape==state[k].shape and v.dtype==state[k].dtype and _finite(v)
                    for k,v in q["model"].items()),"RESTORE_ABI")
        _validate_optimizer(q["optimizer"],t.optimizer.state_dict(),t.optimizer,c)
        for n,p in t.model.named_parameters():
            if not p.requires_grad:
                _need(torch.equal(q["model"][n],p.detach().cpu()),"RESTORE_FROZEN_DRIFT")
        _need(len(q["cuda_rng"])==torch.cuda.device_count(),"RESTORE_CUDA_RNG")
        torch.Generator(device="cpu").set_state(q["cpu_rng"])
        for i,v in enumerate(q["cuda_rng"]):
            torch.Generator(device=f"cuda:{i}").set_state(v)
        try:
            t.model.load_state_dict(q["model"],strict=True)
            t.optimizer.load_state_dict(q["optimizer"])
            torch.set_rng_state(q["cpu_rng"]);torch.cuda.set_rng_state_all(q["cuda_rng"])
            t.global_step=c;self.cursor=c
            self._frozen={n:p._version for n,p in t.model.named_parameters() if not p.requires_grad}
            self._check()
        except BaseException:
            self.failed=True;raise
        return c
