"""Explicitly scoped native affine-TRS AE pilot; not a production admission.

Uses the existing projected F16 objective and NativeMaterialTrainerV1's
finite-gradient/AdamW commit. Retained source VAL/TRAIN purpose is immutable.
A distinct reviewed plan pins the cohort, schedule and optimizer; no registry
rows, image/FLOW execution or independent actor-validation claim.
"""
from dataclasses import asdict
from copy import deepcopy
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


# Separate execution plan; immutable V65 source manifest remains the evidence
# authority. No new Factory rows or implicit promotion of historical VAL data.
V134_PLAN_SCHEMA="BUSTED.NativeProjectedCombinedPilotPlan.v1"
V134_POINTER="V65_HYBRID_256_UNIQUE_PAIR_MULTIPLICITY_V1__V70_SINGLE_FACE_COMPONENT_BALANCE"
V134_GRAPH_POLICIES=("CAUSAL_JOINT_V1","FACTORIZED_NATIVE_GRAPH_V1",
                     "FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1")

def _sha_pin(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def validate_native_combined_pilot_plan_v134(config,*,source_manifest,plan,expected_plan_sha256):
    """Validate the separately pinned model/optimizer/cohort intervention.

    The digest is an external experiment pin, not a cryptographic signature or
    production authorization. No fitting occurs until the source replay gate
    has independently validated every selected actor.
    """
    from models.rss_vnext.native_capacity_profile_v8 import make_busted_native_capacity_config_v8
    from models.rss_vnext.material_record_refinement_v66 import REVISION
    from models.rss_vnext.experts.axis.native_readout_learning_v77 import POLICY,ETA,DAMP
    from models.rss_vnext.experts.axis.native_post_graph_role_v81 import POLICY_V81,ROLE_LOGIT_TARGET
    old=validate_native_projected_pilot_manifest_v1(source_manifest,expected_plan_sha256=PLAN_SHA256)
    _need(type(plan) is dict and _sha_pin(expected_plan_sha256)
        and digest_json(plan)==expected_plan_sha256!=PLAN_SHA256
        and set(plan)=={"schema","purpose","source_plan_sha256","source_config_sha256",
            "config_sha256","graph_policy","codec_revision","pointer_policy","mira_policy",
            "optimizer","selected","cohort","axis3_review_pins","rounds","schedule_policy",
            "sampling_policy","execution_mode","precision","source_receipts_immutable",
            "production_training_admission","independent_actor_validation"}|({"parent_margin_policy"}
                if "parent_margin_policy" in plan else set()), "V134_PLAN_PIN")
    graph=plan["graph_policy"]
    from models.rss_vnext.experts.axis.native_graph_first_candidate_v1 import V94_PARENT_MARGIN_POLICY
    _need("parent_margin_policy" not in plan or (graph!="CAUSAL_JOINT_V1"
        and plan["parent_margin_policy"]==V94_PARENT_MARGIN_POLICY),"V134_PARENT_MARGIN_POLICY")
    _need(plan["schema"]==V134_PLAN_SCHEMA and plan["purpose"]=="NATIVE_AE_EXPERIMENT_ONLY"
        and plan["source_plan_sha256"]==PLAN_SHA256 and plan["source_config_sha256"]==old["config_sha256"]
        and plan["source_receipts_immutable"] is True and plan["production_training_admission"] is False
        and plan["independent_actor_validation"] is False and graph in V134_GRAPH_POLICIES
        and plan["codec_revision"]==REVISION and plan["pointer_policy"]==V134_POINTER
        and plan["mira_policy"]=="NATIVE_DUAL_RELATION_V1"
        and plan["schedule_policy"]==old["schedule_policy"]
        and plan["sampling_policy"]==old["sampling_policy"]
        and plan["execution_mode"]=="compact" and plan["precision"]=="FP32"
        and type(plan["rounds"]) is int and 1<=plan["rounds"]<=256, "V134_PLAN_POLICY")
    # Compare exact declared profile, not just head flags. Source config
    # remains historical, despite new learned structure and MIRA readout.
    expected=make_busted_native_capacity_config_v8(native_graph_readout_policy=graph,native_dual_skin=True)
    source=make_busted_native_capacity_config_v8()
    _need(config==expected and digest_json(asdict(config))==plan["config_sha256"]
        and _historical_pilot_config_matches_v1(source,old["config_sha256"]), "V134_CONFIG_PIN")
    cohort=plan["cohort"];selected=plan["selected"];reviews=plan["axis3_review_pins"]
    _need(type(selected) is list and 1<=len(selected)<=16
        and len(set(selected))==len(selected) and set(selected)<=set(old["cohort"])
        and type(cohort) is dict and cohort=={a:old["cohort"][a] for a in selected}
        and type(reviews) is dict and set(reviews)==set(selected), "V134_COHORT_PIN")
    _need(all(_sha_pin(v) if graph=="FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1" else v is None
              for v in reviews.values()), "V134_AXIS3_REVIEW_PIN")
    spec=plan["optimizer"]
    baseline=old["optimizer"]
    exact={**baseline,"name":POLICY,"head_lr":ETA,"head_damping":DAMP,"head_weight_decay":0.0}
    role_exact={**exact,"post_graph_role_policy":POLICY_V81,"role_logit_target":ROLE_LOGIT_TARGET}
    _need(type(spec) is dict and (spec==exact or
        (spec==role_exact and graph!="CAUSAL_JOINT_V1")),"V134_OPTIMIZER_PIN")
    return source


def propose_native_combined_pilot_plan_v134(config,*,source_manifest,selected,rounds,axis3_review_pins,
        post_graph_role_v81=False,parent_margin_v94=False):
    """Return an unadmitted experiment plan for independent review and pinning."""
    from models.rss_vnext.material_record_refinement_v66 import REVISION
    from models.rss_vnext.experts.axis.native_readout_learning_v77 import POLICY,ETA,DAMP
    from models.rss_vnext.experts.axis.native_post_graph_role_v81 import POLICY_V81,ROLE_LOGIT_TARGET
    old=validate_native_projected_pilot_manifest_v1(source_manifest,expected_plan_sha256=PLAN_SHA256)
    _need(type(selected) is list and all(a in old["cohort"] for a in selected),"V134_COHORT_PIN")
    _need(type(post_graph_role_v81) is bool and type(parent_margin_v94) is bool,"V134_OPTIMIZER_PIN")
    from models.rss_vnext.experts.axis.native_graph_first_candidate_v1 import V94_PARENT_MARGIN_POLICY
    plan=dict(schema=V134_PLAN_SCHEMA,purpose="NATIVE_AE_EXPERIMENT_ONLY",
        source_plan_sha256=PLAN_SHA256,source_config_sha256=old["config_sha256"],
        config_sha256=digest_json(asdict(config)),graph_policy=config.material_native_graph_readout_policy,
        codec_revision=REVISION,pointer_policy=V134_POINTER,mira_policy="NATIVE_DUAL_RELATION_V1",
        optimizer={**old["optimizer"],"name":POLICY,"head_lr":ETA,"head_damping":DAMP,"head_weight_decay":0.,
            **({"post_graph_role_policy":POLICY_V81,"role_logit_target":ROLE_LOGIT_TARGET}
                if post_graph_role_v81 else {})},
        selected=list(selected),cohort={a:old["cohort"][a] for a in selected},
        axis3_review_pins=deepcopy(axis3_review_pins),rounds=rounds,
        schedule_policy=old["schedule_policy"],sampling_policy=old["sampling_policy"],
        execution_mode="compact",precision="FP32",source_receipts_immutable=True,
        production_training_admission=False,independent_actor_validation=False)
    if parent_margin_v94:
        plan["parent_margin_policy"]=V94_PARENT_MARGIN_POLICY
    pin=digest_json(plan)
    validate_native_combined_pilot_plan_v134(config,source_manifest=source_manifest,
        plan=plan,expected_plan_sha256=pin)
    return plan,pin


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
    # Retained and current runtime hashes are independent by design: the
    # existing court permits tightly bounded FP64 derived-array differences.
    # Never require byte equality across runtimes and invalidate good evidence.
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
    def __init__(self,trainer,manifest,*,expected_plan_sha256,combined_plan=None):
        # Historical caller remains byte-pinned and AdamW-only. The combined
        # candidate has its own pin and cannot reinterpret historical config.
        self.combined=combined_plan is not None
        self.manifest=deepcopy(manifest);self.pin=expected_plan_sha256;self.trainer=trainer;self.failed=False;self.evaluation_consumed=False
        source_pin=PLAN_SHA256 if self.combined else self.pin
        source_plan=validate_native_projected_pilot_manifest_v1(self.manifest,expected_plan_sha256=source_pin)
        self.plan=deepcopy(combined_plan) if self.combined else source_plan
        _need(type(trainer) is NativeMaterialTrainerV1 and trainer.stage==NATIVE_STAGE
            and trainer.global_step==0 and not trainer.optimizer.state,"TRAINER")
        from models.rss_vnext.material_hybrid_pair_pointer_v1 import MaterialHybridPairPointerV1
        from models.rss_vnext.material_record_codec_v1 import MaterialRecordCodecV1
        from models.rss_vnext.material_record_refinement_v66 import NativeRefinedMaterialRecordCodecV66
        from models.rss_vnext.experts.axis.native_readout_learning_v77 import NativeAxisV77AdamW,ETA
        from models.rss_vnext.experts.mira.native_dual_relation_v1 import NativeDualRelationV1
        codec=trainer.model.tessa.material_domain.record_codec
        if self.combined:
            self.source_config=validate_native_combined_pilot_plan_v134(trainer.model.cfg,
                source_manifest=self.manifest,plan=self.plan,expected_plan_sha256=self.pin)
            _need(type(trainer.optimizer) is NativeAxisV77AdamW and trainer.axis_readout_v77
                and type(codec) is NativeRefinedMaterialRecordCodecV66
                and type(codec.base) is MaterialRecordCodecV1 and codec.revision==self.plan["codec_revision"]
                and type(trainer.model.mira.native_dual_relation) is NativeDualRelationV1,
                "V134_ACTUAL_OWNER_ABI")
            _need(trainer.optimizer.post_graph_role_v81==("post_graph_role_policy" in self.plan["optimizer"]),
                "V134_ROLE_OPTIMIZER_POLICY")
            trainer.optimizer._groups_v77()
            _need(all(p.dtype==torch.float32 for p in trainer.model.parameters() if p.requires_grad),
                "V134_FP32_PARAMETERS")
        else:
            _need(type(trainer.optimizer) is torch.optim.AdamW
                and _historical_pilot_config_matches_v1(trainer.model.cfg,self.plan["config_sha256"]),"TRAINER")
            _need(type(codec) is MaterialRecordCodecV1,"HISTORICAL_PILOT_CODEC_ABI")
            self.source_config=trainer.model.cfg
        pointer=trainer.model.tessa.material_domain.record_pointer
        _need(type(pointer) is MaterialHybridPairPointerV1 and pointer.policy==self.plan["pointer_policy"]
            and pointer.component_balanced is self.combined
            and pointer.neighbors==256 and pointer.budget==128
            and pointer.max_score_elements==4194304 and pointer.max_local_elements==8388608
            and pointer.multiplicity_weight==source_plan["pointer_multiplicity_weight"],"POINTER_POLICY")
        self._groups=trainer.optimizer.state_dict()["param_groups"]
        for g in self._groups:
            spec=self.plan["optimizer"]
            direct=self.combined and g.get("v77_readout") is True
            _need(g["lr"]==(ETA if direct else spec["lr"])
                and g["weight_decay"]==(0. if direct else spec["weight_decay"])
                and list(g["betas"])==spec["betas"] and g["eps"]==spec["eps"]
                and g["foreach"] is False and g["fused"] is False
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
        if self.combined:
            source=validate_native_combined_pilot_plan_v134(t.model.cfg,source_manifest=self.manifest,
                plan=self.plan,expected_plan_sha256=self.pin)
            _need(self.source_config==source,"V134_SOURCE_CONFIG_DRIFT")
            _need(t.optimizer.post_graph_role_v81==("post_graph_role_policy" in self.plan["optimizer"]),
                "V134_ROLE_OPTIMIZER_POLICY")
            t.optimizer._groups_v77()
        else:
            validate_native_projected_pilot_manifest_v1(self.manifest,expected_plan_sha256=self.pin)
        _need(not self.failed and not self.evaluation_consumed and self.cursor==t.global_step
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
        _need(actor in self.plan["selected"],"REGISTER_ACTOR")
        axis3=evidence.pop("axis3_review",None)
        # Reproduce original source/projection with historical config, then
        # attach the distinct, plan-pinned structural supervision if selected.
        bound,audit=verify_native_projected_pilot_actor_v1(self.source_config,manifest=self.manifest,
            expected_plan_sha256=PLAN_SHA256 if self.combined else self.pin,actor=actor,
            source_invocation=source_invocation,axis3_review=None if self.combined else axis3,**evidence)
        if self.combined:
            want=self.plan["axis3_review_pins"][actor]
            _need((want is None)==(axis3 is None),"V134_AXIS3_REVIEW_REQUIRED")
            bound["sequence"].validate(self.trainer.model.cfg.axis_config())
            if want is not None:
                from .native_factory_objective_v8 import prepare_factory_axis3_review_candidate_v8
                review=prepare_factory_axis3_review_candidate_v8(config=self.trainer.model.cfg,
                    bound=bound,actor=actor,**axis3)
                _need(review["review_sha256"]==want,"V134_AXIS3_REVIEW_DRIFT")
                bound=dict(bound,axis3_review_candidate=review)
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
                role_kwargs=({"post_graph_role_v81":True} if self.combined and
                    "post_graph_role_policy" in self.plan["optimizer"] else {})
                result=_execute_projected_native_trs_bound_v1(t.model,source_invocation,bound,
                    sampling_seed=seed,**role_kwargs,
                    **({"parent_margin_v94":True} if self.combined and "parent_margin_policy" in self.plan else {}))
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
                if self.combined:
                    report.update(combined_config_sha256=self.plan["config_sha256"],
                        source_plan_sha256=PLAN_SHA256,axis3_review_sha256=self.plan["axis3_review_pins"][actor],
                        graph_policy=self.plan["graph_policy"])
                # Same trainer's exact live backward and V77 preparation;
                # historical AdamW invokes the identical plain backward.
                t._backward_result_v1(result)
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


    def _validate_checkpoint_optimizer(self,opt,current,cursor):
        from .native_factory_training_session_v8 import _validate_optimizer
        _validate_optimizer(opt,current,self.trainer.optimizer,cursor)
        if self.combined:
            direct=set(current["param_groups"][1]["params"])
            _need(not direct.intersection(opt["state"]),"V134_HEAD_MOMENTS_FORBIDDEN")

    @property
    def checkpoint_schema(self):
        return ("BUSTED.NativeProjectedCombinedPilotCheckpoint.v1" if self.combined
                else "BUSTED.NativeProjectedPilotCheckpoint.v1")

    def checkpoint(self,path):
        """Full-state atomic checkpoint at completed actor-round boundaries."""
        import os
        from pathlib import Path
        from .native_factory_training_session_v8 import _file_sha
        self._check()
        _need(self.cursor>0 and self.cursor%len(self.plan["selected"])==0,"CHECKPOINT_BOUNDARY")
        t=self.trainer;opt=t.optimizer.state_dict()
        self._validate_checkpoint_optimizer(opt,opt,self.cursor)
        state=t.model.state_dict()
        _need(all(_finite(v) for v in state.values()),"CHECKPOINT_NONFINITE")
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(path.suffix+".tmp")
        try:
            with tmp.open("wb") as f:
                torch.save(dict(schema=self.checkpoint_schema,plan_sha256=self.pin,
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
        from .native_factory_training_session_v8 import _file_sha
        self._check();t=self.trainer
        _need(self.cursor==0 and not t.optimizer.state and _file_sha(path)==expected_sha256
            and set(self._bound_actors)==set(self.plan["selected"]),"RESTORE_PIN")
        q=torch.load(path,map_location="cpu",weights_only=True)
        c=q["cursor"];state=t.model.state_dict()
        _need(q["schema"]==self.checkpoint_schema and q["plan_sha256"]==self.pin
            and q["torch_version"]==str(torch.__version__) and q["optimizer_binding_sha256"]==t.binding.binding_sha256
            and type(c) is int and 0<c<=len(self.schedule) and c%len(self.plan["selected"])==0
            and set(q["model"])==set(state)
            and all(v.shape==state[k].shape and v.dtype==state[k].dtype and _finite(v)
                    for k,v in q["model"].items()),"RESTORE_ABI")
        self._validate_checkpoint_optimizer(q["optimizer"],t.optimizer.state_dict(),c)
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

