from __future__ import annotations

"""Train the existing edit owner on qualified, actual counterfactual mechanics.

Source actions and region measurements are loss-only. The actor is generated
fresh from observation state/proposal, then every legal search alternative
reruns existing AXIS/MIRA. No native row correspondence or alternate solver.
"""
from collections.abc import Mapping
from dataclasses import asdict,dataclass
from math import isfinite
import torch

from .material_observation_pose_v1 import GeneratedObservationPosePolicyV1
from .material_record_search_v1 import MaterialEditSearchBudgetV1,MaterialEditRolloutV1
from .material_record_behavior_v1 import RoleRotationProbeV1
from .material_record_aux_probe_v1 import AuxiliaryRotationProbeV1
from .native_face_layer_truth_v1 import tensor_sha256_v1


@dataclass(frozen=True)
class MaterialEditTrainingPolicyV1:
    bootstrap: GeneratedObservationPosePolicyV1
    search: MaterialEditSearchBudgetV1
    max_choices: int
    max_delta: float
    max_candidate_faces: int
    edit_penalty: float
    allow_proposal_recovery: bool=True

    def binding_fields(self):
        if (type(self.bootstrap) is not GeneratedObservationPosePolicyV1
                or type(self.search) is not MaterialEditSearchBudgetV1):
            raise ValueError("MATERIAL_EDIT_TRAINING_POLICY_DOMAIN")
        boot=self.bootstrap.binding_fields()
        self.search.validate()
        if (type(self.max_choices) is not int or not 2<=self.max_choices<=64
                or 1+3*self.search.per_kind+self.search.add_records>self.max_choices
                or self.search.depth>8 or self.search.max_nodes>512
                or self.search.score_chunk>1024
                or type(self.max_candidate_faces) is not int or self.max_candidate_faces<1
                or type(self.max_delta) not in (float,int) or not isfinite(self.max_delta) or self.max_delta<=0
                or type(self.allow_proposal_recovery) is not bool
                or type(self.edit_penalty) not in (float,int) or not isfinite(self.edit_penalty) or self.edit_penalty<0):
            raise ValueError("MATERIAL_EDIT_TRAINING_POLICY_BUDGET_HOLD")
        return dict(bootstrap=boot,search=asdict(self.search),
            max_choices=self.max_choices,max_delta=self.max_delta,
            max_candidate_faces=self.max_candidate_faces,edit_penalty=self.edit_penalty,
            objective_policy="BOUNDED_COUNTERFACTUAL_EXPECTED_MECHANICAL_COST_V1",
            feature_transport_policy="V8_COVERAGE_GATED_SHARED_RETAINED_AND_ADD_SLOT_RESIDUAL_V1",
            add_group_policy="V8_RANKED_SEED_CELL_NEIGHBORHOOD_PREFIX_V2",
            edit_transaction_policy="V8_APPEND_ONLY_INDEXED_EDIT_TRANSACTIONS_V2",
            invalid_alternative_policy="EXCLUDE_TYPED_STATIC_REJECTION_V8",
            bootstrap_recovery_policy=("SAME_DZ_PROPOSAL_CARRIER_RECOVERY_V1" if self.allow_proposal_recovery else "DISABLED"))


def frozen_edit_parent_sha256_v1(model):
    from .native_material_training_v1 import EDIT_OWNERS
    from .training_engine import content_fields_sha256,source_surface_tensor_sha256
    return content_fields_sha256({n:source_surface_tensor_sha256(t)
        for n,t in model.state_dict().items() if not n.startswith(EDIT_OWNERS)})


def _cost_policy(cost_weights,gamma_source,aux_min_probability):
    expected={"geometry","behavior","area","cycle","rigid_local_offset"}
    if gamma_source is not None:
        expected.add("gamma")
    if (not isinstance(cost_weights,Mapping) or set(cost_weights)!=expected
            or any(type(v) not in (float,int) or not isfinite(v) or v<=0 for v in cost_weights.values())):
        raise ValueError("MATERIAL_EDIT_TRAINING_COST_DOMAIN")
    if aux_min_probability is not None and (type(aux_min_probability) not in (float,int)
            or not .5<aux_min_probability<=1):
        raise ValueError("MATERIAL_EDIT_TRAINING_AUX_POLICY")
    gamma=None
    if gamma_source is not None:
        if (not isinstance(gamma_source,Mapping)
                or not {"sequence","source_layer_ids","source_joint_categories","boxes","min_area"}<=set(gamma_source)
                or not set(gamma_source)<={"sequence","source_layer_ids","source_joint_categories","boxes","min_area","face_chunk"}):
            raise ValueError("MATERIAL_EDIT_TRAINING_GAMMA_DOMAIN")
        from .training_engine import axis_teacher_sequence_sha256_v6
        min_area=gamma_source["min_area"]
        face_chunk=gamma_source.get("face_chunk",512)
        if (type(min_area) not in (float,int) or not isfinite(min_area) or min_area<=0
                or type(face_chunk) is not int or not 1<=face_chunk<=4096):
            raise ValueError("MATERIAL_EDIT_TRAINING_GAMMA_POLICY")
        gamma=dict(sequence_sha256=axis_teacher_sequence_sha256_v6(gamma_source["sequence"]),
            source_layer_ids_sha256=tensor_sha256_v1(gamma_source["source_layer_ids"]),
            source_joint_categories_sha256=tensor_sha256_v1(gamma_source["source_joint_categories"]),
            boxes_sha256=tensor_sha256_v1(gamma_source["boxes"]),
            min_area=min_area,face_chunk=face_chunk)
    return dict(weights=dict(cost_weights),gamma=gamma,aux_min_probability=aux_min_probability)


def material_edit_training_fields_v1(model,*,teacher,state,proposal,sequence,manifest,registry,
        canonical,canonical_axis,observation_grid_target,source_poses,source_mask,probes,
        policy,cost_weights,gamma_source=None,aux_min_probability=None,live_condition=None,return_state=False):
    from .native_material_training_v1 import record_proposal_binding_fields_v1
    from .material_live_iris_v8 import downstream_material_flow_condition_v8,downstream_condition_evidence_v8
    from .training_engine import content_fields_sha256
    from .contracts import RSSvNextSceneState
    if (model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or type(policy) is not MaterialEditTrainingPolicyV1
            or type(probes) is not tuple or not probes
            or any(type(p) not in (RoleRotationProbeV1,AuxiliaryRotationProbeV1) for p in probes)):
        raise ValueError("MATERIAL_EDIT_TRAINING_SOURCE_DOMAIN")
    state,flow=downstream_material_flow_condition_v8(model,teacher,state,manifest,proposal=proposal,
        sequence=sequence,canonical=canonical,canonical_axis=canonical_axis,
        observation_grid_target=observation_grid_target,registry=registry,live_condition=live_condition)
    if (not isinstance(state,RSSvNextSceneState) or state.observed_rgba.ndim!=5
            or state.observed_rgba.shape[:3]!=(1,1,4) or state.camera_features is not None):
        raise ValueError("MATERIAL_EDIT_TRAINING_SOURCE_DOMAIN")
    key=teacher.source_qualification_key
    pf=record_proposal_binding_fields_v1(state,proposal)
    upstream=registry.get(key+":record_proposal")
    if (not isinstance(upstream,Mapping) or upstream.get("upstream_execution_qualified") is not True
            or upstream.get("dataset_manifest_sha256")!=manifest
            or upstream.get("source_qualification_key")!=key
            or any(upstream.get(k)!=v for k,v in pf.items())):
        raise ValueError("MATERIAL_EDIT_TRAINING_PROPOSAL_PARENT_HOLD")
    if (not isinstance(source_poses,torch.Tensor) or not isinstance(source_mask,torch.Tensor)
            or source_poses.requires_grad or source_mask.dtype!=torch.bool):
        raise ValueError("MATERIAL_EDIT_TRAINING_SOURCE_TARGET_DOMAIN")
    cost=_cost_policy(cost_weights,gamma_source,aux_min_probability)
    result=dict(schema="RSSvNext.CounterfactualMaterialEditTeacher.v2",
        **downstream_condition_evidence_v8(flow),
        dataset_manifest_sha256=manifest,source_qualification_key=key,
        source_asset_sha256=teacher.source_face_witness.source_asset_sha256,
        source_face_witness_sha256=teacher.source_face_witness.receipt_sha256(),
        material_flow_receipt_sha256=content_fields_sha256(flow),
        frozen_edit_parent_sha256=frozen_edit_parent_sha256_v1(model),
        edit_policy_binding_sha256=content_fields_sha256(policy.binding_fields()),
        cost_policy_sha256=content_fields_sha256(cost),
        source_poses_sha256=tensor_sha256_v1(source_poses),
        source_mask_sha256=tensor_sha256_v1(source_mask),
        source_probe_sha256=content_fields_sha256({"actions":[
            dict(kind="AUX_INSTANCE" if type(p) is AuxiliaryRotationProbeV1 else "BODY_ROLE",
                 **asdict(p)) for p in probes]}),
        frozen_native_codec_fsq_flow_and_observation_pose_qualified=True,
        common_role_or_instance_intervention_semantics_independently_qualified=True,
        actual_counterfactual_mechanics_replay_required=True,
        source_teacher_is_loss_only=True,rights_source_qualified=True)
    return (result,state) if return_state else result


def material_edit_training_objective_v1(model,*,teacher,state,proposal,sequence,manifest,registry,
        canonical,canonical_axis,observation_grid_target,source_poses,source_mask,probes,
        policy,cost_weights,gamma_source=None,aux_min_probability=None,live_condition=None):
    from .native_factory_source_use_v8 import require_native_objective_source_v8
    require_native_objective_source_v8(teacher,registry)
    from .native_material_training_v1 import EDIT_OWNERS
    domain=model.tessa.material_domain
    if (model.training or domain.training or not domain.record_edit_policy.training
            or any(p.requires_grad!=n.startswith(EDIT_OWNERS) for n,p in model.named_parameters())):
        raise ValueError("MATERIAL_EDIT_TRAINING_STAGE_NOT_CONFIGURED")
    expected,state=material_edit_training_fields_v1(model,teacher=teacher,state=state,proposal=proposal,
        sequence=sequence,manifest=manifest,registry=registry,canonical=canonical,
        canonical_axis=canonical_axis,observation_grid_target=observation_grid_target,
        source_poses=source_poses,source_mask=source_mask,probes=probes,
        policy=policy,cost_weights=cost_weights,gamma_source=gamma_source,
        aux_min_probability=aux_min_probability,live_condition=live_condition,return_state=True)
    row=registry.get(teacher.source_qualification_key+":material_edit_training")
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("MATERIAL_EDIT_TRAINING_RECEIPT_HOLD")
    # Native targets do not enter the generated bootstrap.
    with torch.no_grad():
        bootstrap=policy.bootstrap.bootstrap(model,state,proposal,allow_proposal_recovery=policy.allow_proposal_recovery)
    if (bootstrap.get("authority")!="UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP"
            or bootstrap.get("compiler_admission") is not False):
        raise ValueError("MATERIAL_EDIT_TRAINING_BOOTSTRAP_DOMAIN")
    # All existing source trace/Gamma receipts remain mandatory. The actual
    # model objective constructs independent loss measures before evaluation.
    decision,outcomes=model.record_behavior_edit_objective_v1(state,proposal,bootstrap,None,
        teacher=teacher,source_poses=source_poses,source_mask=source_mask,probes=probes,
        manifest=manifest,registry=registry,max_samples=policy.bootstrap.max_samples,
        bandwidths=policy.bootstrap.bandwidths,cost_weights=cost_weights,
        trace_chunk=policy.bootstrap.trace_chunk,gamma_source=gamma_source,
        aux_min_probability=aux_min_probability,canonical=canonical,canonical_axis=canonical_axis,
        observation_grid_target=observation_grid_target,sequence=sequence,
        min_singular_value=.1, # unused on canonical V8 route
        max_choices=policy.max_choices,max_delta=policy.max_delta,
        max_faces=policy.bootstrap.max_faces,max_candidate_faces=policy.max_candidate_faces,
        max_steps_per_owner=policy.bootstrap.max_steps_per_owner,
        executable_constraint_operators=policy.bootstrap.executable_constraint_operators,
        search_budget=policy.search,edit_penalty=policy.edit_penalty)
    if (type(decision) is not MaterialEditRolloutV1 or decision.evaluated_nodes!=len(outcomes)
            or decision.evaluated_nodes<2 or not decision.loss.requires_grad
            or not bool(torch.isfinite(decision.loss))
            or any(o.get("authority")!="UNQUALIFIED_CANONICAL_RECORD_EDIT_MECHANICAL_REEVALUATION"
                   or o.get("compiler_admission") is not False for o in outcomes)):
        raise ValueError("MATERIAL_EDIT_TRAINING_COUNTERFACTUAL_HOLD")
    # ADD is conditional: distinguish evaluated new-slot support from mere
    # availability of the action in the search policy. This is coverage
    # evidence, NOT a separate gradient or successful ADD fit.
    from .material_record_pose_v1 import sample_sparse_shape_v1
    add_nodes=0
    add_slots=0
    supported_add_slots=0
    with torch.no_grad():
        frame=bootstrap["observation_frame"]
        for outcome in outcomes:
            surface=outcome["surface"]
            mask=surface.vertex_lineage[:,0]==2
            if not bool(mask.any()):
                continue
            add_nodes+=1
            xyz=surface.bank.xyz[mask]
            grid=(xyz.double()-frame.center.double())/frame.scale()
            coverage=sample_sparse_shape_v1(proposal,grid).coverage
            add_slots+=len(coverage)
            supported_add_slots+=int((coverage>0).sum())
    # Nested discrete expected cost is one actual differentiable objective.
    # Per-cost scalars cannot be relabelled independent loss gradients here.
    return dict(loss=decision.loss,
        weighted_terms={"counterfactual_mechanical_expected_cost":(decision.loss,1.)},
        expected_cost=decision.expected_cost,evaluated_nodes=decision.evaluated_nodes,
        attempted_nodes=decision.attempted_nodes,rejected_candidate_counts=dict(decision.rejected_candidate_counts),
        bootstrap_recovery=bootstrap.get("bootstrap_recovery"),
        evaluated_add_nodes=add_nodes,evaluated_add_slots=add_slots,
        sparse_supported_add_slots=supported_add_slots,
        add_feature_transport_status=("SPARSE_SUPPORT_EVALUATED_NOT_LEARNING_PROOF"
            if supported_add_slots else "NO_EVALUATED_ADD_SPARSE_SUPPORT"),
        selected_action_kinds=tuple(a.kind for a in decision.selected.actions),
        authority="QUALIFIED_SOURCE_COUNTERFACTUAL_EDIT_OBJECTIVE_NOT_PRODUCT_PROOF",
        native_to_generated_correspondence=False,training_admission=False)
