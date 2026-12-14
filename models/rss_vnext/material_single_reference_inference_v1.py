"""Single original image -> existing native B, TRELLIS, H, record, AXIS/MIRA.

An explicit generated Stage A RGBA artifact is required: the existing RGB
sampler alone does not establish alpha. No source teacher, caller joint count
or native geometry is accepted. This is an unqualified bootstrap candidate,
not a final edited mesh, release validator or product dispatch cutover.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from .material_record_condition_v1 import tensor_pin_v1
from .realsas_scene_conditioning_v1 import (
    NativeStageBConditioningBankV1, transport_native_stage_b_levels_v1,
    native_stage_b_level_receipts_v1,
    native_single_generation_binding_v1,
)
from .realsas_native_stage_b_reference_v1 import NativeStageBReferenceV1
from .trellis2_shape_runtime_v1 import TrellisShapeRuntimeV1
from .trellis2_shape_producer_v1 import TrellisShapeRequestV1
from .material_bind_relation_v1 import validate_generated_bind_limits_v1
from .material_observation_pose_v1 import (
    predict_v8_observation_pose_v1, replay_v8_observation_pose_v1,
)


def _sha(s):
    return type(s) is str and len(s)==64 and all(c in "0123456789abcdef" for c in s)


@dataclass(frozen=True)
class SingleReferenceRecordBudgetV1:
    stage_b_seed: int
    flow_seed: int
    steps: int
    max_faces: int
    max_steps_per_owner: int
    max_candidate_slots: int
    reference_cycle_limit: float
    rigid_local_offset_limit: float
    chunk: int = 512
    allow_proposal_recovery: bool = True

    def limits(self):
        if (any(type(v) is not int or not 0<=v<2**63 for v in (self.stage_b_seed,self.flow_seed))
                or type(self.steps) is not int or not 1<=self.steps<=256
                or type(self.chunk) is not int or not 1<=self.chunk<=1024
                or type(self.allow_proposal_recovery) is not bool
                or any(type(v) is not int or v<1 for v in (
                    self.max_faces,self.max_steps_per_owner,self.max_candidate_slots))):
            raise ValueError("MATERIAL_SINGLE_REFERENCE_BUDGET")
        limits=dict(reference_cycle=self.reference_cycle_limit,
                    rigid_local_offset=self.rigid_local_offset_limit)
        validate_generated_bind_limits_v1(limits)
        return limits


def _rgba(x, *, name):
    if (not isinstance(x,torch.Tensor) or x.ndim!=4 or x.shape[:2]!=(1,4)
            or min(x.shape[2:])<14 or max(x.shape[2:])>2048
            or x.dtype!=torch.float32 or x.requires_grad
            or not bool(torch.isfinite(x).all()) or not bool(((x>=0)&(x<=1)).all())):
        raise ValueError("MATERIAL_SINGLE_REFERENCE_"+name+"_RGBA_DOMAIN")


def canonical_stage_b_front_v1(predicted_canonical_rgba):
    """Product A->B bridge: generated alpha, straight RGB, white background."""
    _rgba(predicted_canonical_rgba,name="PREDICTED_CANONICAL")
    alpha=predicted_canonical_rgba[:,3:4]
    if not bool((alpha<254.5/255).any() and (alpha>.8).any()):
        raise ValueError("MATERIAL_SINGLE_REFERENCE_CANONICAL_ALPHA_HOLD")
    return predicted_canonical_rgba[:,:3]*alpha+(1-alpha)


@torch.no_grad()
def propose_single_reference_record_v1(model, *, original_rgba,
        predicted_canonical_rgba, stage_a_checkpoint_sha256, stage_b_checkpoint_sha256,
        canonicalization_policy_sha256, source_binding_sha256,
        stage_b, virtual_cameras, camera_frame_evidence_sha256,
        trellis_runtime, trellis_request, budget, executable_constraint_operators,
        reference_pose_policy="SOURCE_ARBITRARY_POSE_TO_CANONICAL_A_POSE_V1"):
    """Execute the shared native candidate path from one generated A artifact.

    Runtime and release pins are resolved by the consumer, not by this
    function. The input RGBA is the sole observed image. Stage A RGBA is a
    generated artifact, never a second original or a qualified source mask.
    The B sampler and TRELLIS consume that same generated image.
    """
    if (model.training or model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or model.tessa.material_domain.record_codec is None
            or model.tessa.material_domain.record_codec.policy.coordinate_space!="ANATOMICAL_REFERENCE_V1"):
        raise ValueError("MATERIAL_SINGLE_REFERENCE_REQUIRES_V8_EVAL")
    _rgba(original_rgba,name="ORIGINAL")
    _rgba(predicted_canonical_rgba,name="PREDICTED_CANONICAL")
    if original_rgba.device!=predicted_canonical_rgba.device:
        raise ValueError("MATERIAL_SINGLE_REFERENCE_DEVICE_DRIFT")
    if (type(stage_b) is not NativeStageBReferenceV1
            or type(trellis_runtime) is not TrellisShapeRuntimeV1
            or type(trellis_request) is not TrellisShapeRequestV1
            or type(budget) is not SingleReferenceRecordBudgetV1
            or trellis_request.canonical_generator_sha256!=stage_a_checkpoint_sha256
            or trellis_request.checkpoint_manifest_sha256!=trellis_runtime.manifest_sha256
            or not _sha(camera_frame_evidence_sha256)):
        raise ValueError("MATERIAL_SINGLE_REFERENCE_RUNTIME_BINDING")
    from .reference_pose_policy_v8 import (
        LEGACY_REFERENCE_POLICY,NATIVE_REFERENCE_POLICY,require_reference_policy_v8,reference_pose_policy_fields_v8)
    policy=require_reference_policy_v8(reference_pose_policy)
    if (getattr(stage_b,"_verified_reference_pose_policy",LEGACY_REFERENCE_POLICY)!=policy
            or (policy==NATIVE_REFERENCE_POLICY and
                getattr(stage_b,"_verified_native_stage_b_task_sha256",None)!=stage_b_checkpoint_sha256)):
        raise ValueError("MATERIAL_SINGLE_REFERENCE_TASK_POSE_POLICY_DRIFT")
    limits=budget.limits()
    generation_pin=native_single_generation_binding_v1(
        stage_a_checkpoint_sha256=stage_a_checkpoint_sha256,
        stage_b_checkpoint_sha256=stage_b_checkpoint_sha256,
        source_binding_sha256=source_binding_sha256,
        pose_program_sha256=canonicalization_policy_sha256,reference_pose_policy=policy)
    a=predicted_canonical_rgba
    rgb=canonical_stage_b_front_v1(a)
    if (not isinstance(virtual_cameras,torch.Tensor) or virtual_cameras.shape!=(1,6,13)
            or virtual_cameras.dtype!=torch.float32 or virtual_cameras.requires_grad
            or not bool(torch.isfinite(virtual_cameras).all())):
        raise ValueError("MATERIAL_SINGLE_REFERENCE_VIRTUAL_CAMERAS")
    from .realsas_camera_basis_policy_v1 import (
        LEGACY_CAMERA_BASIS_V1,NATIVE_VIEW_ORDER_V1,camera_basis_for_reference_pose_v1,
        require_conditioning_camera_basis_v1)
    camera_policy=camera_basis_for_reference_pose_v1(policy)
    require_conditioning_camera_basis_v1(virtual_cameras,policy=camera_policy,view_order=NATIVE_VIEW_ORDER_V1)
    # Stage B receives the full canonical front, with the existing white
    # compositing convention. TRELLIS receives the actual predicted RGBA.
    # Do not use the B RGB transport alpha as a TRELLIS mask.
    bgen=torch.Generator(device=stage_b.pipeline._execution_device).manual_seed(budget.stage_b_seed)
    levels=stage_b.sample_reference(rgb,generator=bgen)
    if type(levels) is not tuple or len(levels)!=3:
        raise ValueError("MATERIAL_SINGLE_REFERENCE_B_LEVELS")
    device=original_rgba.device
    cameras=virtual_cameras.to(device=device)
    banks=[]
    for level,pair in enumerate(levels):
        if (type(pair) is not tuple or len(pair)!=2
                or any(not isinstance(v,torch.Tensor) for v in pair)):
            raise ValueError("MATERIAL_SINGLE_REFERENCE_B_LEVEL_DOMAIN")
        color,normal=(v.detach().to(device=device,dtype=torch.float32) for v in pair)
        # Validate all generated slots using the same image/camera contract,
        # while only full-actor level 0 conditions the existing shared H.
        banks.append(NativeStageBConditioningBankV1(color,normal,cameras,camera_frame_evidence_sha256,
            level=level,camera_basis_policy=camera_policy))
    banks=transport_native_stage_b_levels_v1(tuple(banks))
    rgba,cam,normals=banks[0].tensors()
    state=model.encode_generated_multiview(original_rgba[:,None],None,
        generated_rgba=rgba,generated_cameras=cam,generated_normals=normals,
        generation_checkpoint_sha256=generation_pin,source_binding_sha256=source_binding_sha256,
        **({"conditioning_camera_policy":camera_policy} if camera_policy!=LEGACY_CAMERA_BASIS_V1 else {}))
    if (state.observed_rgba.shape!=original_rgba[:,None].shape
            or not torch.equal(state.observed_rgba,original_rgba[:,None])
            or state.camera_features is not None):
        raise ValueError("MATERIAL_SINGLE_REFERENCE_ORIGINAL_SOURCE_DRIFT")
    upstream=trellis_runtime.produce(original_rgba=original_rgba,
        predicted_canonical_rgba=a,request=trellis_request,output_device=device)
    proposal=upstream.proposal
    if (proposal.source_rgba_sha256!=tensor_pin_v1(original_rgba)
            or upstream.execution_fields.get("canonical_rgba_sha256")!=tensor_pin_v1(a)
            or upstream.execution_fields.get("canonical_generator_sha256")!=stage_a_checkpoint_sha256
            or upstream.execution_fields.get("upstream_execution_qualified") is not False
            or upstream.execution_fields.get("proposal_binding")!=proposal.binding_fields()):
        raise ValueError("MATERIAL_SINGLE_REFERENCE_TRELLIS_PARENT_DRIFT")
    gen=torch.Generator(device=state.scene_triplanes.device).manual_seed(budget.flow_seed)
    bootstrap=model.propose_record_bind_mechanics_v1(state,proposal,steps=budget.steps,
        max_faces=budget.max_faces,max_steps_per_owner=budget.max_steps_per_owner,
        max_candidate_slots=budget.max_candidate_slots,chunk=budget.chunk,
        generator=gen,canonical_limits=limits,
        executable_constraint_operators=executable_constraint_operators,
        allow_proposal_recovery=budget.allow_proposal_recovery)
    observation=predict_v8_observation_pose_v1(model,bootstrap,
        condition_memory=bootstrap["condition_memory"])
    replay=replay_v8_observation_pose_v1(bootstrap,observation,bootstrap["mechanics"]["hard"][0])
    if not torch.equal(replay,observation.xyz):
        raise ValueError("MATERIAL_SINGLE_REFERENCE_OBSERVATION_REPLAY_DRIFT")
    from dataclasses import asdict
    receipt=dict(schema="RSSvNext.SingleReferenceRecordBootstrap.v2",
        **reference_pose_policy_fields_v8(policy),
        source_binding_sha256=source_binding_sha256,
        original_rgba_sha256=tensor_pin_v1(original_rgba),
        predicted_canonical_rgba_sha256=tensor_pin_v1(a),
        generated_multiview_binding_sha256=generation_pin,
        camera_frame_evidence_sha256=camera_frame_evidence_sha256,
        stage_b_levels=native_stage_b_level_receipts_v1(banks),
        trellis_proposal_binding=proposal.binding_fields(),budget=asdict(budget),
        reference_xyz_sha256=tensor_pin_v1(bootstrap["reference_view"].xyz),
        bind_xyz_sha256=tensor_pin_v1(bootstrap["bind_relation"].xyz),
        faces_sha256=tensor_pin_v1(bootstrap["bind_faces"]),
        hard_skin_sha256=tensor_pin_v1(bootstrap["mechanics"]["hard"]),
        condition_memory_sha256=tensor_pin_v1(bootstrap["condition_memory"]),
        observation_xyz_sha256=tensor_pin_v1(observation.xyz),
        observation_matrices_sha256=tensor_pin_v1(observation.matrices),
        original_observation_count=1,generated_view_count=6,
        generated_views_as_original_source=False,source_camera_calibrated=False,
        source_geometry_qualified=False,compiler_admission=False,
        final_edit_selected=False)
    if "bootstrap_recovery" in bootstrap:receipt["bootstrap_recovery"]=bootstrap["bootstrap_recovery"]
    return dict(state=state,upstream=upstream,bootstrap=bootstrap,
        observation_pose=observation,generated_level_banks=tuple(banks),
        receipt=receipt,mesh_candidate=None,
        authority="UNQUALIFIED_SINGLE_REFERENCE_RECORD_BOOTSTRAP")


@torch.no_grad()
def finalize_single_reference_record_v1(model,candidate,*,search_budget,max_choices,
        max_delta,max_faces,max_candidate_faces,max_steps_per_owner,
        reference_cycle_limit,rigid_local_offset_limit,executable_constraint_operators):
    """Run the learned edit policy without native costs, then fresh AXIS/MIRA.

    KEEP is the learned choice to keep the TRELLIS proposal, not a bypass
    returning the free-record bootstrap. The selected topology is always
    re-evaluated, even if no edit is selected. The receipt pins tensor bytes
    and lineage; it does not establish independent compiler admission.
    """
    from dataclasses import asdict
    from .native_material_training_v1 import evaluate_record_edit_alternatives_v1
    from .material_record_search_v1 import MaterialEditSearchBudgetV1
    from .attachment_face_correspondence_v1 import axis_sequence_digest_v1
    from .material_bind_relation_v1 import require_generated_bind_replay_v1
    if (model.training or model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or type(candidate) is not dict
            or candidate.get("authority")!="UNQUALIFIED_SINGLE_REFERENCE_RECORD_BOOTSTRAP"
            or type(search_budget) is not MaterialEditSearchBudgetV1):
        raise ValueError("MATERIAL_SINGLE_REFERENCE_FINALIZE_DOMAIN")
    if any(type(v) is not int or v<1 for v in (max_choices,max_faces,max_candidate_faces,max_steps_per_owner)):
        raise ValueError("MATERIAL_SINGLE_REFERENCE_FINALIZE_BUDGET")
    state=candidate["state"]; proposal=candidate["upstream"].proposal
    bootstrap=candidate["bootstrap"]; receipt=candidate["receipt"]
    expected=dict(schema="RSSvNext.SingleReferenceRecordBootstrap.v2",
        stage_b_levels=native_stage_b_level_receipts_v1(candidate["generated_level_banks"]),
        original_observation_count=1,compiler_admission=False,final_edit_selected=False,
        original_rgba_sha256=tensor_pin_v1(state.observed_rgba[:,0]),
        trellis_proposal_binding=proposal.binding_fields(),
        reference_xyz_sha256=tensor_pin_v1(bootstrap["reference_view"].xyz),
        bind_xyz_sha256=tensor_pin_v1(bootstrap["bind_relation"].xyz),
        faces_sha256=tensor_pin_v1(bootstrap["bind_faces"]),
        hard_skin_sha256=tensor_pin_v1(bootstrap["mechanics"]["hard"]),
        condition_memory_sha256=tensor_pin_v1(bootstrap["condition_memory"]))
    if (state.observed_rgba.shape[1]!=1 or bootstrap["state"] is not state
            or receipt.get("bootstrap_recovery")!=bootstrap.get("bootstrap_recovery")
            or any(receipt.get(k)!=v for k,v in expected.items())):
        raise ValueError("MATERIAL_SINGLE_REFERENCE_FINALIZE_PARENT_DRIFT")
    limits=dict(reference_cycle=reference_cycle_limit,rigid_local_offset=rigid_local_offset_limit)
    validate_generated_bind_limits_v1(limits)
    decision,outcomes=evaluate_record_edit_alternatives_v1(model,state,proposal,bootstrap,None,
        min_singular_value=None,max_choices=max_choices,max_delta=max_delta,
        max_faces=max_faces,max_candidate_faces=max_candidate_faces,max_steps_per_owner=max_steps_per_owner,
        executable_constraint_operators=executable_constraint_operators,
        search_budget=search_budget,inference_only=True)
    if len(outcomes)!=1:
        raise ValueError("MATERIAL_SINGLE_REFERENCE_FINALIZE_OUTCOME_COUNT")
    outcome=outcomes[0]; surface=decision.selected.surface
    if outcome["surface"] is not surface or not torch.equal(outcome["faces"],surface.retained_faces):
        raise ValueError("MATERIAL_SINGLE_REFERENCE_FINALIZE_SURFACE_DRIFT")
    m=outcome["mechanics"]; bind=outcome["bind_relation"]
    posed,matrices,errors=require_generated_bind_replay_v1(bind,outcome["reference_view"].xyz[0],
        m["joint_xyz"],outcome["reference_basis"],m["hard"][0],m["parents"],limits=limits)
    if not torch.equal(posed,outcome["canonical_xyz"]) or not torch.equal(matrices,outcome["canonical_skin_matrices"]):
        raise ValueError("MATERIAL_SINGLE_REFERENCE_FINALIZE_REFERENCE_DRIFT")
    observation=predict_v8_observation_pose_v1(model,outcome,condition_memory=outcome["condition_memory"])
    replay=replay_v8_observation_pose_v1(outcome,observation,m["hard"][0])
    if not torch.equal(replay,observation.xyz):
        raise ValueError("MATERIAL_SINGLE_REFERENCE_FINALIZE_OBSERVATION_DRIFT")
    from .factory_reference_layer_bank_v1 import digest_json
    final_receipt=dict(schema="RSSvNext.SingleReferenceRecordEditCandidate.v1",
        bootstrap_receipt_sha256=digest_json(receipt),proposal_binding=proposal.binding_fields(),
        coordinate_space=surface.coordinate_space,search_budget=asdict(search_budget),
        realization_count=decision.realized_nodes,stop_reason=decision.stop_reason,
        decision_trace=list(decision.trace),actions=[asdict(c) for c in decision.selected.actions],
        plan=asdict(decision.selected.plan),max_choices=max_choices,max_delta=max_delta,
        max_faces=max_faces,max_candidate_faces=max_candidate_faces,max_steps_per_owner=max_steps_per_owner,
        executable_constraint_operators=list(executable_constraint_operators),
        replay_limits=limits,replay_errors={k:float(v) for k,v in errors.items()},
        edit_delta_sha256=tensor_pin_v1(decision.selected.delta),
        surface_tensor_sha256={k:tensor_pin_v1(v) for k,v in dict(
            reference_bank_xyz=surface.bank.xyz,reference_bank_features=surface.bank.features,
            record_features=surface.bank.record_features,record_offsets=surface.bank.offsets,
            vertex_lineage=surface.vertex_lineage,face_lineage=surface.face_lineage,
            original_corner_ids=surface.original_corner_ids,faces=surface.retained_faces,
            reference_xyz=outcome["reference_view"].xyz,bind_xyz=bind.xyz,
            bind_joint_xyz=bind.joint_xyz,bind_joint_basis=bind.joint_basis,
            reference_joint_xyz=m["joint_xyz"],reference_basis=outcome["reference_basis"],
            skin=m["hard"],mira_context=m["context"],mira_joint_hidden=m["joints"],
            mira_normals=m["normals"],reference_replay_xyz=posed,reference_skin_matrices=matrices,
            observation_xyz=observation.xyz,observation_matrices=observation.matrices).items()},
        axis_sequence_sha256=axis_sequence_digest_v1(m["seq"]),
        original_observation_count=1,source_camera_calibrated=False,
        source_geometry_qualified=False,compiler_admission=False,
        final_edit_selected=True)
    if "bootstrap_recovery" in bootstrap:final_receipt["bootstrap_recovery"]=bootstrap["bootstrap_recovery"]
    if decision.selected.transaction is not None:
        from .material_edit_transaction_v8 import POLICY,RETIREMENT_POLICY,project_live_surface_v8
        tx=decision.selected.transaction
        final_receipt.update(edit_transaction_policy=RETIREMENT_POLICY if tx.allow_retirement else POLICY,
            transaction_delta_sha256=tensor_pin_v1(decision.selected.packed_transaction_delta()),
            next_face_id=tx.next_face_id)
        if tx.allow_retirement:
            _,ids=project_live_surface_v8(tx.surface)
            final_receipt["transaction_ledger_sha256"]={k:tensor_pin_v1(v) for k,v in dict(
                ledger_features=tx.surface.bank.features,ledger_vertex_lineage=tx.surface.vertex_lineage,
                live_vertex_ids=ids).items()}
    post=decision.selected.post_add_delta
    if post is not None:
        final_receipt["post_add_delta_sha256"]=tensor_pin_v1(post)
    cr=m.get("control_relation")
    if cr is not None:
        from .material_control_relation_v1 import MaterialControlRelationV1
        if type(cr) is not MaterialControlRelationV1:
            raise ValueError("MATERIAL_FINAL_CONTROL_RELATION_TYPE")
        final_receipt["control_relation_sha256"]={k:tensor_pin_v1(v) for k,v in dict(
            control_event_indices=torch.tensor(cr.event_indices,dtype=torch.long),
            control_parent_indices=torch.tensor(cr.parent_indices,dtype=torch.long),
            bind_control_xyz=cr.bind_xyz,reference_control_xyz=cr.reference_xyz,
            reference_control_rotation=cr.reference_rotation).items()}
    return dict(surface=surface,decision=decision,outcome=outcome,observation_pose=observation,
        receipt=final_receipt,receipt_sha256=digest_json(final_receipt),
        mesh_candidate=None,authority="UNQUALIFIED_SINGLE_REFERENCE_RECORD_EDIT_CANDIDATE")
