from __future__ import annotations

"""Native material representation -> frozen coupled flow -> candidate replay.

The registry is external authority. Native AE permission is NOT inferred
from R3 loss-only qualification. The old M* graph is not invoked here.
This is an executable model-stage API, not a production release/admission.
"""
from collections.abc import Mapping
from dataclasses import dataclass,replace
import math
import torch
from torch import Tensor
import torch.nn.functional as F
from models.axis.rig_program_model_v6 import (
    AXISSequenceV6,RigTokenKindV6,qualified_axis_rig_skin_sequence_loss_v6,
)
from compiler.realsas_compiler_core.rig_constraint_schema_v1 import RIG_CONSTRAINT_OPERATOR_IDS_V1
from .native_source_skin_field_v1 import SourceNativeR3SkinFieldTeacherV1
from .native_face_layer_truth_v1 import tensor_sha256_v1
from .humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1,axis_joint_geometry_v1
from .animation_ready_mesh import _normals_indexed
from .skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
from .native_indexed_chain_deformation_v1 import native_indexed_chain_deformation_v1
from .native_indexed_authored_pose_v1 import native_indexed_authored_pose_loss_v1
from .training_optimizer_ownership_v1 import qualify_rss_vnext_optimizer_ownership_v1

SCHEMA="RSSvNext.NativeMaterialRepresentationTeacher.v2"
NATIVE_STAGE="NATIVE_MATERIAL_RECONSTRUCTION_V1"
TOKEN_STAGE="NATIVE_MATERIAL_STATIONARY_FSQ_V1"
FLOW_STAGE="IMAGE_CONDITIONED_COUPLED_MATERIAL_FLOW_V1"
EDIT_STAGE="IMAGE_CONDITIONED_COUNTERFACTUAL_MATERIAL_EDIT_V1"
EDIT_OWNERS=("tessa.material_domain.record_edit_policy.",
             "tessa.material_domain.record_pose_bridge.fuse.")
OBSERVATION_POSE_STAGE="IMAGE_CONDITIONED_NATIVE_OBSERVATION_POSE_V1"
OBSERVATION_POSE_OWNERS=("tessa.material_domain.record_pose_bridge.read.",
                         "tessa.material_domain.record_pose_bridge.pose.",
                         "tessa.material_domain.record_pose_bridge.pose_context.")


def native_material_reference_mechanics_candidate_v1(model,*,out,sequence,control,
        predicted_pivots,parents,skin,area,bind_target,reference_target,native_core=None):
    """Actual bind and AXIS owners, current indexed skin output, loss-only targets.

    Component of the future admitted native objective, not a replacement
    for source admission or the full topology/FSQ/appearance objective.
    The source must be independently reviewed in the exact joint/vertex order.
    """
    from .material_bind_relation_v1 import native_bind_relation_terms_v1
    from .material_record_pose_v1 import native_reference_trs_terms_v1
    if not getattr(model.cfg,"material_native_local_trs_readout",False):
        raise ValueError("MATERIAL_NATIVE_TRS_CAPABILITY_REQUIRED")
    if type(bind_target) is not dict or set(bind_target)!={"bind_xyz","bind_parameters"}:
        raise ValueError("MATERIAL_NATIVE_TRS_BIND_TARGET_FIELDS")
    if native_core is None:
        bind=model.tessa.material_domain.record_bind_relation.decode_native(out,predicted_pivots)
        pose=model.axis.read_native_reference_sequence_v1(sequence,control,parents)
    else:
        if (native_core["parents"]!=parents or native_core["joint_xyz"] is not predicted_pivots
                or not native_core["fit_parent_addresses"]):
            raise ValueError("MATERIAL_FACTORIZED_NATIVE_FIT_CORE_DRIFT")
        bind=native_core["bind_relation"];pose=native_core["pose"]
    terms=native_bind_relation_terms_v1(bind,bind_xyz=bind_target["bind_xyz"].detach(),
        bind_parameters=bind_target["bind_parameters"].detach(),area=area)
    replay=native_reference_trs_terms_v1(bind,pose,parents=parents,skin=skin,
        reference_xyz=out.xyz[0],reference_joints=predicted_pivots,target=reference_target,area=area)
    return dict(bind_relation=bind,pose=pose,replay=replay,terms={**terms,**replay["terms"]},
                authority="NATIVE_REFERENCE_TRS_MECHANICS_COMPONENT_NOT_ADMITTED")



def native_trs_diagnostic_review_fields_v1(*,record,payload,sequence,adapter,
        fit_state_ids,holdout_state_ids,actor_domain_sha256=None,
        structural_binding_sha256=None,
        axis_role_binding_sha256=None,
        appearance_binding_sha256=None,
        slr_role_binding_sha256=None,
        parent_control_binding_sha256=None,
        attachment_response_binding_sha256=None,
        slr_instance_binding_sha256=None):
    """Identity assembly only; the native supervision verifier replays every owner."""
    from .attachment_face_correspondence_v1 import axis_sequence_digest_v1
    expected=dict(schema="BUSTED.NativeTRSCodecDiagnosticReview.v1",
        binder_sha256=record.candidate_sha256,source_asset_sha256=record.source_asset_sha256,
        witness_sha256=payload["witness"].receipt_sha256(),skin_sha256=tensor_sha256_v1(payload["skin"]),
        sequence_sha256=axis_sequence_digest_v1(sequence),adapter_sha256=adapter.sha256(),
        fit_state_ids=list(fit_state_ids),holdout_state_ids=list(holdout_state_ids))
    if actor_domain_sha256 is not None:
        expected.update(schema="BUSTED.NativeActorTRSCodecDiagnosticReview.v1",
            actor_domain_sha256=actor_domain_sha256,
            actor_sample_binding_sha256=payload["actor_scope"]["sample_binding_sha256"])
    if structural_binding_sha256 is not None:
        expected.update(schema="BUSTED.NativeBoundActorTRSCodecDiagnosticReview.v1",
            structural_binding_sha256=structural_binding_sha256)
    if axis_role_binding_sha256 is not None:
        expected.update(schema="BUSTED.NativeBoundActorTRSPositiveRoleDiagnosticReview.v1",
            axis_role_binding_sha256=axis_role_binding_sha256)
    if appearance_binding_sha256 is not None:
        expected.update(schema="BUSTED.NativeBoundActorTRSAppearanceDiagnosticReview.v1",
            appearance_binding_sha256=appearance_binding_sha256)
    if slr_role_binding_sha256 is not None:
        expected.update(schema="BUSTED.NativeBoundActorTRSSLRRoleDiagnosticReview.v1",
            slr_role_binding_sha256=slr_role_binding_sha256)
    if parent_control_binding_sha256 is not None:
        expected.update(schema="BUSTED.NativeBoundActorTRSParentControlDiagnosticReview.v1",
            parent_control_binding_sha256=parent_control_binding_sha256)
    if attachment_response_binding_sha256 is not None:
        expected.update(schema="BUSTED.NativeBoundActorTRSAttachmentResponseDiagnosticReview.v1",
            attachment_response_binding_sha256=attachment_response_binding_sha256)
    if slr_instance_binding_sha256 is not None:
        expected.update(schema="BUSTED.NativeBoundActorTRSSLRInstanceDiagnosticReview.v1",
            slr_instance_binding_sha256=slr_instance_binding_sha256)
    return expected


def bind_native_trs_diagnostic_supervision_v1(config,*,record,payload,sequence,
        adapter,review,fit_state_ids,holdout_state_ids,weights=None,seed=0,
        negative_budget=262144,raw_candidate=None,structural_binding=None,
        expected_structural_binding_sha256=None,axis_role_evidence=None,
        axis_role_binding=None,expected_axis_role_binding_sha256=None,
        appearance_measurement_receipt=None,appearance_measurement_samples=None,
        expected_appearance_evidence_sha256=None,appearance_binding=None,
        expected_appearance_binding_sha256=None,retained_appearance_samples=None,slr_role_binding_evidence=None,
        parent_control_binding_evidence=None,attachment_response_binding_evidence=None,
        slr_instance_binding_evidence=None):
    """Verify existing native target owners using config and data, without a neural model.

    Return replayed transient tensors and evidence for the existing diagnostic
    objective. This is not a registry receipt or a training admission.
    """
    from tools.truth_foundry.native_trs_record_v1 import NativeTRSRecordV1
    from .material_canonical_frame_v1 import CanonicalGridAdapterV1,canonical_axis_bins_v1
    from .attachment_face_correspondence_v1 import axis_sequence_digest_v1
    if (type(record) is not NativeTRSRecordV1 or type(payload) is not dict
            or type(review) is not dict or not isinstance(adapter,CanonicalGridAdapterV1)
            or not getattr(config,"material_native_local_trs_readout",False)
            or type(seed) is not int or seed<0
            or type(negative_budget) is not int or negative_budget<1):
        raise ValueError("MATERIAL_NATIVE_TRS_DIAGNOSTIC_DOMAIN")
    config.validate()
    policy=config.material_record_policy_v1()
    if policy is None or policy.coordinate_space!="ANATOMICAL_REFERENCE_V1":
        raise ValueError("MATERIAL_NATIVE_TRS_DIAGNOSTIC_POLICY")
    if weights is None:
        weights=NativeTRSDiagnosticWeightsV1()
    if type(weights) is not NativeTRSDiagnosticWeightsV1:
        raise ValueError("MATERIAL_NATIVE_TRS_DIAGNOSTIC_WEIGHTS")
    weights.validate()
    w=payload["witness"];gt=payload["skin"]
    from tools.truth_foundry.native_actor_trs_payload_candidate_v1 import resolve_native_trs_candidate_targets_v1
    bound=None
    if any(x is not None for x in (raw_candidate,structural_binding,expected_structural_binding_sha256)):
        from tools.truth_foundry.native_trs_structural_binding_candidate_v1 import verify_native_trs_structural_binding_candidate_v1
        bound=verify_native_trs_structural_binding_candidate_v1(
            raw_candidate,record,payload,policy=policy,
            identity=structural_binding,expected_binding_sha256=expected_structural_binding_sha256)
        targets,actor_domain=bound["reference_targets"],bound["actor_domain"]
    else:
        targets,actor_domain=resolve_native_trs_candidate_targets_v1(record,payload)
    role_binding=None
    if any(x is not None for x in (axis_role_evidence,axis_role_binding,expected_axis_role_binding_sha256)):
        if bound is None:
            raise ValueError("MATERIAL_NATIVE_TRS_ROLE_STRUCTURAL_BINDING_REQUIRED")
        from tools.truth_foundry.native_axis_positive_role_candidate_v1 import verify_native_axis_positive_role_candidate_v1
        role_binding=verify_native_axis_positive_role_candidate_v1(
            raw_candidate,record,structural_binding=structural_binding,
            expected_structural_binding_sha256=expected_structural_binding_sha256,
            evidence=axis_role_evidence,identity=axis_role_binding,
            expected_binding_sha256=expected_axis_role_binding_sha256)
        from .busted_humanoid_taxonomy_v2 import ROLE_NAMES_V2
        if tuple(config.humanoid_body_template_joint_names)!=ROLE_NAMES_V2:
            raise ValueError("MATERIAL_NATIVE_TRS_ROLE_TAXONOMY_DRIFT")
    parent_control_binding=None
    if parent_control_binding_evidence is not None:
        if (bound is None or role_binding is None
                or type(parent_control_binding_evidence) is not dict
                or set(parent_control_binding_evidence)!={"frame_identity","expected_frame_motion_sha256",
                    "identity","arrays","expected_binding_sha256"}):
            raise ValueError("MATERIAL_NATIVE_TRS_PARENT_CONTROL_BINDING_DOMAIN")
        from tools.truth_foundry.native_axis_parent_control_binding_v1 import verify_native_parent_control_target_v1
        parent_control_binding=verify_native_parent_control_target_v1(record,
            structural_sha256=bound["binding_sha256"],role_binding=role_binding,
            **parent_control_binding_evidence)
    attachment_response_binding=None
    if attachment_response_binding_evidence is not None:
        if (bound is None or type(attachment_response_binding_evidence) is not dict
                or set(attachment_response_binding_evidence)!={"identity","arrays","expected_binding_sha256"}):
            raise ValueError("MATERIAL_NATIVE_TRS_ATTACHMENT_RESPONSE_BINDING_DOMAIN")
        from tools.truth_foundry.native_attachment_response_candidate_v1 import verify_native_attachment_response_target_v1
        attachment_response_binding=verify_native_attachment_response_target_v1(
            record,structural=bound,**attachment_response_binding_evidence)
    appearance_evidence=None
    common_appearance=(expected_appearance_evidence_sha256,appearance_binding,expected_appearance_binding_sha256)
    measurement=(appearance_measurement_receipt,appearance_measurement_samples)
    if any(x is not None for x in (*common_appearance,*measurement,retained_appearance_samples)):
        if (bound is None or any(x is None for x in common_appearance)
                or (retained_appearance_samples is None and any(x is None for x in measurement))
                or (retained_appearance_samples is not None and any(x is not None for x in measurement))):
            raise ValueError("MATERIAL_NATIVE_TRS_APPEARANCE_STRUCTURAL_BINDING_REQUIRED")
        appearance_evidence=dict(raw_candidate=raw_candidate,structural_identity=structural_binding,
            expected_structural_binding_sha256=expected_structural_binding_sha256,
            expected_evidence_sha256=expected_appearance_evidence_sha256,identity=appearance_binding,
            expected_binding_sha256=expected_appearance_binding_sha256)
        if retained_appearance_samples is None:
            appearance_evidence.update(measurement_receipt=appearance_measurement_receipt,
                measurement_samples=appearance_measurement_samples)
        else:
            appearance_evidence["retained_scoped_samples"]=retained_appearance_samples
    slr_binding=None
    if slr_role_binding_evidence is not None:
        if (bound is None or policy.coordinate_space!='ANATOMICAL_REFERENCE_V1'
                or getattr(config,"material_slr_policy","E2_DIRECT_SUPERVISION")!="E2_DIRECT_SUPERVISION"
                or type(slr_role_binding_evidence) is not dict
                or set(slr_role_binding_evidence)!={"carrier_review","expected_carrier_review_sha256",
                    "role_review","expected_role_review_sha256","identity","expected_binding_sha256"}):
            raise ValueError("MATERIAL_NATIVE_TRS_SLR_BINDING_DOMAIN")
        from tools.truth_foundry.native_trs_slr_role_binding_candidate_v1 import verify_native_trs_slr_role_binding_candidate_v1
        slr_binding=verify_native_trs_slr_role_binding_candidate_v1(raw_candidate,record,payload,
            policy=policy,structural_identity=structural_binding,
            expected_structural_binding_sha256=expected_structural_binding_sha256,
            **slr_role_binding_evidence)
    instance_binding=None
    if slr_instance_binding_evidence is not None:
        if (bound is None or policy.coordinate_space!='ANATOMICAL_REFERENCE_V1'
                or getattr(config,"material_slr_policy","E2_DIRECT_SUPERVISION")!="E2_DIRECT_SUPERVISION"
                or type(slr_instance_binding_evidence) is not dict
                or set(slr_instance_binding_evidence)!={"review","expected_review_sha256",
                    "identity","expected_binding_sha256"}):
            raise ValueError("MATERIAL_NATIVE_TRS_SLR_INSTANCE_BINDING_DOMAIN")
        from tools.truth_foundry.native_trs_slr_role_binding_candidate_v1 import verify_native_slr_instance_binding_candidate_v1
        instance_binding=verify_native_slr_instance_binding_candidate_v1(record,bound,**slr_instance_binding_evidence)
    sequence.validate(config.axis_config())
    expected=native_trs_diagnostic_review_fields_v1(record=record,payload=payload,
        sequence=sequence,adapter=adapter,fit_state_ids=fit_state_ids,holdout_state_ids=holdout_state_ids,
        actor_domain_sha256=actor_domain["domain_sha256"] if actor_domain is not None else None,
        structural_binding_sha256=bound["binding_sha256"] if bound is not None else None,
        axis_role_binding_sha256=role_binding["binding_sha256"] if role_binding is not None else None,
        appearance_binding_sha256=expected_appearance_binding_sha256 if appearance_evidence is not None else None,
        slr_role_binding_sha256=slr_binding["binding_sha256"] if slr_binding is not None else None,
        parent_control_binding_sha256=parent_control_binding["binding_sha256"] if parent_control_binding is not None else None,
        attachment_response_binding_sha256=attachment_response_binding["binding_sha256"] if attachment_response_binding is not None else None,
        slr_instance_binding_sha256=instance_binding["binding_sha256"] if instance_binding is not None else None)
    if review!=expected:
        raise ValueError("MATERIAL_NATIVE_TRS_DIAGNOSTIC_REVIEW_DRIFT")
    # A disjoint state split is explicit, not sampled from the fit states at
    # evaluation time. This is within-actor pose holdout, not actor holdout.
    available=set(record.motion_state_ids)
    fit=set(fit_state_ids);holdout=set(holdout_state_ids)
    if (type(fit_state_ids) is not tuple or type(holdout_state_ids) is not tuple
            or len(fit)!=len(fit_state_ids) or len(holdout)!=len(holdout_state_ids)
            or fit&holdout or fit|holdout!=available
            or (available and (not fit or not holdout))):
        raise ValueError("MATERIAL_NATIVE_TRS_STATE_SPLIT")
    parents=record.parents;j=len(parents)
    kind=sequence.kind_ids[0];jp=torch.where(kind==int(RigTokenKindV6.JOINT))[0]
    fp=torch.where(kind==int(RigTokenKindV6.FRAME))[0]
    owners=sequence.pointer_a[0,fp]
    # Structural-only candidate. No absence label or invented control is
    # qualified; positive anatomical role supervision is a separate review.
    foreign=(RigTokenKindV6.CONTROL,RigTokenKindV6.CONTROL_TARGET,RigTokenKindV6.CHAIN,
             RigTokenKindV6.CONSTRAINT,RigTokenKindV6.CONSTRAINT_INPUT,
             RigTokenKindV6.CONSTRAINT_OUTPUT,RigTokenKindV6.ANCHOR)
    if (sequence.kind_ids.shape[0]!=1 or not bool(sequence.attention_mask.all())
            or len(jp)!=j or tuple(sequence.pointer_a[0,jp].tolist())!=parents
            or len(fp)!=j or not torch.equal(owners.sort().values,torch.arange(j,device=kind.device))
            or (role_binding is None and bool((sequence.pointer_b[0,jp]>=0).any()))
            or bool(sequence.dof_masks.any()) or bool(sequence.scalar_params.any())
            or any(bool((kind==int(k)).any()) for k in foreign)
            or bool((sequence.skin_code_ids[kind[None]==int(RigTokenKindV6.SKIN_CODE)]!=0).any())):
        raise ValueError("MATERIAL_NATIVE_TRS_DIAGNOSTIC_STRUCTURAL_SEQUENCE")
    cfg=config.axis_config()
    expected_bins=canonical_axis_bins_v1(targets["reference_joints"],adapter,
        coord_min=cfg.coord_min,coord_max=cfg.coord_max,coord_bins=cfg.coord_bins)
    adapter.require_support(targets["reference_xyz"])
    if not torch.equal(sequence.coord_indices[0,jp],expected_bins):
        raise ValueError("MATERIAL_NATIVE_TRS_DIAGNOSTIC_PIVOT_ADDRESS")
    order=fp[owners.argsort()]
    frames=sequence.frame_6d[0,order];dof=sequence.dof_masks[0,order]
    roles=sequence.pointer_b[0,jp]
    frame_known=None;frame_supervision=None
    if bound is not None:
        # Bound structural route has no independently reviewed per-joint
        # semantic FRAME target. Zero is an unknown payload, never SO(3).
        frame_known=torch.zeros(j,dtype=torch.bool,device=kind.device)
        frame_supervision=torch.zeros_like(sequence.kind_ids,dtype=torch.bool)
        if bool(sequence.frame_6d.any()):
            raise ValueError("MATERIAL_NATIVE_TRS_UNKNOWN_FRAME_DOMAIN")
        if role_binding is not None:
            expected_roles=torch.as_tensor(role_binding["role_ids"],device=roles.device)
            if not torch.equal(roles,expected_roles):
                raise ValueError("MATERIAL_NATIVE_TRS_BOUND_ROLE_DRIFT")
    return dict(weights=weights,
        w=w,
        gt=gt,
        bound=bound,
        targets=targets,
        actor_domain=actor_domain,
        role_binding=role_binding,
        parent_control_binding=parent_control_binding,
        attachment_response_binding=attachment_response_binding,
        appearance_evidence=appearance_evidence,
        slr_binding=slr_binding,
        instance_binding=instance_binding,
        parents=parents,
        j=j,
        frames=frames,
        dof=dof,
        roles=roles,
        frame_known=frame_known,
        frame_supervision=frame_supervision)


def native_material_trs_diagnostic_objective_v1(model,*,record,payload,sequence,
        adapter,review,fit_state_ids,holdout_state_ids,weights=None,seed=0,
        negative_budget=262144,raw_candidate=None,structural_binding=None,
        expected_structural_binding_sha256=None,axis_role_evidence=None,
        axis_role_binding=None,expected_axis_role_binding_sha256=None,
        appearance_measurement_receipt=None,appearance_measurement_samples=None,
        expected_appearance_evidence_sha256=None,appearance_binding=None,
        expected_appearance_binding_sha256=None,retained_appearance_samples=None,slr_role_binding_evidence=None,
        parent_control_binding_evidence=None,attachment_response_binding_evidence=None,
        slr_instance_binding_evidence=None):
    """Exercise the actual native codec/AXIS/MIRA owners before admission.

    Not a new model or a production training entry point. Explicit candidate
    source pins are required; unknown semantic FRAME targets are masked.
    Positive role and base-color appearance candidates are independently
    replayed when supplied. Explicit reviewed SLR roles can also be replayed;
    Reviewed instance pairs are independently replayed when supplied;
    visibility and full controls remain independently gated.
    No old rigid chain or copied source inverse bind is used for motion loss.
    """
    from .native_indexed_authored_pose_v1 import native_trs_authored_pose_loss_v1
    from types import SimpleNamespace
    codec=model.tessa.material_domain
    if not codec.training or codec.flow.training or not model.mira.codec.training or not model.axis.training:
        raise ValueError("MATERIAL_NATIVE_TRS_DIAGNOSTIC_STAGE")
    verified=bind_native_trs_diagnostic_supervision_v1(model.cfg,
        record=record,
        payload=payload,
        sequence=sequence,
        adapter=adapter,
        review=review,
        fit_state_ids=fit_state_ids,
        holdout_state_ids=holdout_state_ids,
        weights=weights,
        seed=seed,
        negative_budget=negative_budget,
        raw_candidate=raw_candidate,
        structural_binding=structural_binding,
        expected_structural_binding_sha256=expected_structural_binding_sha256,
        axis_role_evidence=axis_role_evidence,
        axis_role_binding=axis_role_binding,
        expected_axis_role_binding_sha256=expected_axis_role_binding_sha256,
        appearance_measurement_receipt=appearance_measurement_receipt,
        appearance_measurement_samples=appearance_measurement_samples,
        expected_appearance_evidence_sha256=expected_appearance_evidence_sha256,
        appearance_binding=appearance_binding,
        expected_appearance_binding_sha256=expected_appearance_binding_sha256,
        retained_appearance_samples=retained_appearance_samples,
        slr_role_binding_evidence=slr_role_binding_evidence,
        parent_control_binding_evidence=parent_control_binding_evidence,
        attachment_response_binding_evidence=attachment_response_binding_evidence,
        slr_instance_binding_evidence=slr_instance_binding_evidence)
    return _execute_verified_native_trs_diagnostic_v1(model,record=record,payload=payload,
        sequence=sequence,adapter=adapter,verified=verified,fit_state_ids=fit_state_ids,
        seed=seed,negative_budget=negative_budget)


def native_material_projected_trs_diagnostic_objective_v1(model,*,source_invocation,
        projection_review_bytes,expected_projection_review_byte_sha256,
        expected_projected_binding_sha256,axis3_review=None,stationary_capture=False):
    """Actual native objective on the independently pinned projected graph.

    Reconstruct all CPU owner receipts; do not accept caller-supplied projected
    tensors or pretend the projection is a new NativeTRSRecordV1. Device
    transfer happens only after exact source and projection verification.
    Diagnostic forward/backward only, never an admission or optimizer API.
    """
    if type(stationary_capture) is not bool:
        raise ValueError("MATERIAL_PROJECTED_STATIONARY_CAPTURE_POLICY")
    from dataclasses import asdict
    import numpy as np
    from tools.truth_foundry.native_factory_objective_v8 import prepare_factory_projected_native_trs_candidate_v8
    from .factory_reference_layer_bank_v1 import digest_json
    from .material_canonical_frame_v1 import CanonicalGridAdapterV1
    from .native_face_layer_truth_v1 import NativeFaceGeometryCandidateV1
    if source_invocation["profile"].get("config_sha256")!=digest_json(asdict(model.cfg)):
        raise ValueError("MATERIAL_PROJECTED_CONFIG_PIN")
    if (type(expected_projected_binding_sha256) is not str
            or len(expected_projected_binding_sha256)!=64):
        raise ValueError("MATERIAL_PROJECTED_EXTERNAL_PIN")
    p=prepare_factory_projected_native_trs_candidate_v8(config=model.cfg,
        source_invocation=source_invocation,projection_review_bytes=projection_review_bytes,
        expected_projection_review_byte_sha256=expected_projection_review_byte_sha256)
    if p["binding_sha256"]!=expected_projected_binding_sha256:
        raise ValueError("MATERIAL_PROJECTED_BINDING_DRIFT")
    if axis3_review is not None:
        if not model.axis.config.native_graph_structure_categories:
            raise ValueError("MATERIAL_PROJECTED_AXIS3_POLICY")
        from tools.truth_foundry.native_factory_objective_v8 import prepare_factory_axis3_review_candidate_v8
        if (type(axis3_review) is not dict or set(axis3_review)-{
                "actor","ledger_bytes","expected_ledger_sha256","split_native_nodes",
                "reviewed_body_updates","expected_review_sha256"} or not {
                "actor","ledger_bytes","expected_ledger_sha256","expected_review_sha256"}.issubset(axis3_review)):
            raise ValueError("MATERIAL_PROJECTED_AXIS3_REVIEW_INPUT")
        ev=dict(axis3_review);pin=ev.pop("expected_review_sha256")
        review=prepare_factory_axis3_review_candidate_v8(config=model.cfg,bound=p,**ev)
        if review["review_sha256"]!=pin:
            raise ValueError("MATERIAL_PROJECTED_AXIS3_REVIEW_PIN")
        p=dict(p,axis3_review_candidate=review)
    if stationary_capture:
        # Explicit frozen CPU endpoint extraction, never a trainer step.
        from .native_dual_coupled_stationary_v1 import _frozen_pin
        pin=_frozen_pin(model)
        with torch.no_grad():
            result=_execute_projected_native_trs_bound_v1(model,source_invocation,p,
                stationary_capture=True)
        if _frozen_pin(model)!=pin or "native_dual_snapshot_inputs" not in result:
            raise ValueError("MATERIAL_PROJECTED_STATIONARY_CAPTURE_DRIFT")
        result["native_dual_coupled_state_pin"]=pin
        return result
    return _execute_projected_native_trs_bound_v1(model,source_invocation,p)


def _execute_projected_native_trs_bound_v1(model,source_invocation,p,*,sampling_seed=None,
        post_graph_role_v81=False,stationary_capture=False,parent_margin_v94=False):
    """Shared execution after the caller's exact F16/projection gate.

    Diagnostic uses the pinned source seed. The separately reviewed native
    pilot may choose only the sampling window, never change the fit split,
    source profile, targets, capacity or numeric projection. A separate
    reviewed combined plan can opt into the isolated post-graph role head.
    """
    import numpy as np
    from .material_canonical_frame_v1 import CanonicalGridAdapterV1
    from .native_face_layer_truth_v1 import NativeFaceGeometryCandidateV1
    inputs=source_invocation["objective_inputs"];rec=inputs["record"];v=dict(p["source_verified"])
    if sampling_seed is not None and (type(sampling_seed) is not int or sampling_seed<0):
        raise ValueError("MATERIAL_PROJECTED_SAMPLING_SEED")
    w=v["w"];a=p["projection"]["arrays"];ch=p["channels"]
    if type(w) is not NativeFaceGeometryCandidateV1:
        raise ValueError("MATERIAL_PROJECTED_GEOMETRY_REQUIRED")
    # Verify appearance under its original, immutable source witness before
    # moving the already verified target to the execution device.
    appearance=None
    if v["appearance_evidence"] is not None:
        from tools.truth_foundry.native_trs_appearance_binding_candidate_v1 import verify_native_trs_appearance_binding_candidate_v1
        ev=dict(v["appearance_evidence"]);raw=ev.pop("raw_candidate")
        appearance=verify_native_trs_appearance_binding_candidate_v1(raw,rec,inputs["payload"],
            policy=model.cfg.material_record_policy_v1(),**ev)
    device=next(model.axis.parameters()).device
    def move(x):
        if isinstance(x,Tensor):return x.detach().to(device=device)
        if type(x) is dict:return {k:move(z) for k,z in x.items()}
        return x
    def move_dataclass(x):
        return replace(x,**{k:move(z) for k,z in vars(x).items() if isinstance(z,Tensor)})
    w=move_dataclass(w);seq=move_dataclass(p["sequence"])
    ad=p["adapter"];adapter=CanonicalGridAdapterV1(ad.center.to(device),ad.radius_inf,ad.fill)
    targets=move(p["targets"]);gt=move(p["skin"]);parents=targets["parents"];j=len(parents)
    kind=seq.kind_ids[0];jp=kind==int(RigTokenKindV6.JOINT)
    fp=torch.where(kind==int(RigTokenKindV6.FRAME))[0]
    order=fp[seq.pointer_a[0,fp].argsort()]
    roles=seq.pointer_b[0,jp];known=torch.zeros(j,dtype=torch.bool,device=device)
    if not torch.equal(roles,torch.as_tensor(ch["role_ids"],device=device)):
        raise ValueError("MATERIAL_PROJECTED_ROLE_DRIFT")
    ctrl=ch["parent_control_arrays"]
    parent_binding=None
    if v["parent_control_binding"] is not None:
        parent_binding={**v["parent_control_binding"],
            "frame_6d":ctrl["parent_control_frame_6d"],"known":ctrl["control_candidate_mask"],
            "candidate_count":int(ctrl["control_candidate_mask"].sum())}
    elif ctrl:
        raise ValueError("MATERIAL_PROJECTED_UNBOUND_CONTROL_CHANNEL")
    v.update(w=w,gt=gt,targets=targets,parents=parents,j=j,roles=roles,
        frames=seq.frame_6d[0,order],dof=seq.dof_masks[0,order],frame_known=known,
        frame_supervision=torch.zeros_like(seq.kind_ids,dtype=torch.bool),
        parent_control_binding=parent_binding)
    if appearance is not None and appearance["base_target"] is not None:
        appearance={**appearance,"base_target":move_dataclass(appearance["base_target"])}
    projected=dict(binding_sha256=p["binding_sha256"],projection_sha256=p["projection"]["binding_sha256"],
        appearance=appearance,arrays=a)
    if model.axis.config.native_graph_structure_categories:
        review=p.get("axis3_review_candidate")
        if review is not None:
            if review["source_binding_sha256"]!=p["binding_sha256"]:
                raise ValueError("MATERIAL_PROJECTED_AXIS3_SOURCE_DRIFT")
            projected["axis3_review_candidate"]={**review,
                "morphology_targets":move_dataclass(review["morphology_targets"])}
    # The root/reference and attachment sidecars are not inference inputs.
    # Only exact projected fit commands and unplaced XYZ enter pose loss.
    payload={"witness":w,"sample_mask":move(inputs["payload"]["sample_mask"])}
    return _execute_verified_native_trs_diagnostic_v1(model,record=rec,payload=payload,
        sequence=seq,adapter=adapter,verified=v,fit_state_ids=inputs["fit_state_ids"],
        seed=inputs.get("seed",0) if sampling_seed is None else sampling_seed,
        negative_budget=inputs.get("negative_budget",262144),projected=projected,
        post_graph_role_v81=post_graph_role_v81,stationary_capture=stationary_capture,
        parent_margin_v94=parent_margin_v94)


def _execute_verified_native_trs_diagnostic_v1(model,*,record,payload,sequence,adapter,
        verified,fit_state_ids,seed,negative_budget,projected=None,post_graph_role_v81=False,
        stationary_capture=False,parent_margin_v94=False):
    """Shared tensor execution; only the two re-verifying public entries call it."""
    from .native_indexed_authored_pose_v1 import native_trs_authored_pose_loss_v1
    from types import SimpleNamespace
    codec=model.tessa.material_domain
    if (type(parent_margin_v94) is not bool or (parent_margin_v94 and (
            projected is None or not model.axis.config.factorized_native_graph
            or getattr(model.mira,"native_dual_relation",None) is None))):
        raise ValueError("MATERIAL_V94_PROJECTED_GRAPH_PROFILE_REQUIRED")
    if (type(post_graph_role_v81) is not bool or (post_graph_role_v81 and
            (projected is None or not model.axis.config.factorized_native_graph
             or getattr(model.mira,"native_dual_relation",None) is None))):
        raise ValueError("MATERIAL_V81_PROJECTED_GRAPH_PROFILE_REQUIRED")
    if type(stationary_capture) is not bool:
        raise ValueError("MATERIAL_PROJECTED_STATIONARY_CAPTURE_POLICY")
    if stationary_capture:
        if (projected is None or not model.axis.config.factorized_native_graph
                or model.mira.native_dual_relation is None or torch.is_grad_enabled()
                or any(m.training for m in model.modules())
                or any(p.requires_grad or p.device.type!="cpu" for p in model.parameters())):
            raise ValueError("MATERIAL_PROJECTED_STATIONARY_CAPTURE_FROZEN_REQUIRED")
    elif not codec.training or codec.flow.training or not model.mira.codec.training or not model.axis.training:
        raise ValueError("MATERIAL_NATIVE_TRS_DIAGNOSTIC_STAGE")
    if (codec.record_codec.policy!=model.cfg.material_record_policy_v1()
            or model.axis.config!=model.cfg.axis_config()
            or ((verified["slr_binding"] is not None or verified["instance_binding"] is not None)
                and codec.record_slr is None)):
        raise ValueError("MATERIAL_NATIVE_TRS_DIAGNOSTIC_MODEL_CONFIG_DRIFT")
    weights,w,gt,bound,targets,actor_domain,role_binding,parent_control_binding,attachment_response_binding,appearance_evidence,slr_binding,instance_binding,parents,j,frames,dof,roles,frame_known,frame_supervision=(verified["weights"],
        verified["w"],
        verified["gt"],
        verified["bound"],
        verified["targets"],
        verified["actor_domain"],
        verified["role_binding"],
        verified["parent_control_binding"],
        verified["attachment_response_binding"],
        verified["appearance_evidence"],
        verified["slr_binding"],
        verified["instance_binding"],
        verified["parents"],
        verified["j"],
        verified["frames"],
        verified["dof"],
        verified["roles"],
        verified["frame_known"],
        verified["frame_supervision"])
    del verified
    cfg=model.axis.config
    geometry_fit_inputs=None
    if projected is None:
        encoded=codec.encode_native_trs_record_candidate_v1(record=record,payload=payload,
            role_ids=roles,frames=frames,dof=dof,frame_known_mask=frame_known,
            **({} if appearance_evidence is None else dict(appearance_binding_evidence=appearance_evidence)))
        verified_appearance=None
        if appearance_evidence is None:
            z,topology=encoded
        else:
            z,topology,verified_appearance=encoded
    else:
        # Same TESSA encoder, bind context and record coupler, with the
        # reverified projected action addresses. No alternate learned owner.
        verified_appearance=projected["appearance"]
        appearance=None if verified_appearance is None else verified_appearance["base_target"]
        xyz=targets["reference_xyz"].to(w.vertices)
        joints=targets["reference_joints"].to(w.vertices)
        pose={k:v.to(w.vertices) for k,v in targets["reference_pose"].items()}
        w.replay_geometry_v1()
        ctx=codec.record_bind_relation.encode_native_context(xyz,joints,w.vertices,
            targets["bind_parameters"].to(w.vertices),reference_pose=pose)
        from .material_record_refinement_v66 import ADDRESS_ANCHORED_REVISION
        capture_geometry=stationary_capture and getattr(codec.record_codec,"revision",None)==ADDRESS_ANCHORED_REVISION
        encoded=codec._encode_record_payload_v1(witness=w,xyz=xyz,bind_context=ctx,
            skin=gt,joint_xyz=joints,parents=torch.tensor(parents,device=xyz.device),
            role_ids=roles,frames=frames,dof=dof,appearance=appearance,geometry_candidate=True,
            capture_prepared=capture_geometry)
        if capture_geometry:z,topology,geometry_fit_inputs=encoded
        else:z,topology=encoded
    if bound is not None:
        from tools.truth_foundry.native_trs_structural_binding_candidate_v1 import native_record_target_fields_v1
        if native_record_target_fields_v1(topology)!=bound["identity"]["channels"]["tessa_record"]["target"]:
            raise ValueError("MATERIAL_NATIVE_TRS_BOUND_TOPOLOGY_DRIFT")
    opened,ah=codec.decode_native_records_v1(z)
    out,terms=codec._native_record_loss_from_opened_v1(opened,ah,topology,w,
        targets["reference_xyz"].to(w.vertices),negative_budget=negative_budget,seed=seed)
    if verified_appearance is not None and verified_appearance["base_target"] is not None:
        from .native_material_appearance_v1 import native_material_appearance_loss_v1
        terms["native_material_appearance"]=native_material_appearance_loss_v1(codec,out,w,verified_appearance["base_target"])
    if slr_binding is not None:
        from .material_slr_v1 import native_material_slr_role_candidate_loss_v1
        role_ids=torch.as_tensor(slr_binding["role_ids"],device=w.faces.device)
        terms.update(native_material_slr_role_candidate_loss_v1(codec.record_slr,out,w,role_ids))
    if instance_binding is not None:
        from .material_slr_v1 import native_material_slr_instance_candidate_loss_v1
        terms.update(native_material_slr_instance_candidate_loss_v1(codec.record_slr,out,w,
            torch.as_tensor(instance_binding["instance_ids"],device=w.faces.device),
            torch.as_tensor(instance_binding["reviewed_pairs"],device=w.faces.device)))
    structure_enabled=bool(cfg.native_graph_structure_categories)
    semantic_context=_material_semantic_context(model,out,w.faces) if structure_enabled else None
    memory=_memory(model,out,w.faces,semantic_context=semantic_context)
    graph_structure=None
    structure_receipt=None
    graph_first=cfg.factorized_native_graph
    graph_joint_hidden=None
    graph_output=None
    axis_role_inputs_v81=None
    core=None
    if graph_first:
        if bound is None or frame_known is None or bool(frame_known.any()):
            raise ValueError("MATERIAL_FACTORIZED_GRAPH_BOUND_STRUCTURAL_REQUIRED")
        core=read_native_factorized_core_v1(model,out,memory,adapter,latent=z,fit_parents=parents)
        graph_output=core["graph_output"]
        graph_joint_hidden=core["joint_hidden"]
        jp=torch.where(sequence.kind_ids[0]==int(RigTokenKindV6.JOINT))[0]
        target_parents=torch.as_tensor(parents,device=jp.device,dtype=torch.long)
        _,axis_loss_parts=model.axis.factorized_native_graph.objective(
            graph_output,sequence.coord_indices[0,jp],target_parents,
            **({"parent_margin_v94":True} if parent_margin_v94 else {}))
        if post_graph_role_v81:
            from .experts.axis.native_post_graph_role_v81 import native_post_graph_role_fit_v81
            nr=len(model.cfg.humanoid_body_template_joint_names)
            if role_binding is None and bool((roles>=0).any()):
                raise ValueError("MATERIAL_V81_UNREVIEWED_ROLE_TARGET")
            loss,axis_role_inputs_v81=native_post_graph_role_fit_v81(
                model.axis.pointer_b_head,graph_joint_hidden,roles,nr)
            if loss is not None:
                axis_loss_parts["body_role_positive_v81_ce"]=loss
        elif role_binding is not None and bool((roles>=0).any()):
            known=roles>=0
            nr=len(model.cfg.humanoid_body_template_joint_names)
            if not nr or bool((roles[known]>=nr).any()):
                raise ValueError("MATERIAL_FACTORIZED_GRAPH_ROLE_DOMAIN")
            # Existing positive-only role classifier, now on the graph row.
            # Unknown rows are not taught to be null/negative.
            logits=model.axis.pointer_b_head(graph_joint_hidden).float()[:, :nr+1]
            axis_loss_parts["body_role_positive_ce"]=F.cross_entropy(logits[known],roles[known]+1)
        if structure_enabled:
            from .native_graph_structure_v1 import native_graph_structure_objective_v1
            review=None if projected is None else projected.get("axis3_review_candidate")
            graph_structure,structure_losses,structure_receipt=native_graph_structure_objective_v1(
                model,graph_output,semantic_context,parents,review)
            axis_loss_parts.update(structure_losses)
        terms["axis"]=sum(axis_loss_parts.values())
        pivots=core["joint_xyz"]
        control=None
    else:
        material_order=tuple(range(j))
        # With zero dropout, share the exact causal forward between the
        # AXIS objective and downstream native mechanics/FSQ. Preserve the
        # historical separate stochastic passes for nonzero-dropout configs.
        share_axis_forward = model.axis.config.dropout == 0.
        axis_result=qualified_axis_rig_skin_sequence_loss_v6(model.axis,memory,sequence,
            material_joint_order=material_order,tokens_per_joint=model.cfg.skin_tokens_per_joint,
            executable_constraint_operators=RIG_CONSTRAINT_OPERATOR_IDS_V1,
            control_intervention_qualified=False,structural_chains_qualified=False,
            control_absence_qualified=False,chain_absence_qualified=False,frame_dof_qualified=False,
            source_body_roles_qualified=role_binding is not None and bool((roles>=0).any()),
            source_body_role_count=len(model.cfg.humanoid_body_template_joint_names) if role_binding is not None else 0,
            source_body_role_positive_only=role_binding is not None and bool((roles>=0).any()),
            skin_codes_qualified=False,frame_supervision_mask=frame_supervision,
            return_conditioning_logits=share_axis_forward)
        terms["axis"]=axis_result[0]
        axis_loss_parts=axis_result[1]
        control=(axis_result[2] if share_axis_forward else
            model.axis(memory,sequence,material_joint_order=material_order))
        del axis_result
    predicted_parent_control=None
    if parent_control_binding is not None and parent_control_binding["candidate_count"]:
        from tools.truth_foundry.native_axis_parent_control_binding_v1 import native_parent_control_candidate_loss_v1
        predicted_parent_control=(model.axis.read_native_parent_control_v1(graph_joint_hidden,parents)
            if graph_first else model.axis.read_native_parent_control_sequence_v1(sequence,control,parents))
        terms["native_parent_control_frame"]=native_parent_control_candidate_loss_v1(
            predicted_parent_control,parent_control_binding)
    if not graph_first:
        pivots,pred_parents=material_predicted_pivots_v1(sequence,cfg,control["coord_logits"],
            canonical_adapter=adapter)
        if pred_parents!=parents:
            raise ValueError("MATERIAL_NATIVE_TRS_DIAGNOSTIC_PARENT_DRIFT")
    # Exactly the existing source FSQ encoder and MIRA hard STE decoder.
    fsq=_native_material_fsq_fit_v1(model,out,sequence,control,
        SimpleNamespace(source_face_witness=w,native_skin=gt),pivots,parents,
        native_incidence_only=projected is not None,graph_joint_hidden=graph_joint_hidden,
        graph_joint_group_ids=None if graph_structure is None else graph_structure["native_joint_group_ids"])
    skin,dense=fsq["skin"],fsq["dense"]
    area=tessa_vertex_surface_mass_v1(w.vertices[None],w.faces)[0]
    terms.update(quantization=fsq["quantization"],
        skin=(fsq["native_dual_loss"] if "native_dual_loss" in fsq else
              native_material_skin_loss_v1(dense[0],skin[0],gt,area)),
        influence=_material_influence_loss(w,dense[0],gt))
    mech=native_material_reference_mechanics_candidate_v1(model,out=out,sequence=sequence,
        control=control,predicted_pivots=pivots,parents=parents,skin=skin[0],area=area,
        bind_target={k:targets[k] for k in ("bind_xyz","bind_parameters")},
        reference_target=targets["reference_pose"],native_core=core)
    terms.update(mech["terms"])
    axis_v77_inputs=None
    if projected is not None and getattr(model.mira,"native_dual_relation",None) is not None:
        from .experts.axis.native_readout_learning_v77 import native_readout_inputs_v77
        # Current forward only: no persisted actor-local SVD or target input.
        axis_v77_inputs=native_readout_inputs_v77(model,fsq["joints"][0],out.articulation_h[0],
            pivots,targets["reference_pose"],targets["bind_parameters"])
    chosen=()
    if fit_state_ids:
        idx=torch.where(payload["sample_mask"].to(w.faces.device))[0]
        cap=min(4096,max(1,4_000_000//j))
        if not len(idx):
            raise ValueError("MATERIAL_NATIVE_TRS_DIAGNOSTIC_SAMPLE_HOLD")
        if len(idx)>cap:
            idx=idx[(torch.arange(cap,device=idx.device)+seed*cap)%len(idx)]
        sf=w.sample_face_ids[idx];tri=w.faces[sf];bary=w.sample_barycentric[idx]
        tx=w.vertices.detach().float()[tri]
        face_area=.5*torch.cross(tx[:,1]-tx[:,0],tx[:,2]-tx[:,0],dim=-1).norm(dim=-1)
        count=torch.bincount(sf,minlength=len(w.faces))
        mass=face_area/count[sf]
        chosen=tuple(fit_state_ids[(seed*8+k)%len(fit_state_ids)]
                     for k in range(min(8,len(fit_state_ids))))
        if projected is None:
            motion=record.authored_targets(chosen,device=w.vertices.device)
        else:
            import numpy as np
            if any(k not in record.motion_state_ids for k in chosen):
                raise ValueError("MATERIAL_PROJECTED_STATE_ADDRESS")
            a=projected["arrays"];ids=[record.state_ids.index(k) for k in chosen]
            tt=lambda k:torch.from_numpy(np.array(a[k][ids],copy=True)).to(w.vertices.device)
            motion=dict(local_trs={k:tt(k) for k in ("translation","rotation6d","logscale")},
                        posed_xyz=tt("posed_xyz"))
        if actor_domain is not None:
            vi=torch.as_tensor(actor_domain["native_vertex_rows"],device=w.vertices.device)
            motion["posed_xyz"]=motion["posed_xyz"][:,vi]
        terms["authored_pose"]=native_trs_authored_pose_loss_v1(bind=mech["bind_relation"],
            predicted_pose=mech["pose"],parents=parents,student_skin=skin[0],
            source_reference={k:targets["reference_pose"][k] for k in ("translation","rotation6d","logscale")},
            source_motion=motion["local_trs"],posed_xyz=motion["posed_xyz"],tri=tri,bary=bary,mass=mass)
    term_weights={k:getattr(weights,k) for k in terms if k not in ("record_multiplicity","record_local_geometry","record_component_balance")}
    if "record_local_geometry" in terms:
        from .material_record_refinement_v66 import NativeRefinedMaterialRecordCodecV66,LOCAL_WEIGHT
        if projected is None or type(codec.record_codec) is not NativeRefinedMaterialRecordCodecV66:
            raise ValueError("V66_PROJECTED_LOCAL_GEOMETRY_OWNER_REQUIRED")
        term_weights["record_local_geometry"]=LOCAL_WEIGHT
    if "record_multiplicity" in terms:
        from .material_hybrid_pair_pointer_v1 import MaterialHybridPairPointerV1
        if projected is None or type(codec.record_pointer) is not MaterialHybridPairPointerV1:
            raise ValueError("MATERIAL_PROJECTED_HYBRID_POINTER_REQUIRED")
        term_weights["record_multiplicity"]=codec.record_pointer.multiplicity_weight
    if "record_component_balance" in terms:
        from .material_hybrid_pair_pointer_v1 import MaterialHybridPairPointerV1
        if (projected is None or type(codec.record_pointer) is not MaterialHybridPairPointerV1
                or not codec.record_pointer.component_balanced):
            raise ValueError("MATERIAL_PROJECTED_COMPONENT_BALANCE_OWNER_REQUIRED")
        term_weights["record_component_balance"]=1. # 0.5 already inside V70 term
    weighted_terms={k:term_weights[k]*v for k,v in terms.items()}
    total=sum(weighted_terms.values())
    if not bool(torch.isfinite(total)):
        raise ValueError("MATERIAL_NATIVE_TRS_DIAGNOSTIC_LOSS_NONFINITE")
    # The exact live, already weighted subterms are exposed for diagnostic
    # gradient attribution, not a second objective or an optimizer policy.
    weighted_axis_parts={k:weights.axis*v for k,v in axis_loss_parts.items()}
    # Preserve the same indexed predicted conditioning. This is a fit-time
    # snapshot invitation, not a generated latent head or a checkpoint mint.
    dual_snapshot={}
    if projected is not None and graph_first and "vertex_latent" in fsq:
        from .attachment_face_correspondence_v1 import axis_sequence_digest_v1
        device=out.xyz.device
        vertices=(torch.arange(out.xyz.shape[1],device=device) if actor_domain is None else
                  torch.as_tensor(actor_domain["native_vertex_rows"],device=device,dtype=torch.long))
        face_rows=(torch.arange(len(w.faces),device=device) if actor_domain is None else
                   torch.as_tensor(actor_domain["native_face_ids"],device=device,dtype=torch.long))
        dual_snapshot=dict(identity=dict(source_asset_sha256=record.source_asset_sha256,
            record_sha256=record.candidate_sha256,projected_binding_sha256=projected["binding_sha256"],
            projection_sha256=projected["projection_sha256"],sequence_sha256=axis_sequence_digest_v1(sequence),
            adapter_sha256=adapter.sha256(),actor_domain_sha256=None if actor_domain is None
            else actor_domain["domain_sha256"]),
            tensors=dict(context=fsq["context"][0],xyz=out.xyz[0],joint_hidden=fsq["joints"][0],
                pivots=pivots,vertex_latent=fsq["vertex_latent"],joint_latent=fsq["joint_latent"],
                faces=w.faces,vertex_rows=vertices,face_rows=face_rows,
                joint_rows=torch.arange(j,device=device),parents=torch.tensor(parents,device=device),
                token_ids=fsq["token_ids"][0]))
    return dict(loss=total,terms=terms,weighted_terms=weighted_terms,
        weighted_axis_parts=weighted_axis_parts,
        loss_weights=term_weights,
        latent=z,decoded=out,skin=skin,mechanics=mech,
        source_fsq_ids=fsq["token_ids"],authored_state_ids=chosen,
        **({"native_dual_latents":(fsq["vertex_latent"],fsq["joint_latent"])}
           if "vertex_latent" in fsq else {}),
        **({"native_dual_snapshot_inputs":dual_snapshot} if dual_snapshot else {}),
        native_record_targets=topology,
        **({"native_geometry_fit_inputs":geometry_fit_inputs} if geometry_fit_inputs is not None else {}),
        **({"native_residual_fit_base":core["native_residual_base"]}
           if stationary_capture and graph_first and "native_residual_base" in core else {}),
        **({"axis_readout_inputs_v77":axis_v77_inputs} if axis_v77_inputs is not None else {}),
        **({"axis_role_inputs_v81":axis_role_inputs_v81} if post_graph_role_v81 else {}),
        **(dict(native_graph_coord_logits=graph_output["coord_logits"],
                native_graph_parent_logits=graph_output["parent_logits"],
                native_graph_readout_policy=model.cfg.material_native_graph_readout_policy,
                native_graph_fit_parent_addresses=True,
                **({} if structure_receipt is None else dict(native_graph_structure_receipt=structure_receipt,
                    native_graph_fit_group_ids=graph_structure["native_joint_group_ids"])))
           if graph_first else dict(axis_conditioning_logits=control["coord_logits"])),
        authority=("NATIVE_TRS_CORE_CODEC_DIAGNOSTIC_NOT_ADMITTED" if projected is None else
            "PROJECTED_NATIVE_TRS_CORE_CODEC_DIAGNOSTIC_NOT_ADMITTED"),
        **({} if projected is None else dict(projected_binding_sha256=projected["binding_sha256"],
            mechanics_projection_sha256=projected["projection_sha256"],
            attachment_world_trials_transported=False,training_admission=False)),
        **({} if slr_binding is None else dict(slr_role_binding_sha256=slr_binding["binding_sha256"],
            slr_role_state=slr_binding["identity"]["role_state"])),
        **({} if slr_binding is None and instance_binding is None else dict(
            slr_instance_state=(slr_binding if instance_binding is None else instance_binding)["identity"]["instance_state"])),
        **({} if instance_binding is None else dict(slr_instance_binding_sha256=instance_binding["binding_sha256"],
            slr_instance_positive_pairs=instance_binding["identity"]["positive_pair_count"],
            slr_instance_negative_pairs=instance_binding["identity"]["negative_pair_count"])),
        **({} if verified_appearance is None else dict(
            appearance_binding_sha256=verified_appearance["binding_sha256"],
            appearance_base_color_state=verified_appearance["identity"]["base_color_state"],
            appearance_diffuse_state=verified_appearance["identity"]["diffuse_state"])),
        **({} if parent_control_binding is None else dict(
            parent_control_binding_sha256=parent_control_binding["binding_sha256"],
            parent_control_candidate_count=parent_control_binding["candidate_count"],
            predicted_parent_control_frame_6d=predicted_parent_control)),
        **({} if attachment_response_binding is None else dict(
            attachment_response_evidence=attachment_response_binding)),
        **({} if role_binding is None else dict(axis_role_binding_sha256=role_binding["binding_sha256"])),
        **({} if bound is None else dict(structural_binding_sha256=bound["binding_sha256"])),
        **({} if actor_domain is None else dict(actor_domain_sha256=actor_domain["domain_sha256"],
             native_vertex_rows=actor_domain["native_vertex_rows"],native_face_ids=actor_domain["native_face_ids"])),
        teacher_admission=False)



def _record_trial_binding_v1(model):
    if getattr(model.cfg,"material_native_local_trs_readout",False):
        # The current material teacher receipt authorizes a rigid bind only.
        # Never admit native affine weights under that receipt.
        raise ValueError("MATERIAL_NATIVE_TRS_TEACHER_CONTRACT_PENDING")
    domain=model.tessa.material_domain
    if domain.record_codec is None:
        return {}
    policy=domain.record_codec.policy
    binding=({"material_coordinate_space":policy.coordinate_space,
              "material_bind_relation_policy":"LEARNED_INDEXED_BIND_DELTA_AND_RIGID_FRAMES_V1",
              "material_slr_policy":getattr(model.cfg,"material_slr_policy","E2_DIRECT_SUPERVISION"),
              "material_control_relation_policy":"LEARNED_CONTROL_BIND_DELTA_REFERENCE_RELATIVE_ROTATION_V1"}
             if policy.coordinate_space=="ANATOMICAL_REFERENCE_V1" else {})
    if binding and getattr(getattr(model,"humanoid_auxiliary_joint_owner",None),"function_head",None) is not None:
        from .humanoid_auxiliary_joint_owner_v1 import JOINT_FUNCTION_SCHEMA_V1
        binding.update(native_joint_function_policy=JOINT_FUNCTION_SCHEMA_V1,
                       native_morphology_taxonomy_sha256=model.cfg.humanoid_auxiliary_taxonomy_sha256)
    return dict(**binding,material_record_policy=("RECIPROCAL_CANONICAL_NATIVE_V8"
        if binding else "RECIPROCAL_NATIVE_RECORD_TRIAL_V7_EDIT_POLICY"),
        record_cell_origin=list(policy.cell_origin),record_cell_spacing=policy.cell_spacing,
        record_max_vertices=policy.max_vertices,record_code_width=domain.record_codec.code_width)


def material_teacher_fields_v1(model,teacher,sequence,manifest):
    from .training_engine import axis_teacher_sequence_sha256_v6
    if not isinstance(teacher,SourceNativeR3SkinFieldTeacherV1) or not isinstance(sequence,AXISSequenceV6):
        raise ValueError("MATERIAL_TEACHER_TYPE")
    record_binding=_record_trial_binding_v1(model)
    return dict(**record_binding,schema=SCHEMA,admission_status="QUALIFIED_NATIVE_MATERIAL_CODEC_TEACHER",
        dataset_manifest_sha256=manifest,source_qualification_key=teacher.source_qualification_key,
        source_asset_sha256=teacher.source_face_witness.source_asset_sha256,
        source_face_witness_sha256=teacher.source_face_witness.receipt_sha256(),
        native_skin_sha256=tensor_sha256_v1(teacher.native_skin),
        native_skin_joint_order_sha256=teacher.native_skin_joint_order_sha256,
        axis_teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(sequence),
        full_native_topology_qualified=True,full_native_skin_qualified=True,
        native_geometry_rig_skin_ae_input_permitted=True,
        source_skin_slots_are_untrained_placeholders=True,
        source_native_frame_basis_qualified=True,
        independent_material_component_partition_qualified=True,
        rights_source_qualified=True)


def _admit(model,teacher,sequence,manifest,registry):
    expected=material_teacher_fields_v1(model,teacher,sequence,manifest)
    from tools.truth_foundry.material_native_payload_v1 import prepare_native_material_payload_v1
    payload=prepare_native_material_payload_v1(teacher.source_face_witness,manifest=manifest,
        source_key=teacher.source_qualification_key,registry=registry)
    if payload["source_witness_sha256"]!=expected["source_face_witness_sha256"]:
        raise ValueError("MATERIAL_FACTORY_WITNESS_DRIFT")
    row=registry.get(teacher.source_qualification_key+":material_codec")
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("MATERIAL_NATIVE_CODEC_NOT_ADMITTED")
    from .native_canonical_axis_v1 import require_canonical_axis_mechanics_scope_v8
    axis_row=registry.get(teacher.source_qualification_key+":native_canonical_axis",{})
    if not isinstance(axis_row,Mapping):
        raise ValueError("CANONICAL_AXIS_MECHANICS_SCOPE_DRIFT")
    require_canonical_axis_mechanics_scope_v8(row,axis_row)
    if bool((sequence.skin_code_ids[
            sequence.kind_ids==int(RigTokenKindV6.SKIN_CODE)]!=0).any()):
        raise ValueError("MATERIAL_NATIVE_UNQUALIFIED_FSQ_SLOT")
    seqhash=expected["axis_teacher_sequence_sha256"]
    # Validate independent existing source authority without allocating all
    # sampled target weights; full native rows are separately admitted above.
    ix=torch.where(teacher.sample_mask)[0][:1]
    teacher.replay(trusted_registry=registry,dataset_manifest_sha256=manifest,
                   expected_axis_sequence_sha256=seqhash,sample_indices=ix)
    sequence.validate(model.axis.config)
    if sequence.kind_ids.shape[0]!=1 or not bool(sequence.attention_mask.all()):
        raise ValueError("MATERIAL_NATIVE_AXIS_BATCH")
    xyz,parents=axis_joint_rest_from_sequence_v1(sequence,model.axis.config)
    j=len(xyz)
    from .humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
    qualify_humanoid_skin_capacity_v1(vertex_count=len(teacher.source_face_witness.vertices),joint_count=j)
    if teacher.native_skin.shape[1]!=j:
        raise ValueError("MATERIAL_NATIVE_JOINT_ORDER")
    roles=sequence.pointer_b[0,sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)]
    roles_qualified=row.get("body_roles_qualified") is True
    if bool((roles>=0).any()) and not roles_qualified:
        raise ValueError("MATERIAL_NATIVE_ROLE_NOT_QUALIFIED")
    frame_idx=torch.where(sequence.kind_ids[0]==int(RigTokenKindV6.FRAME))[0]
    frame_joint=sequence.pointer_a[0,frame_idx]
    if len(frame_idx)!=j or not torch.equal(frame_joint.sort().values,torch.arange(j,device=xyz.device)):
        raise ValueError("MATERIAL_NATIVE_FRAME_ADDRESS")
    frame_order=frame_joint.argsort()
    frames=sequence.frame_6d[0,frame_idx[frame_order]]
    dof=sequence.dof_masks[0,frame_idx[frame_order]]
    if row.get("frame_dof_qualified") is not True:
        # Do not teach missing physical DOF/limit truth. Source frame basis
        # itself must be admitted by the native codec permission.
        dof=torch.zeros_like(dof)
    return row,xyz,parents,roles,frames,dof


def _encode(model,teacher,sequence,manifest,registry,*,canonical=None):
    row,xyz,parents,roles,frames,dof=_admit(model,teacher,sequence,manifest,registry)
    from .native_material_appearance_v1 import admit_native_material_appearance_v1
    appearance=admit_native_material_appearance_v1(teacher,manifest,registry)
    domain=model.tessa.material_domain
    encoder=domain.encode_native_records_v1 if domain.record_codec is not None else domain.encode_native
    extra={}
    if domain.record_codec is not None and domain.record_codec.policy.coordinate_space=="ANATOMICAL_REFERENCE_V1":
        if canonical is None or canonical.native_joint_order_sha256!=teacher.native_skin_joint_order_sha256:
            raise ValueError("MATERIAL_CANONICAL_JOINT_ORDER_REQUIRED")
        extra=dict(canonical=canonical,canonical_authority=dict(manifest=manifest,
            source_key=teacher.source_qualification_key,registry=registry))
    elif canonical is not None:
        raise ValueError("MATERIAL_FOREIGN_CANONICAL_GEOMETRY")
    z=encoder(witness=teacher.source_face_witness,
        skin=teacher.native_skin,joint_xyz=xyz,
        parents=torch.tensor(parents,device=xyz.device,dtype=torch.long),
        role_ids=roles,frames=frames,dof=dof,appearance=appearance,**extra)
    return z,row,xyz,parents


def _material_semantic_context(model,out,faces):
    head=model.humanoid_semantic_auxiliary
    if head is None:
        return None,None,faces.new_empty(0)
    mass=tessa_vertex_surface_mass_v1(out.xyz,faces)
    pred=head(out.surface_h,vertex_mass=mass)
    # Raw decoded connectivity, not a source semantic instance label.
    # Both native reconstruction and source-free assembly call this owner.
    ids=_component_ids(faces,out.xyz.shape[1])
    # Preserve all raw component/category addresses. The semantic reducer
    # and AXIS query chunks control intermediate memory, not identity count.
    component,keys,_=head.component_auxiliary_context_v1(pred,out.surface_h,ids,vertex_mass=mass)
    return pred,component,keys


def _material_body_alignment(model,out,faces):
    aligner=model.humanoid_body_aligner
    if aligner is None:
        return None
    record_codec=model.tessa.material_domain.record_codec
    anatomical=(record_codec is not None and
                record_codec.policy.coordinate_space=="ANATOMICAL_REFERENCE_V1")
    return aligner(vertex_xyz=out.xyz,vertex_features=out.surface_h,
        vertex_mass=tessa_vertex_surface_mass_v1(out.xyz,faces),material_role_alignment=True,
        anatomical_reference=anatomical)


def _material_role_alignment_loss(model,alignment,sequence,pivots):
    from .axis_dynamic_body_role_grammar_v2 import source_body_path_mask_v2
    from .humanoid_body_template_alignment_v1 import qualified_body_alignment_losses_v1
    jp=sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)
    role=sequence.pointer_b[0,jp]
    source_body_path_mask_v2(joint_parents=sequence.pointer_a[0,jp],
        joint_roles=role,role_parents=alignment.parents,allow_forest=model.axis.config.allow_deform_forest)
    known=role>=0
    if not bool(known.any()):
        raise ValueError("MATERIAL_REVIEWED_BODY_ROLES_EMPTY")
    target=torch.zeros_like(alignment.aligned_joint_xyz)
    mask=torch.zeros(target.shape[:2],device=target.device,dtype=torch.bool)
    target[0,role[known]]=pivots.detach()[known].to(target)
    mask[0,role[known]]=True
    return qualified_body_alignment_losses_v1(alignment,source_body_joint_xyz=target,
        source_joint_mask=mask,template=model.humanoid_body_aligner.template)["total"]


def _memory(model,out,faces,*,semantic_context=None,body_alignment=None):
    # Existing AXIS uses a fixed surface bank plus a variable articulation
    # bank. No teacher category, source joint label or source ordinal in keys.
    pred,component,_=(_material_semantic_context(model,out,faces)
                    if semantic_context is None else semantic_context)
    banks=[out.articulation_h]
    alignment=(_material_body_alignment(model,out,faces)
               if body_alignment is None else body_alignment)
    if alignment is not None:
        banks.append(alignment.body_joint_tokens+
                     model.body_aligned_xyz_to_control(alignment.aligned_joint_xyz))
    if getattr(model.cfg,"material_slr_policy",None)=="E3_PREDICTED_CONDITIONING":
        domain=model.tessa.material_domain
        slr=domain.record_slr(out,faces)
        fh,_=domain.record_slr.mechanical_context(slr,out.xyz,faces)
        # First J articulation rows and legacy component-key tail unchanged.
        banks.append(domain.axis_relay(domain.axis_relay_queries,fh[None],fh[None],
                                      need_weights=False)[0])
    if pred is not None:
        banks.extend((pred.category_context,component))
    return torch.cat((out.surface_memory,
        model.axis.project_articulation_v1(torch.cat(banks,dim=1))),dim=1)


def _material_auxiliary_ownership(model,control,sequence,semantic_context):
    head=model.humanoid_auxiliary_joint_owner
    if head is None:
        return None
    pred=semantic_context[0]
    positions=torch.where(sequence.attention_mask[0].bool() &
                          (sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)))[0]
    if pred is None or not len(positions) or bool((positions==0).any()):
        raise ValueError("MATERIAL_AUXILIARY_CAUSAL_CONTEXT_REQUIRED")
    return head(joint_hidden=control["hidden"][:,positions-1],
                predicted_category_context=pred.category_context)


def _material_auxiliary_losses(model,teacher,sequence,manifest,registry,row,
        semantic_context,control,fields):
    """Reuse the existing independently reviewed native joint receipt.
    Native causal joint order is an actor-local AE address; no M* mapping.
    """
    from .training_engine import axis_teacher_sequence_sha256_v6,source_surface_tensor_sha256
    from .axis_dynamic_body_role_grammar_v2 import source_body_path_mask_v2
    from .axis_mechanical_part_graph_v1 import decode_axis_mechanical_part_graph_v1
    from .humanoid_auxiliary_chain_owner_v1 import qualified_humanoid_part_category_loss_v1
    if (not isinstance(fields,(tuple,list)) or len(fields)!=3
        or row.get("body_roles_qualified") is not True
        or row.get("mechanical_part_graph_qualified") is not True
        or row.get("structural_chains_qualified") is not True
        or not model.cfg.humanoid_body_template_parents
        or model.humanoid_auxiliary_joint_owner is None):
        raise ValueError("MATERIAL_AUXILIARY_SOURCE_GRAPH_REQUIRED")
    labels,mask,key=fields
    if (not isinstance(labels,Tensor) or not isinstance(mask,Tensor)
        or not isinstance(key,str) or not key):
        raise ValueError("MATERIAL_AUXILIARY_SOURCE_DOMAIN")
    expected=dict(admission_status="QUALIFIED_SOURCE_NATIVE_AUX_JOINT_ADDRESS",
        dataset_manifest_sha256=manifest,source_qualification_key=teacher.source_qualification_key,
        source_asset_sha256=teacher.source_face_witness.source_asset_sha256,
        source_face_witness_sha256=teacher.source_face_witness.receipt_sha256(),
        taxonomy_sha256=model.cfg.humanoid_auxiliary_taxonomy_sha256,
        axis_teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(sequence),
        native_joint_labels_sha256=source_surface_tensor_sha256(labels),
        native_joint_mask_sha256=source_surface_tensor_sha256(mask),
        source_teacher_is_loss_only=True,
        semantic_label_authority="REVIEWED_NATIVE_AUXILIARY_JOINT",
        mechanical_part_graph_qualified=True)
    receipt=registry.get(key)
    if not isinstance(receipt,Mapping) or any(receipt.get(k)!=v for k,v in expected.items()):
        raise ValueError("MATERIAL_AUXILIARY_SOURCE_RECEIPT_DRIFT")
    jp=sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)
    body=source_body_path_mask_v2(joint_parents=sequence.pointer_a[0,jp],
        joint_roles=sequence.pointer_b[0,jp],role_parents=model.cfg.humanoid_body_template_parents,
        allow_forest=model.axis.config.allow_deform_forest)[None]
    if (not bool(body.any()) or mask.dtype!=torch.bool or mask.shape!=body.shape
        or mask.device!=body.device or bool((mask & body).any())):
        raise ValueError("MATERIAL_AUXILIARY_BODY_PATH_CONFLICT")
    owner=model.humanoid_auxiliary_joint_owner
    pred=_material_auxiliary_ownership(model,control,sequence,semantic_context)
    joint=owner.qualified_joint_label_loss(pred,source_auxiliary_joint_category_ids=labels,
                                          source_auxiliary_joint_mask=mask)
    part=qualified_humanoid_part_category_loss_v1(category_logits=pred.category_logits,
        source_joint_category_ids=labels,source_joint_category_mask=mask,
        part_graph=decode_axis_mechanical_part_graph_v1(sequence),body_joint_count=None,
        body_role_joint_mask=body,category_count=owner.category_count)
    return dict(aux_joint_owner=joint,aux_part_category=part.loss)


def _component_ids(faces,n):
    # Raw indexed identity only. Independently qualified seam incidence
    # must be modeled separately before release, never inferred from XYZ.
    parent=list(range(n))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for a,b,c in faces.detach().cpu().tolist():
        for x,y in ((a,b),(b,c)):
            u,v=root(x),root(y)
            if u!=v:
                parent[max(u,v)]=min(u,v)
    ids=torch.tensor([root(i) for i in range(n)],device=faces.device)
    return torch.unique(ids,sorted=True,return_inverse=True)[1]


@torch.no_grad()
def material_component_part_mass_v1(witness,native_skin,part_graph):
    """Exact P1 influence integral on native indexed raw components.

    Shared/undeclared joints remain residual, not negative ownership.
    No component names, geometry matching, or semantic-instance assumptions.
    """
    from .axis_mechanical_part_graph_v1 import declared_joint_part_ids_v1
    f=witness.faces
    n=len(witness.vertices)
    ids=_component_ids(f,n)
    joint_parts=declared_joint_part_ids_v1(part_graph)
    k=part_graph.declared_part_count
    if (k<1 or native_skin.shape!=(n,len(joint_parts))
        or native_skin.device!=f.device or joint_parts.device!=f.device
        or not bool(torch.isfinite(native_skin).all()) or bool((native_skin<0).any())
        or not bool(((native_skin.float().sum(-1)-1.).abs()<1.e-4).all())):
        raise ValueError("MATERIAL_COMPONENT_PART_MASS_DOMAIN")
    area=tessa_vertex_surface_mass_v1(witness.vertices[None],f)[0]
    nc=int(ids.max())+1
    group=torch.where(joint_parts>=0,joint_parts,k)
    mass=area.new_zeros(nc,k+1)
    for start in range(0,n,2048):
        end=min(start+2048,n)
        q=area.new_zeros(end-start,k+1).scatter_add_(1,
            group[None].expand(end-start,-1),native_skin[start:end].detach().float())
        mass.index_add_(0,ids[start:end],q*area[start:end,None])
    supported=mass.sum(-1)>0
    return torch.where(supported)[0],mass[supported]


def _surface_context(model,out,faces,*,native_incidence_only=False):
    xyz,h=out.xyz,out.surface_h
    normal=_normals_indexed(xyz.float(),faces).to(h.dtype)
    ids=_component_ids(faces,xyz.shape[1])
    context=model.surface_mechanics_context.forward_indexed(
        h=h,xyz=xyz,faces=faces,normals=normal,
        roles=model.presentation_role_head(h),regions=model.semantic(h),
        afford=model.affordance(h),vertex_component_ids=ids,face_component_ids=ids[faces[:,0]],
        native_incidence_only=native_incidence_only)
    if getattr(model.cfg,"material_slr_policy",None)=="E3_PREDICTED_CONDITIONING":
        head=model.tessa.material_domain.record_slr
        _,delta=head.mechanical_context(head(out,faces),xyz,faces)
        if delta.shape!=context.shape:
            raise ValueError("MATERIAL_SLR_MECHANICS_CONTEXT_DOMAIN")
        context=context+delta.to(context)
    return context,normal,ids


def _skin(model,out,faces,sequence,control,*,emitted=False,canonical_adapter=None):
    context,normal,ids=_surface_context(model,out,faces)
    xyz=out.xyz
    skin,valid,joints,dense=model.mira(context,xyz,control["hidden"],control["skin_code_logits"],sequence,
        vertex_normals=normal,faces=faces,return_dense_weights=True,use_emitted_skin_codes=emitted,
        **({"canonical_adapter":canonical_adapter} if canonical_adapter is not None else {}))
    if not bool(valid.all()) or not bool(torch.isfinite(skin).all()):
        raise ValueError("MATERIAL_SKIN_REPLAY_DOMAIN")
    return skin,dense,normal,ids,context,joints,valid


def material_predicted_pivots_v1(sequence,config,coord_logits,*,canonical_adapter=None):
    """Same hard bin decode as emitted AXIS, with pre-JOINT STE backward.

    Native joint order and parent graph are the AE training addresses.
    Coordinates are predicted, not copied from the native JOINT payload.
    """
    positions=torch.where(sequence.attention_mask[0].bool() &
        (sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)))[0]
    if (sequence.kind_ids.shape[0]!=1 or not len(positions)
        or bool((positions==0).any())
        or coord_logits.shape!=(*sequence.kind_ids.shape,3,config.coord_bins)):
        raise ValueError("MATERIAL_PREDICTED_PIVOT_ADDRESS")
    logits=coord_logits[0,positions-1].float()
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("MATERIAL_PREDICTED_PIVOT_NONFINITE")
    hard,parents=axis_joint_geometry_v1(
        coord_indices=logits.argmax(-1),parents=sequence.pointer_a[0,positions],
        coord_min=config.coord_min,coord_max=config.coord_max,coord_bins=config.coord_bins,
        allow_forest=getattr(config,"allow_deform_forest",False))
    grid=config.coord_min+torch.arange(config.coord_bins,device=logits.device,
        dtype=torch.float32)/(config.coord_bins-1)*(config.coord_max-config.coord_min)
    soft=(logits.softmax(-1)*grid).sum(-1)
    decoded=hard+(soft-soft.detach())
    if canonical_adapter is not None:
        from .material_canonical_frame_v1 import CanonicalGridAdapterV1
        if not isinstance(canonical_adapter,CanonicalGridAdapterV1):
            raise ValueError("MATERIAL_CANONICAL_AXIS_ADAPTER_REQUIRED")
        if bool((hard.abs()>1+1e-9).any()):
            raise ValueError("MATERIAL_CANONICAL_AXIS_GRID_SUPPORT_HOLD")
        # Preserve STE through the same affine inverse used by hard replay.
        decoded=canonical_adapter.to_anatomical(decoded).float()
    return decoded,parents


def _native_material_fsq_fit_v1(model,out,sequence,control,teacher,predicted_pivots,parents,
        *,native_incidence_only=False,graph_joint_hidden=None,graph_joint_group_ids=None):
    """Fit THIS MIRA's hard-valued FSQ on native material addresses.

    Source skin enters only the privileged source codec encoder. The
    decoder receives its own hard-valued STE codes, predicted vertex
    features and pre-JOINT AXIS hidden. Exact stationary IDs are derived
    only after all feature owners are frozen. No old M* codec required.
    """
    from .mira_sparse_source_fsq_v1 import sparse_source_ste_fsq_tokens_v1
    from .hierarchical_skin_field_v1 import axis_joint_group_ids_v1
    from .sparse_skin_support_v1 import sparse_skin_support_v1
    w=teacher.source_face_witness
    mira=model.mira
    context,normal,ids=_surface_context(model,out,w.faces,native_incidence_only=native_incidence_only)
    xyz=out.xyz
    joint_pos=torch.where(sequence.kind_ids[0]==int(RigTokenKindV6.JOINT))[0]
    if bool((joint_pos==0).any()):
        raise ValueError("MATERIAL_NATIVE_CAUSAL_JOINT_ADDRESS")
    if graph_joint_hidden is None:
        joints=control["hidden"][:,joint_pos-1]
    else:
        if (graph_joint_hidden.shape!=(len(parents),model.axis.config.hidden_dim)
                or len(joint_pos)!=len(parents) or tuple(sequence.pointer_a[0,joint_pos].tolist())!=parents):
            raise ValueError("MATERIAL_NATIVE_FSQ_GRAPH_ADDRESS")
        joints=graph_joint_hidden[None]
    gt=teacher.native_skin.detach()
    # Admission must precede pair allocation in the native FSQ path too.
    from .humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
    if mira.hierarchical_skin is not None:
        qualify_humanoid_skin_capacity_v1(vertex_count=gt.shape[0],joint_count=gt.shape[1])
    # Preserve ALL native influences, or HOLD before an unsupported fit.
    # Source selection is detached, but even its mask can be large.
    chunk=max(1,min(1024,(1<<20)//gt.shape[1]))
    k=max(int((row>0).sum(-1).max()) for row in gt.split(chunk))
    if not 1<=k<=12:
        raise ValueError("MATERIAL_NATIVE_FSQ_INFLUENCE_CAPACITY_HOLD")
    rows=[torch.topk(row,k,dim=-1) for row in gt.split(chunk)]
    values=torch.cat([row.values for row in rows]);indices=torch.cat([row.indices for row in rows])
    mass=tessa_vertex_surface_mass_v1(w.vertices[None],w.faces)
    features=torch.cat((context,xyz),dim=-1)
    if getattr(mira,"native_dual_relation",None) is not None:
        fit=mira.native_dual_fit_v1(context,xyz,joints,predicted_pivots,parents,
            gt,indices,values,mass)
        groups=axis_joint_group_ids_v1(sequence)
        if graph_joint_group_ids is not None:
            if (graph_joint_hidden is None or graph_joint_group_ids.shape!=(len(parents),)
                    or graph_joint_group_ids.device!=groups.device or graph_joint_group_ids.dtype!=torch.long
                    or bool((graph_joint_group_ids< -1).any())):
                raise ValueError("MATERIAL_NATIVE_FSQ_GROUP_ADDRESS")
            groups=graph_joint_group_ids
        return dict(**fit,joints=joints,context=context,normals=normal,groups=groups)
    code_ids,codes,quant=sparse_source_ste_fsq_tokens_v1(
        mira.codec,indices[None],values[None],features,joints,
        surface_vertex_mass=mass)
    groups=axis_joint_group_ids_v1(sequence)
    if graph_joint_group_ids is not None:
        if (graph_joint_hidden is None or graph_joint_group_ids.shape!=(len(parents),)
                or graph_joint_group_ids.device!=groups.device or graph_joint_group_ids.dtype!=torch.long
                or bool((graph_joint_group_ids< -1).any())):
            raise ValueError("MATERIAL_NATIVE_FSQ_GROUP_ADDRESS")
        groups=graph_joint_group_ids
    if model.cfg.skin_decoder_mode=="POINT_QUERY_CROSS_ATTENTION":
        valid=torch.ones(joints.shape[:2],device=xyz.device,dtype=torch.bool)
        logits=mira.spatial_decoder(context,xyz,joints,codes,valid,
                    vertex_normals=normal,return_weights=False).unnormalized_logits[0]
    else:
        logits=mira.codec.decode_code_logits_v1(codes,features,joints)[0]
    dense=mira._skin_group_weights_v1(joint_logits=logits,vertex_features=features[0],
        joint_features=joints[0],joint_group_ids=groups,
        vertex_xyz=xyz[0],faces=w.faces,joint_xyz=predicted_pivots,joint_parents=parents)[None]
    skin=sparse_skin_support_v1(dense,max_influences=model.cfg.skin_max_influences,
                               straight_through=model.mira.training and torch.is_grad_enabled())
    return dict(skin=skin,dense=dense,quantization=quant,token_ids=code_ids,
                joints=joints,context=context,normals=normal,groups=groups)


def native_material_skin_loss_v1(dense,skin,target,area,*,max_pairs=1<<20):
    """Exact native area-weighted KL + hard STE L1; block-local FP32 scratch.

    Dense continuous and hard output ABIs remain unchanged. Target and
    quadrature are loss-only; no per-chunk renormalization or pruning.
    """
    from torch.utils.checkpoint import checkpoint
    if (dense.ndim!=2 or skin.shape!=dense.shape or target.shape!=dense.shape
            or not dense.numel() or area.shape!=(len(dense),)
            or type(max_pairs) is not int or max_pairs<dense.shape[1]
            or any(x.device!=dense.device or not x.is_floating_point()
                for x in (dense,skin,target,area))):
        raise ValueError("MATERIAL_NATIVE_SKIN_LOSS_DOMAIN")
    chunk=max(1,min(1024,max_pairs//dense.shape[1]))
    def block(p,h,t,m):
        with torch.autocast(device_type=p.device.type,enabled=False):
            p,h,t,m=p.float(),h.float(),t.float(),m.float()
            kl=(t*(t.clamp_min(1.e-8).log()-p.clamp_min(1.e-8).log())).sum(-1)
            return (m*(kl+(h-t).abs().sum(-1))).sum()
    total=dense.new_zeros((),dtype=torch.float32)
    for args in zip(dense.split(chunk),skin.split(chunk),target.detach().split(chunk),area.detach().split(chunk)):
        total=total+(checkpoint(block,*args,use_reentrant=False)
            if torch.is_grad_enabled() and (dense.requires_grad or skin.requires_grad) and len(dense)>chunk
            else block(*args))
    return total


def _material_influence_loss(w,pred,target):
    """Independent source material-region x native joint influence at t=0.

    Piecewise-constant face membership, exact P1 skin integral. Compare
    equal component-weighted distributions. The region labels come from the
    separately admitted witness, never from MIRA's own predicted masks.
    """
    f=w.faces
    tri=w.vertices.detach().float()[f]
    area=.5*torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)
    _,idx=torch.unique(w.face_component_ids,sorted=True,return_inverse=True)
    n=int(idx.max())+1
    mass=area.new_zeros(n).index_add(0,idx,area)
    if not bool((mass>0).all()):
        raise ValueError("MATERIAL_INFLUENCE_ZERO_AREA")
    def aggregate(x):
        total=x.new_zeros(n,x.shape[-1],dtype=torch.float32)
        # Bound temporary face x joint activations.
        for start in range(0,len(f),2048):
            end=min(start+2048,len(f))
            q=sum(x[f[start:end,k]].float() for k in range(3))/3.
            total=total.index_add(0,idx[start:end],q*area[start:end,None])
        return total/mass[:,None]
    return (aggregate(pred)-aggregate(target.detach())).abs().sum(-1).mean()


@dataclass(frozen=True)
class NativeMaterialWeightsV1:
    position:float=100.
    edge:float=10.
    face:float=10.
    axis:float=1.
    skin:float=1.
    influence:float=1.
    chain:float=1.
    deformation:float=1.
    authored_pose:float=1.
    quantization:float=.05
    native_semantic:float=1.
    body_alignment:float=1.
    aux_joint_owner:float=1.
    aux_part_category:float=1.
    joint_function:float=1.
    joint_morphology:float=1.
    component_part_attention:float=1.
    part_surface_support:float=1.
    incidence_relation:float=1.
    seam_skin_contrast:float=1.
    native_material_appearance:float=1.
    record_count:float=1.
    record_stop:float=1.
    record_within:float=5.
    record_cross:float=5.
    bind_position:float=10.
    bind_joint_position:float=5.
    bind_joint_basis:float=1.
    reference_cycle:float=10.
    slr_role:float=1.
    slr_instance:float=1.
    slr_subset:float=1.
    indexed_socket_face:float=1.
    indexed_open_pin:float=1.
    control_bind_position:float=5.
    control_reference_rotation:float=1.

    def validate(self):
        import math
        if any(type(v) not in (float,int) or not math.isfinite(v) or v<=0
               for v in vars(self).values()):
            raise ValueError("MATERIAL_OBJECTIVE_WEIGHTS")


@dataclass(frozen=True)
class NativeTRSDiagnosticWeightsV1(NativeMaterialWeightsV1):
    """Uncalibrated candidate terms; not the production V8 weight catalog."""
    bind_logscale:float=1.
    bind_shear:float=1.
    reference_local_translation:float=5.
    reference_local_rotation:float=1.
    reference_local_logscale:float=1.
    reference_origin:float=5.
    reference_joint_cycle:float=5.
    reference_source_replay:float=10.
    native_parent_control_frame:float=1.


def _material_native_common_rest_v1(out,witness):
    # Teacher-forced quotient only inside actor-local native reconstruction.
    # Missing evidence stays raw, not an invented source identity map.
    reps=witness.incidence_vertex_representatives
    if reps is None:
        return out
    from dataclasses import replace
    from .material_incidence_v1 import material_common_rest_v1
    witness.incidence_faces()
    return replace(out,xyz=material_common_rest_v1(out.xyz,reps))


def native_material_objective_v1(model,*,teacher,sequence,manifest,registry,
        weights=NativeMaterialWeightsV1(),seed:int=0,negative_budget:int=262144,
        max_wedges:int=2_000_000,auxiliary_joint_owner_fields=None,
        canonical=None,canonical_axis=None,slr_targets=None,slr_subset=None,slr_subset_budgets=None,
        indexed_socket_targets=None,control_relation_targets=None,indexed_open_pin_targets=None,
        joint_function_targets=None,joint_morphology_targets=None):
    from .native_factory_source_use_v8 import require_native_objective_source_v8
    require_native_objective_source_v8(teacher,registry)
    weights.validate()
    if (not model.tessa.material_domain.training or model.tessa.material_domain.flow.training
        or not model.mira.codec.training):
        raise ValueError("MATERIAL_NATIVE_STAGE_NOT_CONFIGURED")
    source_sequence=sequence
    z,row,pivots,parents=_encode(model,teacher,sequence,manifest,registry,canonical=canonical)
    codec=model.tessa.material_domain
    w=teacher.source_face_witness
    authority=dict(manifest=manifest,source_key=teacher.source_qualification_key,registry=registry)
    bind_target=None
    adapter=None
    if canonical is not None:
        from .native_canonical_axis_v1 import NativeCanonicalAXISPayloadV1
        if not isinstance(canonical_axis,NativeCanonicalAXISPayloadV1):
            raise ValueError("MATERIAL_CANONICAL_AXIS_REQUIRED")
        sequence=canonical_axis.admit(source_sequence,model.axis.config,canonical,w,teacher.native_skin,**authority)
        _,pivots,_=canonical.admit(w,teacher.native_skin,**authority)
        bind_target=canonical.bind_evaluation(w,teacher.native_skin,**authority)
        adapter=canonical_axis.adapter
    elif canonical_axis is not None:
        raise ValueError("MATERIAL_FOREIGN_CANONICAL_AXIS")
    # Retain raw XYZ reconstruction error before any common-rest lift.
    if codec.record_codec is not None:
        z,targets=z
        out,terms=codec.native_record_objective_v1(z,targets,w,
            negative_budget=negative_budget,seed=seed,canonical=canonical,
            canonical_authority=authority if canonical is not None else None,
            skin=teacher.native_skin if canonical is not None else None)
    else:
        out=codec.decode(z)
        terms=codec.topology_loss(out,w,negative_budget=negative_budget,seed=seed,max_wedges=max_wedges)
    if canonical is None:
        out=_material_native_common_rest_v1(out,w)
    # Native bind incidence does not license merging coincident posed rows.
    if teacher.native_material_appearance is not None:
        from .native_material_appearance_v1 import native_material_appearance_loss_v1
        terms["native_material_appearance"]=native_material_appearance_loss_v1(
            codec,out,w,teacher.native_material_appearance)
    slr_prediction=None
    slr_policy=getattr(model.cfg,"material_slr_policy","E2_DIRECT_SUPERVISION")
    if slr_policy=="E0_GEOMETRY" and (slr_targets is not None or slr_subset is not None):
        raise ValueError("MATERIAL_SLR_E0_FOREIGN_TARGET")
    if slr_targets is not None:
        if canonical is None or codec.record_slr is None:
            raise ValueError("MATERIAL_SLR_CANONICAL_NATIVE_REQUIRED")
        from .material_slr_v1 import native_material_slr_loss_v1
        slr_prediction=codec.record_slr(out,w.faces)
        terms.update(native_material_slr_loss_v1(codec.record_slr,slr_prediction,w,slr_targets,
            role_supervision=slr_policy!="E1_ANONYMOUS_SUBSET",**authority))
    if slr_subset is not None:
        if canonical is None or codec.record_slr is None:
            raise ValueError("MATERIAL_SLR_CANONICAL_NATIVE_REQUIRED")
        from .material_slr_subset_v1 import native_slr_subset_loss_v1
        if slr_prediction is None:
            slr_prediction=codec.record_slr(out,w.faces)
        terms["slr_subset"]=native_slr_subset_loss_v1(codec,out,w,slr_prediction,slr_subset,
            canonical,budgets=slr_subset_budgets,**authority)
    elif slr_subset_budgets is not None:
        raise ValueError("MATERIAL_SLR_UNUSED_SUBSET_BUDGET")
    semantic_context=_material_semantic_context(model,out,w.faces)
    alignment=_material_body_alignment(model,out,w.faces)
    memory=_memory(model,out,w.faces,semantic_context=semantic_context,body_alignment=alignment)
    if alignment is not None and row.get("body_roles_qualified") is True:
        terms["body_alignment"]=_material_role_alignment_loss(model,alignment,sequence,pivots)
    if teacher.native_humanoid_labels is not None or teacher.native_humanoid_mask is not None:
        from .native_indexed_semantic_part_v1 import native_material_semantic_loss_v1
        terms["native_semantic"],_,_=native_material_semantic_loss_v1(
            head=model.humanoid_semantic_auxiliary,decoded=out,witness=w,
            labels=teacher.native_humanoid_labels,mask=teacher.native_humanoid_mask,
            receipt=registry.get(teacher.source_qualification_key+":native_semantic"),
            manifest=manifest,source_key=teacher.source_qualification_key)
    # Existing source-qualified causal objective, no invented absence/DOF.
    roles=row.get("body_roles_qualified") is True
    from .reference_pose_policy_v8 import (
        NATIVE_REFERENCE_POLICY,require_manifest_reference_policy_v8)
    native_reference=(require_manifest_reference_policy_v8(registry,manifest)==NATIVE_REFERENCE_POLICY
        if "factory_reference_pose_policy:"+manifest in registry else False)
    # New native reference role evidence is positive-only unless a future
    # independently reviewed exhaustive-negative contract is introduced.
    # Calibration-only roles in older partial-reference actors are also
    # UNKNOWN to the causal role classifier, not confirmed non-role labels.
    role_positive_only=roles and (native_reference
        or row.get("partial_reference_role_review_sha256") is not None)
    material_order=tuple(range(out.articulation_h.shape[1]))
    # V87 negative evidence means fully reviewed BODY paths, never UNKNOWN.
    # Require the same admitted morphology receipt that owns joint labels.
    part_body_exclusion=None
    if (model.axis.config.neutral_chain_part_readout
            and row.get("mechanical_part_graph_qualified") is True
            and joint_morphology_targets is not None):
        from .native_semantic_standardization_v8 import NativeJointMorphologyTargetsV8
        from .busted_humanoid_taxonomy_v2 import BODY_V2
        from .axis_mechanical_part_graph_v1 import decode_axis_mechanical_part_graph_v1
        if canonical is None or type(joint_morphology_targets) is not NativeJointMorphologyTargetsV8:
            raise ValueError("MATERIAL_PART_BODY_EXCLUSION_AUTHORITY_HOLD")
        joint_morphology_targets.admit(teacher,source_sequence,manifest=manifest,registry=registry)
        labels=joint_morphology_targets.labels[0]
        known=joint_morphology_targets.known[0]
        g=decode_axis_mechanical_part_graph_v1(sequence)
        chain_pos=torch.where(sequence.attention_mask[0].bool() &
            (sequence.kind_ids[0]==int(RigTokenKindV6.CHAIN)))[0]
        part_body_exclusion=torch.zeros_like(sequence.attention_mask,dtype=torch.bool)
        if len(chain_pos)!=len(g.chain_paths) or len(labels)!=g.joint_group_ids.numel():
            raise ValueError("MATERIAL_PART_BODY_EXCLUSION_ADDRESS_DRIFT")
        for pos,path,part in zip(chain_pos.tolist(),g.chain_paths,g.part_by_chain):
            ix=torch.tensor(path,device=labels.device,dtype=torch.long)
            if part<0 and bool((known[ix] & (labels[ix]>=0) & (labels[ix]<len(BODY_V2))).all()):
                part_body_exclusion[0,pos]=True
    axis,_=qualified_axis_rig_skin_sequence_loss_v6(
        model.axis,memory,sequence,
        material_joint_order=material_order,tokens_per_joint=model.cfg.skin_tokens_per_joint,
        executable_constraint_operators=RIG_CONSTRAINT_OPERATOR_IDS_V1,
        control_intervention_qualified=row.get("control_intervention_qualified") is True,
        structural_chains_qualified=row.get("structural_chains_qualified") is True,
        control_absence_qualified=row.get("control_absence_qualified") is True,
        chain_absence_qualified=row.get("chain_absence_qualified") is True,
        frame_dof_qualified=row.get("frame_dof_qualified") is True,
        mechanical_part_graph_qualified=row.get("mechanical_part_graph_qualified") is True,
        mechanical_part_body_exclusion_mask=part_body_exclusion,
        source_body_roles_qualified=roles,
        source_body_role_count=len(model.cfg.humanoid_body_template_joint_names) if roles else 0,
        source_body_role_positive_only=role_positive_only,
        skin_codes_qualified=False)
    graph=None
    if row.get("mechanical_part_graph_qualified") is True:
        from .axis_mechanical_part_graph_v1 import decode_axis_mechanical_part_graph_v1
        graph=decode_axis_mechanical_part_graph_v1(sequence)
    grounding=semantic_context[2].numel()>0 and graph is not None
    control=model.axis(memory,sequence,material_joint_order=material_order,
                       return_causal_hidden=grounding)
    if control_relation_targets is not None:
        if canonical is None or codec.record_control_relation is None:
            raise ValueError("MATERIAL_CONTROL_RELATION_CANONICAL_NATIVE_REQUIRED")
        from .material_control_relation_v1 import native_control_relation_losses_v1
        cr=codec.record_control_relation(sequence,control,adapter,model.axis.config)
        terms.update(native_control_relation_losses_v1(cr,control_relation_targets,w,source_sequence,
            canonical,canonical_axis,**authority))
    if indexed_socket_targets is not None:
        if canonical is None:
            raise ValueError("MATERIAL_SOCKET_CANONICAL_NATIVE_REQUIRED")
        from .material_indexed_socket_v1 import native_indexed_socket_loss_v1
        terms["indexed_socket_face"]=native_indexed_socket_loss_v1(model,out,w,source_sequence,
            sequence,control,canonical,indexed_socket_targets,**authority)
    if indexed_open_pin_targets is not None:
        if canonical is None or indexed_socket_targets is None:
            raise ValueError("MATERIAL_PIN_CANONICAL_NATIVE_SOCKET_REQUIRED")
        from .material_indexed_socket_v1 import native_indexed_open_pin_loss_v1
        terms["indexed_open_pin"]=native_indexed_open_pin_loss_v1(model,out,w,source_sequence,
            sequence,control,canonical,indexed_open_pin_targets,indexed_socket_targets,**authority)
    component_part_status="NO_QUALIFIED_PART_OR_COMPONENT_BANK"
    if grounding:
        from .axis_component_part_attention_v1 import qualified_axis_component_part_attention_loss_v1
        component_part_status="NO_DECLARED_PART_INFLUENCE"
        if graph.declared_part_count:
            ids,mass=material_component_part_mass_v1(w,teacher.native_skin,graph)
            if bool((mass[:,:graph.declared_part_count].sum()>1.e-8)):
                terms["component_part_attention"]=qualified_axis_component_part_attention_loss_v1(
                    axis=model.axis,memory=memory,causal_hidden=control["causal_hidden"],
                    sequence=sequence,component_key_ids=semantic_context[2],
                    source_component_ids=ids,source_component_part_mass=mass,
                    full_bank_observable=True)
                component_part_status="NATIVE_INFLUENCE_CONDITIONAL_ATTENTION_NOT_OWNERSHIP"
    if auxiliary_joint_owner_fields is not None:
        terms.update(_material_auxiliary_losses(model,teacher,source_sequence,manifest,registry,row,
            semantic_context,control,auxiliary_joint_owner_fields))
    if joint_function_targets is not None:
        from .humanoid_auxiliary_joint_owner_v1 import NativeJointFunctionTargetsV1,masked_joint_function_loss_v1
        head=model.humanoid_auxiliary_joint_owner
        if (canonical is None or head is None or head.function_head is None
            or type(joint_function_targets) is not NativeJointFunctionTargetsV1):
            raise ValueError("MATERIAL_JOINT_FUNCTION_POLICY_HOLD")
        joint_function_targets.admit(teacher,source_sequence,manifest=manifest,registry=registry)
        pred=_material_auxiliary_ownership(model,control,sequence,semantic_context)
        terms["joint_function"]=masked_joint_function_loss_v1(
            pred.function_logits,joint_function_targets.present,joint_function_targets.known)
    if joint_morphology_targets is not None:
        from .native_semantic_standardization_v8 import NativeJointMorphologyTargetsV8,masked_joint_morphology_loss_v8
        head=model.humanoid_auxiliary_joint_owner
        if (canonical is None or head is None or head.function_head is None
                or type(joint_morphology_targets) is not NativeJointMorphologyTargetsV8):
            raise ValueError("MATERIAL_JOINT_MORPHOLOGY_POLICY_HOLD")
        joint_morphology_targets.admit(teacher,source_sequence,manifest=manifest,registry=registry)
        pred=_material_auxiliary_ownership(model,control,sequence,semantic_context)
        terms["joint_morphology"]=masked_joint_morphology_loss_v8(
            pred.morphology_logits,joint_morphology_targets)
    # Native adjacency is teacher-forced in codec reconstruction, not a
    # separate candidate mesh mapped back to source. Hard assembly is tested
    # separately; never report teacher-forced skin as generated topology.
    predicted_pivots,predicted_parents=material_predicted_pivots_v1(
        sequence,model.axis.config,control["coord_logits"],canonical_adapter=adapter)
    if predicted_parents!=parents:
        raise ValueError("MATERIAL_NATIVE_PIVOT_PARENT_DRIFT")
    fsq=_native_material_fsq_fit_v1(model,out,sequence,control,teacher,predicted_pivots,parents)
    skin,dense=fsq["skin"],fsq["dense"]
    terms["quantization"]=fsq["quantization"]
    gt=teacher.native_skin.detach().float()
    from .material_incidence_v1 import native_material_seam_skin_loss_v1
    seam_loss,seam_class_count=native_material_seam_skin_loss_v1(
        predicted=skin,target=gt,witness=w)
    if seam_loss is not None:
        terms["seam_skin_contrast"]=seam_loss
    part_support_count=0
    if graph is not None and graph.declared_part_count:
        from .native_indexed_semantic_part_v1 import native_material_part_support_loss_v1
        part_loss,part_support_count=native_material_part_support_loss_v1(
            predicted=skin,target=gt,witness=w,part_graph=graph)
        if part_loss is not None:
            terms["part_surface_support"]=part_loss
    area=tessa_vertex_surface_mass_v1(w.vertices[None],w.faces)[0]
    skin_loss=(fsq["native_dual_loss"] if "native_dual_loss" in fsq else
               native_material_skin_loss_v1(dense[0],skin[0],gt,area))
    influence=_material_influence_loss(w,dense[0],gt)
    bind_relation=None
    if canonical is not None:
        from .material_bind_relation_v1 import basis6d_v1,reference_skin_from_bind_relation_v1
        from .material_record_pose_v1 import bind_to_canonical_v1
        bind_relation=codec.record_bind_relation(out,predicted_pivots)
        bx,bj,br=bind_target
        terms["bind_position"]=(area*(bind_relation.xyz-bx.to(bind_relation.xyz)).square().sum(-1)).sum()
        terms["bind_joint_position"]=F.mse_loss(bind_relation.joint_xyz,bj.to(bind_relation.joint_xyz))
        terms["bind_joint_basis"]=F.mse_loss(bind_relation.joint_basis,br.to(bind_relation.joint_basis))
        fp=torch.where(sequence.kind_ids[0]==int(RigTokenKindV6.FRAME))[0]
        order=sequence.pointer_a[0,fp].argsort()
        if bool((fp==0).any()):
            raise ValueError("MATERIAL_CANONICAL_FRAME_CAUSAL_ADDRESS")
        ref_basis=basis6d_v1(control["frame_6d"][0,fp[order]-1].float())
        m=reference_skin_from_bind_relation_v1(bind_relation,predicted_pivots,ref_basis)
        replay=bind_to_canonical_v1(bind_relation.xyz,skin[0],m)
        terms["reference_cycle"]=(area*(replay-out.xyz[0]).square().sum(-1)).sum()
    idx=torch.where(teacher.sample_mask)[0]
    # Cap sampled native addresses, deterministic round-robin selection.
    cap=min(teacher.max_samples_per_step,max(1,4_000_000//gt.shape[1]))
    if len(idx)>cap:
        idx=idx[(torch.arange(cap,device=idx.device)+seed*cap)%len(idx)]
    tri=w.faces[w.sample_face_ids[idx]]
    bary=w.sample_barycentric[idx].float()
    tx=w.vertices.detach().float()[w.faces]
    face_area=.5*torch.cross(tx[:,1]-tx[:,0],tx[:,2]-tx[:,0],dim=-1).norm(dim=-1)
    counts=torch.bincount(w.sample_face_ids[idx],minlength=len(w.faces))
    mass=face_area[w.sample_face_ids[idx]]/counts[w.sample_face_ids[idx]]
    mass=mass/mass.sum()
    # Teacher-forced causal addresses, but predicted coordinate bins are
    # used in the forward pose; straight-through soft expectation supplies
    # gradients to AXIS. This is not a free-running hierarchy proof.
    chain,deform=native_indexed_chain_deformation_v1(
        xyz=w.vertices[None] if bind_target is None else bind_target[0].float()[None],
        faces=w.faces,tri=tri,bary=bary,mass=mass,
        dense=dense,skin=skin,native_skin=teacher.native_skin,
        pivots=pivots if bind_target is None else bind_target[1].float(),
        parents=parents,seed=seed,
        student_xyz=out.xyz if bind_relation is None else bind_relation.xyz[None],
        student_pivots=predicted_pivots if bind_relation is None else bind_relation.joint_xyz,
        fixed_anatomical_scale=bind_target is not None)
    terms.update(axis=axis,skin=skin_loss,influence=influence,chain=chain,deformation=deform)
    authored_pose_count=0
    authored_pose_samples=0
    if teacher.native_authored_pose is not None:
        cfg=model.axis.config
        tolerance=3.**.5*(cfg.coord_max-cfg.coord_min)/(cfg.coord_bins-1)+1.e-5
        pose,authored_pose_count,authored_pose_samples=native_indexed_authored_pose_loss_v1(
            pose=teacher.native_authored_pose,witness=w,native_skin=teacher.native_skin,
            student_skin=skin,tri=tri,bary=bary,mass=mass,registry=registry,manifest=manifest,
            source_key=teacher.source_qualification_key,
            axis_sequence_sha256=teacher.axis_teacher_sequence_sha256,
            native_joint_order_sha256=teacher.native_skin_joint_order_sha256,step=seed,
            student_xyz=out.xyz if bind_relation is None else bind_relation.xyz[None],
            student_fk=(pivots,predicted_pivots,parents,tolerance) if canonical is None else None,
            retain_nonrotation=canonical is None,
            anatomical_frame=None if canonical is None else canonical.frame)
        terms["authored_pose"]=pose
    total=sum(getattr(weights,k)*v for k,v in terms.items())
    if not bool(torch.isfinite(total)):
        raise ValueError("MATERIAL_NATIVE_LOSS_NONFINITE")
    return dict(loss=total,terms=terms,latent=z,decoded=out,skin=skin,source_fsq_ids=fsq["token_ids"],
                predicted_pivots=predicted_pivots,bind_relation=bind_relation,slr_prediction=slr_prediction,
                authored_pose_count=authored_pose_count,
                authored_pose_samples=authored_pose_samples,
                component_part_status=component_part_status,
                part_surface_support_count=part_support_count,
                seam_skin_class_count=seam_class_count,
                authority=("NATIVE_RECORD_TEACHER_FORCED_CODEC_NOT_GENERATED_MESH"
                    if codec.record_codec is not None else "NATIVE_TEACHER_FORCED_CODEC_NOT_GENERATED_MESH"))


def frozen_material_stage_state_sha256_v1(model,*,stationary_token_target=False,native_target_only=False):
    """Exact frozen target encoder, decoder and carrier weights for Stage II.

    Flow weights are excluded. For production launcher cache the digest only
    under a verified immutable checkpoint; this baseline recomputes it.
    """
    from .training_engine import source_surface_tensor_sha256,content_fields_sha256
    names=("tessa.material_domain.","axis.","mira.","iris.",
           "surface_mechanics_context.","render_membership_head.","presentation_role_head.","semantic.",
           "affordance.","vision.","early_semantics.","normal_condition_proj.",
           "humanoid_semantic_auxiliary.","humanoid_body_aligner.",
           "body_aligned_xyz_to_control.","humanoid_auxiliary_joint_owner.")
    if getattr(model.tessa.material_domain,"record_bind_relation",None) is not None:
        names+=("anchor_face_correspondence.","open_pin_vertex.")
    # V8 native/FSQ/flow endpoints do not consume observation-pose matrices.
    # Separate the mutable downstream read/pose weights from these parent pins.
    # The pose-stage receipt below independently binds its complete frozen graph.
    excluded=("tessa.material_domain.flow.",)
    if model.cfg.material_domain_policy=="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8":
        excluded+=OBSERVATION_POSE_OWNERS+EDIT_OWNERS
    if native_target_only:
        if model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8":
            raise ValueError("MATERIAL_NATIVE_TARGET_DIGEST_V8_REQUIRED")
        # Only IRIS is mutable in the live-H candidate profile. Other
        # semantic/graphics/native weights retain their existing pins.
        excluded+=("iris.",)
    return content_fields_sha256({
        n:source_surface_tensor_sha256(t) for n,t in model.state_dict().items()
        if n.startswith(names) and not n.startswith(excluded)
        and not (stationary_token_target and n.startswith(("axis.skin_embedding.","axis.skin_code_head.")))
    })


NATIVE_ONLY_STATIONARY_SCHEMA_V8="RSSvNext.NativeCanonicalRecordStationaryFSQ.v6"


def material_stationary_fields_v1(model,teacher,sequence,manifest,*,canonical=None,
                                  canonical_axis=None,registry=None,native_target_only=None):
    if getattr(model.mira,"native_dual_relation",None) is not None:
        raise ValueError("MIRA_NATIVE_DUAL_STATIONARY_RECEIPT_AND_GENERATED_ABI_PENDING")
    if native_target_only is None:
        row=registry.get(teacher.source_qualification_key+":material_stationary_fsq",{}) if isinstance(registry,Mapping) else {}
        native_target_only=isinstance(row,Mapping) and row.get("schema")==NATIVE_ONLY_STATIONARY_SCHEMA_V8
    if type(native_target_only) is not bool or (native_target_only and (
            canonical is None or model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8")):
        raise ValueError("MATERIAL_NATIVE_TARGET_STATIONARY_DOMAIN")
    record_binding=_record_trial_binding_v1(model)
    canonical_binding={}
    if record_binding.get("material_coordinate_space")=="ANATOMICAL_REFERENCE_V1":
        from .native_canonical_record_geometry_v1 import NativeCanonicalRecordGeometryV1
        from .native_canonical_axis_v1 import NativeCanonicalAXISPayloadV1
        from .training_engine import axis_teacher_sequence_sha256_v6,content_fields_sha256
        if (not isinstance(canonical,NativeCanonicalRecordGeometryV1)
                or not isinstance(canonical_axis,NativeCanonicalAXISPayloadV1)
                or canonical.native_joint_order_sha256!=teacher.native_skin_joint_order_sha256
                or not isinstance(registry,Mapping)):
            raise ValueError("MATERIAL_CANONICAL_STATIONARY_AUTHORITY_REQUIRED")
        authority=dict(manifest=manifest,source_key=teacher.source_qualification_key,registry=registry)
        w,skin=teacher.source_face_witness,teacher.native_skin
        derived=canonical_axis.admit(sequence,model.axis.config,canonical,w,skin,**authority)
        canonical_binding=dict(
            canonical_geometry_receipt_sha256=content_fields_sha256(canonical.receipt_fields(
                w,skin,manifest=manifest,source_key=teacher.source_qualification_key)),
            canonical_axis_receipt_sha256=content_fields_sha256(canonical_axis.receipt_fields(
                sequence,model.axis.config,canonical,w,skin,manifest=manifest,
                source_key=teacher.source_qualification_key)),
            derived_axis_sequence_sha256=axis_teacher_sequence_sha256_v6(derived),
            canonical_bind_and_reference_cycle_required=True,
            skin_acceptance_metric="SURFACE_MASS_WEIGHTED_TOTAL_VARIATION_V1")
    elif canonical is not None or canonical_axis is not None:
        raise ValueError("MATERIAL_FOREIGN_CANONICAL_STATIONARY")
    if record_binding:
        from .material_record_replay_v1 import RECORD_REPLAY_POLICY_V1
        record_binding.update(material_record_replay_policy=RECORD_REPLAY_POLICY_V1,
            native_free_counts_and_oriented_faces_required=True,
            native_skin_joint_order_sha256=teacher.native_skin_joint_order_sha256)
    from .training_engine import axis_teacher_sequence_sha256_v6,architecture_digest
    if (model.axis.config.skin_payload_only is not True
        or model.axis.config.material_joint_readout is not True):
        raise ValueError("MATERIAL_STATIONARY_SKIN_PAYLOAD_ISOLATION_REQUIRED")
    from .native_material_appearance_v1 import appearance_binding_v1
    return dict(**record_binding,**canonical_binding,schema=(NATIVE_ONLY_STATIONARY_SCHEMA_V8
        if native_target_only else "RSSvNext.NativeCanonicalRecordStationaryFSQ.v5"
        if canonical_binding else "RSSvNext.NativeMaterialRecordStationaryFSQ.v1"
        if record_binding else "RSSvNext.NativeMaterialStationaryFSQ.v11"),
        native_material_appearance_binding_sha256=appearance_binding_v1(teacher,manifest),
        material_appearance_policy="NATIVE_FACE_BARYCENTRIC_BASE_COLOR_OPACITY_V1",
        material_joint_numerical_policy="FP32_PROJECTION_NUMERICAL_TIE_HOLD_V1",
        material_common_rest_policy=("NO_CANONICAL_BIND_QUOTIENT_LIFT" if canonical_binding
                                     else "CLASS_MEAN_LIFT_FP64_V1"),
        material_seam_skin_policy="SOURCE_CENTERED_SKIN_CONTRAST_V1",
        material_incidence_policy="LEARNED_METRIC_QUOTIENT_CLIQUE_V1",
        material_part_support_policy="DECLARED_PART_HARD_SKIN_EXACT_P1_ENERGY_V1",
        material_part_grounding_policy="NATIVE_P1_FULL_BANK_COMPONENT_ATTENTION_V1",
        material_joint_readout_policy="CONTENT_ADDRESSED_CONSUMPTION_V1",
        axis_skin_payload_policy="SKIN_CODE_ONLY_V1",
        architecture_sha256=architecture_digest(model.cfg),
        material_mechanics_pivot_policy="PREDICTED_PREJOINT_HARD_BIN_V1",
        admission_status="QUALIFIED_STATIONARY_MATERIAL_FSQ_SOURCE",
        dataset_manifest_sha256=manifest,source_qualification_key=teacher.source_qualification_key,
        source_face_witness_sha256=teacher.source_face_witness.receipt_sha256(),
        native_skin_sha256=tensor_sha256_v1(teacher.native_skin),
        source_structure_sequence_sha256=axis_teacher_sequence_sha256_v6(sequence),
        frozen_material_token_target_sha256=frozen_material_stage_state_sha256_v1(
            model,stationary_token_target=True,native_target_only=native_target_only),
        source_codec_hard_reconstruction_qualified=True)


def _stationary_skin_limit_v1(row,*,canonical):
    from .material_skin_metrics_v1 import stationary_skin_limit_v1
    return stationary_skin_limit_v1(row,canonical=canonical)


@torch.no_grad()
def _stationary_material_replay_v1(model,*,teacher,sequence,manifest,registry,
                                   canonical=None,canonical_axis=None):
    """Shared exact native free-count/face + hard FSQ and bind replay gate.

    Native articulation addresses are legal only within this teacher actor.
    Source FSQ codes are stationary codec targets, not free AXIS emissions.
    """
    if getattr(model.mira,"native_dual_relation",None) is not None:
        raise ValueError("MIRA_NATIVE_DUAL_STATIONARY_RECEIPT_AND_GENERATED_ABI_PENDING")
    expected=material_stationary_fields_v1(model,teacher,sequence,manifest,
        canonical=canonical,canonical_axis=canonical_axis,registry=registry)
    row=registry.get(teacher.source_qualification_key+":material_stationary_fsq")
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("MATERIAL_STATIONARY_FSQ_NOT_ADMITTED")
    # Historical noncanonical profiles retain their original metric/receipt.
    # Canonical V8 requires an explicitly authorized TV tolerance; no silent
    # reuse or conversion of a historical MAE threshold.
    limit=_stationary_skin_limit_v1(row,canonical=canonical is not None)
    with torch.no_grad():
        z,_,pivots,parents=_encode(model,teacher,sequence,manifest,registry,canonical=canonical)
        domain=model.tessa.material_domain
        authority=dict(manifest=manifest,source_key=teacher.source_qualification_key,registry=registry)
        adapter=None
        if canonical is not None:
            sequence=canonical_axis.admit(sequence,model.axis.config,canonical,
                teacher.source_face_witness,teacher.native_skin,**authority)
            adapter=canonical_axis.adapter
        record_position_error=None
        bind_errors=None
        if domain.record_codec is not None:
            z,targets=z
            out,record_position_error=domain.native_record_stationary_view_v1(z,targets,
                teacher.source_face_witness,max_faces=row.get("max_record_replay_faces"),
                max_steps_per_owner=row.get("max_record_replay_steps_per_owner"),
                max_position_error=row.get("max_record_native_position_error"),
                canonical=canonical,canonical_authority=authority if canonical is not None else None,
                skin=teacher.native_skin if canonical is not None else None)
        else:
            out=domain.decode(z)
        if canonical is None:
            out=_material_native_common_rest_v1(out,teacher.source_face_witness)
        memory=_memory(model,out,teacher.source_face_witness.faces)
        material_order=tuple(range(out.articulation_h.shape[1]))
        control=model.axis(memory,sequence,material_joint_order=material_order)
        predicted_pivots,predicted_parents=material_predicted_pivots_v1(
            sequence,model.axis.config,control["coord_logits"],canonical_adapter=adapter)
        if predicted_parents!=parents:
            raise ValueError("MATERIAL_NATIVE_PIVOT_PARENT_DRIFT")
        fit=_native_material_fsq_fit_v1(model,out,sequence,control,teacher,predicted_pivots,parents)
        # Same deployed discrete decoder: hard FSQ IDs, native decoded
        # material features and same causal joints. Verify exact replay.
        hard=model.mira.decode_discrete_skin_v1(
            fit["context"],out.xyz,fit["joints"],fit["token_ids"],
            vertex_normals=fit["normals"],joint_group_ids=fit["groups"][None],
            faces=teacher.source_face_witness.faces,joint_xyz=predicted_pivots[None],
            joint_parents=torch.tensor(parents,device=pivots.device,dtype=torch.long)[None])
        if not torch.allclose(hard,fit["skin"],atol=1.e-5,rtol=0.):
            raise RuntimeError("MATERIAL_STATIONARY_FSQ_HARD_REPLAY_DRIFT")
        mass=tessa_vertex_surface_mass_v1(teacher.source_face_witness.vertices[None],
                                          teacher.source_face_witness.faces)
        from .material_skin_metrics_v1 import surface_skin_metrics_v1
        metrics=surface_skin_metrics_v1(hard,teacher.native_skin[None],mass)
        mae,tv=metrics["mae"],metrics["tv"]
        if not bool((tv if canonical is not None else mae)<=float(limit)):
            raise ValueError("MATERIAL_STATIONARY_FSQ_RECONSTRUCTION_HOLD")
        if canonical is not None:
            from .material_bind_relation_v1 import basis6d_v1,require_stationary_bind_replay_v1
            fp=torch.where(sequence.kind_ids[0]==int(RigTokenKindV6.FRAME))[0]
            order=sequence.pointer_a[0,fp].argsort()
            if bool((fp==0).any()):
                raise ValueError("MATERIAL_CANONICAL_FRAME_CAUSAL_ADDRESS")
            basis=basis6d_v1(control["frame_6d"][0,fp[order]-1].float())
            bind=domain.record_bind_relation(out,predicted_pivots)
            target=canonical.bind_evaluation(teacher.source_face_witness,teacher.native_skin,**authority)
            bind_errors=require_stationary_bind_replay_v1(bind,out.xyz[0],predicted_pivots,
                basis,hard[0],target,limits=row.get("max_canonical_bind_errors"))
        slots=torch.where(sequence.kind_ids[0]==int(RigTokenKindV6.SKIN_CODE))[0]
        codes=fit["token_ids"].reshape(-1)
        if len(slots)!=len(codes) or bool((slots==0).any()):
            raise ValueError("MATERIAL_STATIONARY_FSQ_SLOT_DOMAIN")
        labels=sequence.skin_code_ids.clone()
        labels[0,slots]=codes
        actual=replace(sequence,skin_code_ids=labels)
    return dict(out=out,bind=bind if canonical is not None else None,
        hard=hard,parents=parents,sequence=actual,memory=memory,
        material_order=material_order,slots=slots,codes=codes,mae=mae,tv=tv,
        record_position_error=record_position_error,bind_errors=bind_errors,expected=expected)


def material_token_objective_v1(model,*,teacher,sequence,manifest,registry,
                                canonical=None,canonical_axis=None):
    from .native_factory_source_use_v8 import require_native_objective_source_v8
    require_native_objective_source_v8(teacher,registry)
    if (model.tessa.material_domain.training or model.mira.training
        or any(p.requires_grad for n,p in model.named_parameters()
               if not n.startswith(("axis.skin_embedding.","axis.skin_code_head.")))):
        raise ValueError("MATERIAL_TOKEN_STAGE_FROZEN_UPSTREAM_REQUIRED")
    replay=_stationary_material_replay_v1(model,teacher=teacher,sequence=sequence,
        manifest=manifest,registry=registry,canonical=canonical,canonical_axis=canonical_axis)
    actual,slots,codes,memory,material_order=(replay[k] for k in
        ("sequence","slots","codes","memory","material_order"))
    sequence=actual
    mae,expected,record_position_error,bind_errors=(replay[k] for k in
        ("mae","expected","record_position_error","bind_errors"))
    # All structural events precede SKIN_CODE in this grammar. Payload-only
    # embeddings therefore cannot alter the frozen pre-JOINT computation.
    # Explicitly reject malformed sequence ordering before training.
    if int(torch.where(sequence.kind_ids[0]==int(RigTokenKindV6.JOINT))[0].max())>=int(slots.min()):
        raise ValueError("MATERIAL_STATIONARY_SKIN_BEFORE_JOINT")
    logits=model.axis(memory,actual,material_joint_order=material_order)["skin_code_logits"][0,slots-1]
    loss=F.cross_entropy(logits,codes)
    result=dict(loss=loss,token_ids=codes,source_codec_weight_mae=mae,
                source_codec_weight_tv=replay["tv"],
                source_codec_acceptance_metric=("SURFACE_MASS_WEIGHTED_TOTAL_VARIATION_V1"
                    if canonical is not None else "LEGACY_SURFACE_JOINT_MEAN_ABSOLUTE_ERROR"),
                frozen_target_sha256=expected["frozen_material_token_target_sha256"])
    if record_position_error is not None:
        result.update(native_free_record_topology_verified=True,
            native_record_max_position_error=record_position_error)
    if bind_errors is not None:
        result.update(canonical_stationary_bind_errors=bind_errors)
    return result


def record_proposal_binding_fields_v1(state,proposal):
    return record_proposal_source_fields_v1(state.observed_rgba,proposal)


def record_proposal_source_fields_v1(observed_rgba,proposal):
    from .material_record_condition_v1 import MaterialShapeProposalV1,tensor_pin_v1
    if type(proposal) is not MaterialShapeProposalV1:
        raise ValueError("MATERIAL_RECORD_PROPOSAL_REQUIRED")
    if proposal.source_rgba_sha256!=tensor_pin_v1(observed_rgba[:,0]):
        raise ValueError("MATERIAL_RECORD_PROPOSAL_SOURCE_DRIFT")
    return proposal.binding_fields()


def material_flow_fields_v1(model,teacher,state,manifest,*,proposal=None,sequence=None,
                            canonical=None,canonical_axis=None,observation_grid_target=None,registry=None,live_condition=None):
    live=live_condition is not None
    if live and (state is not None or canonical is None or model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"):
        raise ValueError("MATERIAL_LIVE_FLOW_RAW_CONDITION_REQUIRED")
    if model.tessa.material_domain.record_codec is not None:
        canonical_binding={}
        if model.tessa.material_domain.record_codec.policy.coordinate_space=="ANATOMICAL_REFERENCE_V1":
            from .material_canonical_frame_v1 import CanonicalGridAdapterV1
            from .material_observation_anatomical_frame_v1 import POLICY as FRAME_POLICY
            from .training_engine import content_fields_sha256
            if sequence is None or not isinstance(observation_grid_target,CanonicalGridAdapterV1):
                raise ValueError("MATERIAL_CANONICAL_FLOW_TARGET_REQUIRED")
            stationary=material_stationary_fields_v1(model,teacher,sequence,manifest,
                canonical=canonical,canonical_axis=canonical_axis,registry=registry)
            admitted=registry.get(teacher.source_qualification_key+":material_stationary_fsq")
            if not isinstance(admitted,Mapping) or any(admitted.get(k)!=v for k,v in stationary.items()):
                raise ValueError("MATERIAL_CANONICAL_FLOW_STATIONARY_RECEIPT_HOLD")
            if live and stationary["schema"]!=NATIVE_ONLY_STATIONARY_SCHEMA_V8:
                raise ValueError("MATERIAL_LIVE_FLOW_NATIVE_TARGET_RECEIPT_REQUIRED")
            tv_limit=_stationary_skin_limit_v1(admitted,canonical=True)
            canonical_binding=dict(
                observation_frame_policy=FRAME_POLICY,
                observation_grid_target_sha256=observation_grid_target.sha256(),
                independently_aligned_iris_trellis_reference_grid_qualified=True,
                observation_grid_target_is_loss_only=True,
                canonical_stationary_receipt_sha256=content_fields_sha256(dict(stationary,
                    max_admitted_source_codec_weight_tv=tv_limit)))
        elif any(x is not None for x in (canonical,canonical_axis,observation_grid_target)):
            raise ValueError("MATERIAL_LEGACY_FOREIGN_CANONICAL_FLOW")
        from .training_engine import source_surface_tensor_sha256,architecture_digest,content_fields_sha256
        from .material_record_condition_v1 import POLICY
        from .native_material_appearance_v1 import appearance_binding_v1
        if live:
            from .material_live_iris_v8 import require_live_iris_source_v8
            source=require_live_iris_source_v8(live_condition,manifest=manifest,
                source_key=teacher.source_qualification_key,asset=teacher.source_face_witness.source_asset_sha256,
                registry=registry)
            proposal_fields=record_proposal_source_fields_v1(live_condition.original_rgba,proposal)
            conditioning=dict(live_condition_source_sha256=content_fields_sha256(source),
                condition_execution_policy="FRESH_IRIS_PER_FORWARD_V8",
                frozen_material_stage_state_sha256=frozen_material_stage_state_sha256_v1(model,native_target_only=True))
            # Native-reference latent targets cannot consume priors from
            # a different reference program or pose policy.
            from .reference_pose_policy_v8 import NATIVE_REFERENCE_POLICY,LEGACY_REFERENCE_POLICY
            asset=teacher.source_face_witness.source_asset_sha256
            selected=registry.get("factory_native_reference_selection:"+asset)
            if selected is not None and live_condition.execution_sha256 is None:
                raise ValueError("MATERIAL_NATIVE_REFERENCE_RAW_EXECUTION_HOLD")
            if live_condition.execution_sha256 is not None:
                from .material_live_iris_v8 import require_raw_condition_execution_v8
                body=require_raw_condition_execution_v8(live_condition,manifest=manifest,
                    source_key=teacher.source_qualification_key,asset=asset,registry=registry)
                policy=body.get("reference_pose_policy",LEGACY_REFERENCE_POLICY)
                if selected is not None or policy==NATIVE_REFERENCE_POLICY:
                    if (not isinstance(selected,Mapping) or policy!=NATIVE_REFERENCE_POLICY
                            or selected.get("dataset_manifest_sha256")!=manifest
                            or selected.get("source_asset_sha256")!=asset
                            or selected.get("reference_program_sha256")!=canonical.reference_program_sha256
                            or body.get("canonical_pose_program_sha256")!=canonical.reference_program_sha256):
                        raise ValueError("MATERIAL_NATIVE_REFERENCE_FLOW_PROGRAM_DRIFT")
                    conditioning["reference_pose_policy"]=policy
                from .material_live_iris_v8 import require_raw_condition_proposal_join_v8
                conditioning["raw_condition_proposal_join_sha256"]=require_raw_condition_proposal_join_v8(
                    live_condition,proposal,manifest=manifest,source_key=teacher.source_qualification_key,
                    asset=teacher.source_face_witness.source_asset_sha256,registry=registry)
        else:
            proposal_fields=record_proposal_binding_fields_v1(state,proposal)
            conditioning=dict(original_image_tokens_sha256=source_surface_tensor_sha256(state.observed_image_tokens),
                condition_H_sha256=source_surface_tensor_sha256(state.local_features),
                condition_query_xyz_sha256=source_surface_tensor_sha256(state.query_xyz),
                condition_triplanes_sha256=source_surface_tensor_sha256(state.scene_triplanes),
                observed_rgba_sha256=source_surface_tensor_sha256(state.observed_rgba),
                observed_camera_sha256=None if state.camera_features is None else source_surface_tensor_sha256(state.camera_features),
                generated_view_count=state.generated_view_count,
                scene_conditioning_authority=state.scene_conditioning_authority,
                generation_checkpoint_sha256=state.generating_checkpoint_sha256,
                frozen_material_stage_state_sha256=frozen_material_stage_state_sha256_v1(model))
        return dict(**_record_trial_binding_v1(model),**canonical_binding,**conditioning,
            schema=("RSSvNext.ImageConditionedCanonicalRecordLiveFlowSource.v8.1" if live
                    else "RSSvNext.ImageConditionedCanonicalRecordFlowSource.v5" if canonical_binding
                    else "RSSvNext.ImageConditionedRecordFlowSource.v1"),
            admission_status="QUALIFIED_SAME_ACTOR_NATIVE_AND_OBSERVATIONS",
            dataset_manifest_sha256=manifest,source_qualification_key=teacher.source_qualification_key,
            source_asset_sha256=teacher.source_face_witness.source_asset_sha256,
            source_face_witness_sha256=teacher.source_face_witness.receipt_sha256(),
            native_skin_sha256=tensor_sha256_v1(teacher.native_skin),
            native_skin_joint_order_sha256=teacher.native_skin_joint_order_sha256,
            axis_teacher_sequence_sha256=teacher.axis_teacher_sequence_sha256,
            native_material_appearance_binding_sha256=appearance_binding_v1(teacher,manifest),
            material_condition_policy=POLICY,
            proposal_binding_sha256=content_fields_sha256(proposal_fields),
            architecture_sha256=architecture_digest(model.cfg),
            same_actor_independently_qualified=True,
            native_material_codec_and_stationary_fsq_qualified=True,
            native_latent_target_only_not_flow_condition=True,
            upstream_shape_execution_independently_qualified=True)
    if proposal is not None:
        raise ValueError("MATERIAL_LEGACY_FOREIGN_PROPOSAL")
    from .training_engine import source_surface_tensor_sha256,architecture_digest
    from .native_material_appearance_v1 import appearance_binding_v1
    return dict(schema="RSSvNext.ImageConditionedMaterialFlowSource.v13",
        native_material_appearance_binding_sha256=appearance_binding_v1(teacher,manifest),
        material_appearance_policy="NATIVE_FACE_BARYCENTRIC_BASE_COLOR_OPACITY_V1",
        material_joint_numerical_policy="FP32_PROJECTION_NUMERICAL_TIE_HOLD_V1",
        material_common_rest_policy="CLASS_MEAN_LIFT_FP64_V1",
        material_seam_skin_policy="SOURCE_CENTERED_SKIN_CONTRAST_V1",
        material_incidence_policy="LEARNED_METRIC_QUOTIENT_CLIQUE_V1",
        material_part_support_policy="DECLARED_PART_HARD_SKIN_EXACT_P1_ENERGY_V1",
        material_part_grounding_policy="NATIVE_P1_FULL_BANK_COMPONENT_ATTENTION_V1",
        material_joint_readout_policy="CONTENT_ADDRESSED_CONSUMPTION_V1",
        axis_skin_payload_policy="SKIN_CODE_ONLY_V1",
        material_condition_policy="PAIRED_H_AND_COMPLETE_ADDRESSED_TRIPLANE_V2",
        material_mechanics_pivot_policy="PREDICTED_PREJOINT_HARD_BIN_V1",
        admission_status="QUALIFIED_SAME_ACTOR_NATIVE_AND_OBSERVATIONS",
        dataset_manifest_sha256=manifest,source_qualification_key=teacher.source_qualification_key,
        source_asset_sha256=teacher.source_face_witness.source_asset_sha256,
        source_face_witness_sha256=teacher.source_face_witness.receipt_sha256(),
        native_skin_sha256=tensor_sha256_v1(teacher.native_skin),
        native_skin_joint_order_sha256=teacher.native_skin_joint_order_sha256,
        axis_teacher_sequence_sha256=teacher.axis_teacher_sequence_sha256,
        # Model-derived evidence, NOT native teacher truth. Bind the exact
        # consumed carrier and its physical sampling addresses, not just
        # original pixels and a claimed generator checkpoint.
        condition_H_sha256=source_surface_tensor_sha256(state.local_features),
        condition_query_xyz_sha256=source_surface_tensor_sha256(state.query_xyz),
        condition_triplanes_sha256=source_surface_tensor_sha256(state.scene_triplanes),
        generated_view_count=state.generated_view_count,
        observed_rgba_sha256=source_surface_tensor_sha256(state.observed_rgba),
        observed_camera_sha256=(None if state.camera_features is None else
                                 source_surface_tensor_sha256(state.camera_features)),
        scene_conditioning_authority=state.scene_conditioning_authority,
        generation_checkpoint_sha256=state.generating_checkpoint_sha256,
        architecture_sha256=architecture_digest(model.cfg),
        frozen_material_stage_state_sha256=frozen_material_stage_state_sha256_v1(model),
        same_actor_independently_qualified=True,
        native_material_codec_and_stationary_fsq_qualified=True,
        native_latent_target_only_not_flow_condition=True)


def material_flow_objective_v1(model,*,state=None,teacher,sequence,manifest,registry,generator=None,proposal=None,
        canonical=None,canonical_axis=None,observation_grid_target=None,live_condition=None):
    from .native_factory_source_use_v8 import require_native_objective_source_v8
    require_native_objective_source_v8(teacher,registry)
    from .contracts import RSSvNextSceneState
    domain=model.tessa.material_domain
    live=live_condition is not None
    if (domain.training or not domain.flow.training
        or (live and state is not None)
        or (not live and (not isinstance(state,RSSvNextSceneState) or any(p.requires_grad for p in model.iris.parameters())))
        or any(p.requires_grad for n,p in domain.named_parameters() if not n.startswith("flow."))
        or any(p.requires_grad for p in model.axis.parameters())
        or any(p.requires_grad for p in model.mira.parameters())):
        raise ValueError("MATERIAL_FLOW_FROZEN_CODEC_REQUIRED")
    expected=material_flow_fields_v1(model,teacher,state,manifest,proposal=proposal,
        sequence=sequence,canonical=canonical,canonical_axis=canonical_axis,
        observation_grid_target=observation_grid_target,registry=registry,live_condition=live_condition)
    row=registry.get(teacher.source_qualification_key+":material_flow")
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("MATERIAL_FLOW_SOURCE_BINDING")
    if live:
        from .material_live_iris_v8 import encode_live_iris_condition_v8
        state=encode_live_iris_condition_v8(model,live_condition,manifest=manifest,
            source_key=teacher.source_qualification_key,asset=teacher.source_face_witness.source_asset_sha256,
            registry=registry)
    if (state.local_features.ndim!=3 or state.local_features.shape[0]!=1
        or state.local_features.shape[-1]!=model.cfg.iris.local_feature_dim
        or state.query_xyz.shape!=(*state.local_features.shape[:2],3)
        or state.scene_triplanes.ndim!=5 or state.scene_triplanes.shape[:2]!=(1,3)
        or any(not bool(torch.isfinite(v).all()) for v in
            (state.local_features,state.query_xyz,state.scene_triplanes))
        or state.query_xyz.requires_grad
        or any(v.requires_grad!=live for v in (state.local_features,state.scene_triplanes))):
        raise ValueError("MATERIAL_FLOW_FROZEN_CONDITION_DOMAIN")
    if domain.record_codec is not None:
        # Separate external execution receipt; matching tensor digests alone
        # cannot establish actual upstream checkpoint execution.
        pf=record_proposal_binding_fields_v1(state,proposal)
        admitted=registry.get(teacher.source_qualification_key+":record_proposal")
        if (not isinstance(admitted,Mapping) or admitted.get("upstream_execution_qualified") is not True
            or admitted.get("dataset_manifest_sha256")!=manifest
            or admitted.get("source_qualification_key")!=teacher.source_qualification_key
            or any(admitted.get(k)!=v for k,v in pf.items())):
            raise ValueError("MATERIAL_RECORD_UPSTREAM_PROPOSAL_NOT_ADMITTED")
        with torch.no_grad():
            (z,targets),_,_,_=_encode(model,teacher,sequence,manifest,registry,canonical=canonical)
        # targets are source-only reconstruction addresses, never memory.
        del targets
        if canonical is not None:
            memory,frame=domain.record_flow_memory_v1(state,proposal,return_frame=True,live_h=live)
            result=domain.flow.loss(z,memory,generator=generator)
            frame_loss=frame.supervision_loss(observation_grid_target)
            result.update(loss=result["loss"]+frame_loss,observation_frame_loss=frame_loss)
            result["weighted_terms"]["observation_frame"]=(frame_loss,1.)
            return result
        memory=domain.record_flow_memory_v1(state,proposal)
        return domain.flow.loss(z,memory,generator=generator)
    with torch.no_grad():
        z,_,_,_=_encode(model,teacher,sequence,manifest,registry)
    # The only evidence condition is image-derived H at its own canonical
    # addresses; both native sets remain target endpoints, never memory.
    return domain.flow.loss(z,state.local_features.detach(),query_xyz=state.query_xyz.detach(),
                            scene_triplanes=state.scene_triplanes.detach(),generator=generator)


NATIVE_DUAL_MIRA_ACTIVE_PREFIXES=(
    "mira.codec.vertex_encode.", "mira.codec.joint_encode.", "mira.codec.latent_head.",
    "mira.native_dual_relation.base.", "mira.native_dual_relation.extension.",
    "mira.native_dual_relation.dual.",
)


def _native_dual_stage_policy_v1(model,stage):
    if getattr(model.mira,"native_dual_relation",None) is None:
        return False
    if stage!=NATIVE_STAGE:
        raise ValueError("MIRA_NATIVE_DUAL_NON_NATIVE_STAGE_HOLD")
    return True


def configure_material_stage_v1(model,stage,*,live_iris=False):
    """Freeze explicitly BEFORE optimizer creation; no old optimizer moments."""
    if stage not in (NATIVE_STAGE,TOKEN_STAGE,FLOW_STAGE,OBSERVATION_POSE_STAGE,EDIT_STAGE):
        raise ValueError("MATERIAL_TRAINING_STAGE")
    if type(live_iris) is not bool or (live_iris and (stage!=FLOW_STAGE
            or model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8")):
        raise ValueError("MATERIAL_LIVE_IRIS_STAGE")
    if (model.axis.config.skin_payload_only is not True
        or model.axis.config.material_joint_readout is not True):
        raise ValueError("MATERIAL_STATIONARY_SKIN_PAYLOAD_ISOLATION_REQUIRED")
    native_dual=_native_dual_stage_policy_v1(model,stage)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False);p.grad=None
    domain=model.tessa.material_domain
    if stage==NATIVE_STAGE:
        for m in (domain,model.axis,model.mira,model.surface_mechanics_context):
            m.train();m.requires_grad_(True)
        for m in (model.humanoid_semantic_auxiliary,model.humanoid_body_aligner,
                  model.body_aligned_xyz_to_control,model.humanoid_auxiliary_joint_owner):
            if m is not None:
                m.train();m.requires_grad_(True)
        domain.flow.eval();domain.flow.requires_grad_(False)
        if native_dual:
            # Actual source FSQ encoder + selected relation field only. Keep
            # historical module keys, but never put dead decoder weights in AdamW.
            for name,m in model.mira.named_children():
                if name not in ("codec","native_dual_relation"):
                    m.eval();m.requires_grad_(False)
            for name,m in model.mira.codec.named_children():
                if name not in ("vertex_encode","joint_encode","latent_head","quantizer"):
                    m.eval();m.requires_grad_(False)
        if getattr(domain,"record_bind_relation",None) is not None:
            model.anchor_face_correspondence.train();model.anchor_face_correspondence.requires_grad_(True)
            model.open_pin_vertex.train();model.open_pin_vertex.requires_grad_(True)
        if domain.record_codec is not None:
            for m in (domain.encode_blocks,domain.decode_blocks,domain.surface_code,
                      domain.surface_decode,domain.xyz_delta,domain.edge_head,domain.face_head,
                      domain.record_pose_bridge,domain.record_edit_policy):
                if m is not None:
                    m.eval();m.requires_grad_(False)
    elif stage==TOKEN_STAGE:
        model.axis.skin_embedding.requires_grad_(True)
        model.axis.skin_code_head.requires_grad_(True)
    elif stage==FLOW_STAGE:
        domain.flow.train();domain.flow.requires_grad_(True)
        if live_iris:
            model.iris.train();model.iris.requires_grad_(True)
    elif stage==EDIT_STAGE:
        if model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8":
            raise ValueError("MATERIAL_EDIT_TRAINING_V8_REQUIRED")
        domain.record_edit_policy.train()
        domain.record_edit_policy.requires_grad_(True)
        # Sparse H/G transport is actually consumed by retained/ADD edit
        # mechanics, not by the native codec or observation matrix warmup.
        domain.record_pose_bridge.fuse.train()
        domain.record_pose_bridge.fuse.requires_grad_(True)
    else:
        if model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8":
            raise ValueError("MATERIAL_OBSERVATION_POSE_V8_REQUIRED")
        # Only the matrix-producing attention/head are optimized. Fuse is
        # consumed by sparse shape transport, not this objective.
        bridge=domain.record_pose_bridge
        for m in (bridge.read,bridge.pose,bridge.pose_context):
            if m is not None:
                m.train();m.requires_grad_(True)
    return tuple(n for n,p in model.named_parameters() if p.requires_grad)


class NativeMaterialTrainerV1:
    """Executable stage trainer, fresh optimizer scope and finite gradient gate."""
    def __init__(self,model,optimizer,stage,*,live_iris=False):
        self.model,self.optimizer,self.stage=model,optimizer,stage
        if type(live_iris) is not bool or (live_iris and (stage!=FLOW_STAGE
                or model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8")):
            raise ValueError("MATERIAL_LIVE_IRIS_STAGE")
        self.live_iris=live_iris
        if stage not in (NATIVE_STAGE,TOKEN_STAGE,FLOW_STAGE,OBSERVATION_POSE_STAGE,EDIT_STAGE) or optimizer.state:
            raise ValueError("MATERIAL_TRAINER_FRESH_STAGE_OPTIMIZER_REQUIRED")
        self.owners=tuple(n for n,p in model.named_parameters() if p.requires_grad)
        self.native_dual=_native_dual_stage_policy_v1(model,stage)
        from .experts.axis.native_readout_learning_v77 import NativeAxisV77AdamW
        self.axis_readout_v77=isinstance(optimizer,NativeAxisV77AdamW)
        if self.axis_readout_v77 and (not self.native_dual or stage!=NATIVE_STAGE
                or not optimizer.owns_readouts(model)):
            raise ValueError("MATERIAL_V77_OPTIMIZER_PROFILE_REQUIRED")
        if self.native_dual:
            actual={n for n in self.owners if n.startswith("mira.")}
            expected={n for n,p in model.named_parameters() if n.startswith(NATIVE_DUAL_MIRA_ACTIVE_PREFIXES)}
            if not expected or actual!=expected:
                raise ValueError("MIRA_NATIVE_DUAL_OPTIMIZER_OWNER_SCOPE")
        expected_prefixes={
            EDIT_STAGE:EDIT_OWNERS,
            OBSERVATION_POSE_STAGE:OBSERVATION_POSE_OWNERS,
            FLOW_STAGE:("tessa.material_domain.flow.",),
            TOKEN_STAGE:("axis.skin_embedding.","axis.skin_code_head."),
            NATIVE_STAGE:("tessa.material_domain.","axis.","mira.","surface_mechanics_context.",
                          "humanoid_semantic_auxiliary.","humanoid_body_aligner.",
                          "body_aligned_xyz_to_control.","humanoid_auxiliary_joint_owner.",
                          "anchor_face_correspondence.","open_pin_vertex."),
        }[stage]
        if self.live_iris:
            expected_prefixes+=("iris.",)
            if not all(any(n.startswith(p) for n in self.owners) for p in expected_prefixes):
                raise ValueError("MATERIAL_LIVE_IRIS_OWNERS")
        if (not self.owners or any(not n.startswith(expected_prefixes) for n in self.owners)
            or (stage==NATIVE_STAGE and any(n.startswith("tessa.material_domain.flow.") for n in self.owners))):
            raise ValueError("MATERIAL_TRAINER_OWNER_DRIFT")
        self.binding=qualify_rss_vnext_optimizer_ownership_v1(model,optimizer)
        if self.binding.optimizer_registered_frozen_parameter_tensors:
            raise ValueError("MATERIAL_TRAINER_FROZEN_PARAMETER_REGISTERED")
        self.global_step=0

    def _validate_step(self,result_validator,max_grad_norm):
        if tuple(n for n,p in self.model.named_parameters() if p.requires_grad)!=self.owners:
            raise ValueError("MATERIAL_TRAINER_OWNER_DRIFT")
        if qualify_rss_vnext_optimizer_ownership_v1(self.model,self.optimizer)!=self.binding:
            raise ValueError("MATERIAL_TRAINER_OPTIMIZER_BINDING_DRIFT")
        if result_validator is not None and not callable(result_validator):
            raise ValueError("MATERIAL_TRAINER_RESULT_VALIDATOR")
        if max_grad_norm is not None and (type(max_grad_norm) not in (int,float)
                or not math.isfinite(max_grad_norm) or max_grad_norm<=0):
            raise ValueError("MATERIAL_TRAINER_GRADIENT_CLIP_DOMAIN")

    def _forward(self,kwargs,result_validator,gradient_audit_max_elements,gradient_required_routes):
        objective={
            EDIT_STAGE:self.model.material_edit_training_objective_v1,
            OBSERVATION_POSE_STAGE:self.model.material_observation_pose_objective_v1,
            NATIVE_STAGE:self.model.native_material_objective_v1,
            TOKEN_STAGE:self.model.material_token_objective_v1,
            FLOW_STAGE:self.model.material_flow_objective_v1,
        }[self.stage]
        if self.stage==FLOW_STAGE and (kwargs.get("live_condition") is not None)!=self.live_iris:
            raise ValueError("MATERIAL_LIVE_IRIS_TRAINER_PROFILE_DRIFT")
        result=objective(**kwargs)
        loss=result.get("loss") if isinstance(result,Mapping) else None
        if not isinstance(loss,Tensor) or loss.ndim!=0 or not loss.requires_grad or not bool(torch.isfinite(loss)):
            raise ValueError("MATERIAL_TRAINER_SCALAR_DIFFERENTIABLE_FINITE_LOSS_REQUIRED")
        # Validate the actual same forward, before any backward or update.
        if result_validator is not None:
            result_validator(result)
        if gradient_audit_max_elements is not None:
            from .training_gradient_interference_v1 import audit_exact_material_gradient_reachability_v1
            if self.stage==NATIVE_STAGE:
                weights=kwargs.get("weights",NativeMaterialWeightsV1())
                terms={k:(v,getattr(weights,k)) for k,v in result["terms"].items()}
            elif self.stage==TOKEN_STAGE:
                terms={"stationary_fsq_token":(result["loss"],1.)}
            else:
                terms=result.get("weighted_terms")
                if not terms:
                    raise ValueError("MATERIAL_STAGE_EXACT_TERM_BREAKDOWN_REQUIRED")
            audit=audit_exact_material_gradient_reachability_v1(
                named_parameters=self.model.named_parameters(),loss_terms=terms,
                total_loss=result["loss"],max_trainable_elements=gradient_audit_max_elements,
                required_routes=gradient_required_routes)
            if not audit["required_routes_connected"]:
                raise RuntimeError("MATERIAL_EXACT_GRADIENT_ROUTE_HOLD:"+str(audit["route_failures"]))
            result["gradient_reachability"]=audit
        elif gradient_required_routes is not None:
            raise ValueError("MATERIAL_EXACT_GRADIENT_AUDIT_REQUIRED")
        return result

    def _gradient_gate(self,gradients):
        required={
            EDIT_STAGE:("tessa.material_domain.record_edit_policy.score.",
                        "tessa.material_domain.record_edit_policy.delta.",
                        "tessa.material_domain.record_pose_bridge.fuse."),
            OBSERVATION_POSE_STAGE:OBSERVATION_POSE_OWNERS,
            FLOW_STAGE:("tessa.material_domain.flow.",),
            TOKEN_STAGE:("axis.skin_embedding.","axis.skin_code_head."),
            NATIVE_STAGE:("tessa.material_domain.","axis.","mira.codec."),
        }[self.stage]
        if self.live_iris:required+=("iris.",)
        if self.native_dual:
            required+=NATIVE_DUAL_MIRA_ACTIVE_PREFIXES
        # Historical pose configs did not have a forest-context owner.
        optional_pose_context="tessa.material_domain.record_pose_bridge.pose_context."
        if self.stage==OBSERVATION_POSE_STAGE and not any(n.startswith(optional_pose_context) for n in self.owners):
            required=tuple(p for p in required if p!=optional_pose_context)
        if any(not any(n.startswith(prefix) for n in gradients) for prefix in required):
            raise RuntimeError("MATERIAL_TRAINER_GRADIENT_GATE")
        from .native_execution_v1 import native_execution_mode_v1, native_gradients_finite_v1
        valid = (native_gradients_finite_v1(gradients) if native_execution_mode_v1() != "baseline"
                 else all(bool(torch.isfinite(g).all()) for g in gradients.values()))
        if not valid:
            raise RuntimeError("MATERIAL_TRAINER_GRADIENT_GATE")
        return required

    def _commit_step(self,gradients,max_grad_norm,audit_executed):
        required=self._gradient_gate(gradients)
        # Distinguish connected zero from disconnected; do not require a
        # nonzero gradient at convergence. Avoid full FP64 gradient copies.
        from .native_execution_v1 import native_execution_mode_v1, native_gradient_norms_v1
        if native_execution_mode_v1() != "baseline":
            norms = native_gradient_norms_v1(gradients)
        else:
            norms={n:float(torch.linalg.vector_norm(g.detach(),dtype=torch.float64 if g.dtype==torch.float64 else torch.float32))
                   for n,g in gradients.items()}
        total_norm=math.hypot(*norms.values())
        if not math.isfinite(total_norm):
            raise RuntimeError("MATERIAL_TRAINER_GRADIENT_NORM_NONFINITE")
        if max_grad_norm is not None:
            # V77 step size must not be silently rescaled by AdamW clipping.
            ps=(self.optimizer.ordinary_parameters() if self.axis_readout_v77
                else self.model.parameters())
            torch.nn.utils.clip_grad_norm_(
                [p for p in ps if p.requires_grad and p.grad is not None],
                max_grad_norm,error_if_nonfinite=True)
        self.optimizer.step()
        self.global_step+=1
        receipt=dict(stage=self.stage,global_step=self.global_step,
            optimizer_binding_sha256=self.binding.binding_sha256,
            gradient_tensor_count=len(gradients),
            connected_zero_tensor_count=sum(v==0. for v in norms.values()),
            disconnected_tensor_count=len(self.owners)-len(gradients),
            preclip_global_norm=total_norm,max_grad_norm=max_grad_norm,
            required_owner_gradient_norms={prefix:math.hypot(*(v for n,v in norms.items()
                if n.startswith(prefix))) for prefix in required},
            exact_gradient_audit_executed=audit_executed)
        if self.axis_readout_v77:
            receipt.update(axis_readout_policy="V77_DIRECT_DAMPED_STATELESS_SGD_V1",
                axis_readout_update=self.optimizer.last_report,clip_scope="ADAMW_ONLY")
            if self.optimizer.post_graph_role_v81:
                from .experts.axis.native_post_graph_role_v81 import POLICY_V81
                receipt["post_graph_role_policy"]=POLICY_V81
        return receipt

    def _backward_result_v1(self,result):
        if self.axis_readout_v77 and "axis_readout_inputs_v77" not in result:
            raise ValueError("MATERIAL_V77_EXACT_LIVE_READOUT_INPUTS_REQUIRED")
        if self.axis_readout_v77 and (self.optimizer.post_graph_role_v81!=("axis_role_inputs_v81" in result)):
            raise ValueError("MATERIAL_V81_EXACT_LIVE_ROLE_INPUTS_REQUIRED")
        if not self.axis_readout_v77 and "axis_role_inputs_v81" in result:
            raise ValueError("MATERIAL_V81_OPTIMIZER_REQUIRED")
        result["loss"].backward()
        if self.axis_readout_v77:
            self.optimizer.prepare_direct(result["axis_readout_inputs_v77"],
                role_inputs=result.get("axis_role_inputs_v81"))

    def train_step(self,*,gradient_audit_max_elements=None,gradient_required_routes=None,
            result_validator=None,max_grad_norm=None,**kwargs):
        self._validate_step(result_validator,max_grad_norm)
        self.optimizer.zero_grad(set_to_none=True)
        result=self._forward(kwargs,result_validator,gradient_audit_max_elements,gradient_required_routes)
        self._backward_result_v1(result)
        gradients={n:p.grad for n,p in self.model.named_parameters() if p.requires_grad and p.grad is not None}
        result["optimizer_step_receipt"]=self._commit_step(
            gradients,max_grad_norm,gradient_audit_max_elements is not None)
        return result

    def train_ragged_step(self,invocations,*,actor_count,max_grad_norm=None,
            gradient_audit_max_elements=None,gradient_required_routes=None):
        """One equal-actor mean update; one live forward graph at a time.

        Each invocation yields (objective kwargs, actual-forward validator).
        Separate per-actor gradients prevent prior actors hiding disconnected
        owners. A short final group divides by its actual count.
        """
        if self.axis_readout_v77:
            # Mean per-actor inverse-Gram directions are not a pooled metric.
            raise ValueError("MATERIAL_V77_RAGGED_CONDITIONING_PENDING")
        if type(actor_count) is not int or actor_count<1:
            raise ValueError("MATERIAL_RAGGED_ACTOR_COUNT")
        self._validate_step(None,max_grad_norm)
        named=tuple((n,p) for n,p in self.model.named_parameters() if p.requires_grad)
        params=tuple(p for _,p in named)
        self.optimizer.zero_grad(set_to_none=True)
        summaries=[]
        try:
            for kwargs,validator in invocations:
                if len(summaries)>=actor_count or not isinstance(kwargs,Mapping) or not callable(validator):
                    raise ValueError("MATERIAL_RAGGED_INVOCATION_DOMAIN")
                result=self._forward(kwargs,validator,gradient_audit_max_elements,gradient_required_routes)
                raw=torch.autograd.grad(result["loss"],params,allow_unused=True)
                grads={n:g for (n,_),g in zip(named,raw) if g is not None}
                self._gradient_gate(grads)
                with torch.no_grad():
                    for (_,p),g in zip(named,raw):
                        if g is None:continue
                        if p.grad is None:p.grad=g.detach().div(actor_count)
                        else:p.grad.add_(g.detach(),alpha=1./actor_count)
                terms=result.get("terms")
                if terms is None:terms={k:v[0] for k,v in result.get("weighted_terms",{}).items()}
                if not terms and self.stage==TOKEN_STAGE:terms={"stationary_fsq_token":result["loss"]}
                summaries.append(dict(loss=float(result["loss"].detach()),
                    terms={k:float(v.detach()) for k,v in terms.items()},
                    gradient_tensor_count=len(grads)))
                del result,raw,grads,terms,kwargs,validator,g
            if len(summaries)!=actor_count:
                raise ValueError("MATERIAL_RAGGED_ACTOR_COUNT_DRIFT")
            gradients={n:p.grad for n,p in named if p.grad is not None}
            receipt=self._commit_step(gradients,max_grad_norm,gradient_audit_max_elements is not None)
        except Exception:
            self.optimizer.zero_grad(set_to_none=True)
            raise
        receipt.update(actor_count=actor_count,reduction="EQUAL_ACTOR_MEAN_V1")
        return dict(loss=sum(x["loss"] for x in summaries)/actor_count,
            actor_summaries=summaries,optimizer_step_receipt=receipt)


def build_material_mesh_candidate_v1(model,state,out,faces,*,mechanics_context,normals,components):
    """Use the existing indexed mesh bridge; no seed or source rebind."""
    from .animation_ready_mesh import RSSvNextStructuralMeshCandidate
    from .material_domain_v1 import MATERIAL_MESH_AUTHORITY_V1
    local=model.iris.query(state.scene_triplanes,out.xyz)
    h=local["H"]
    geometry={**local,"unsigned_distance":F.softplus(model.udf(h)).squeeze(-1),
              "sign_logit":model.sign_logit(h).squeeze(-1)}
    mesh=RSSvNextStructuralMeshCandidate(topology_token_ids=(),
        source_authority=MATERIAL_MESH_AUTHORITY_V1,topology_court=None,
        base_vertices_iris=out.xyz,rest_vertices_iris=out.xyz,faces=faces,
        vertex_component_ids=components,face_component_ids=components[faces[:,0]],
        local_features=h,normals=normals,geometry=geometry,
        semantic_logits=model.semantic(h)+model.semantic_structure.assign(h,state.region_slot_features),
        presentation_role_logits=model.presentation_role_head(h),
        presentation_role_schema_id=model.cfg.semantic_role_schema_id,
        affordance_logits=model.affordance(h),graphics_logits=model.graphics(h),
        static_quality_logits=model.deformation_quality(h),
        mechanics_local_features=mechanics_context)
    mesh.validate()
    return mesh


MATERIAL_DISPATCH_POLICY_V1="CHECKPOINT_SELECTED_MATERIAL_FLOW_EULER32_V1"
MATERIAL_DISPATCH_STEPS_V1=32


def material_dispatch_seed_v1(source_binding_sha256,generation_checkpoint_sha256):
    from hashlib import sha256
    pins=(source_binding_sha256,generation_checkpoint_sha256)
    if any(type(p) is not str or len(p)!=64 or any(c not in "0123456789abcdef" for c in p)
           for p in pins):
        raise ValueError("MATERIAL_DISPATCH_SOURCE_GENERATION_PIN")
    return int.from_bytes(sha256(("|".join((*pins,MATERIAL_DISPATCH_POLICY_V1))).encode("ascii")).digest()[:8],
                          "big")%(2**63)


def read_native_factorized_core_v1(model,out,memory,canonical_adapter,*,latent=None,fit_parents=None,explicit_parents=None):
    """The same source-free graph/bind/TRS readout for native fit and free replay.

    Fit parents only choose the already verified AE action address order for
    the downstream differentiable replay, never enter graph prediction.
    Free replay derives one order from raw predicted edges without repair.
    Skin/semantic control authority is not minted here.
    """
    from .material_canonical_frame_v1 import CanonicalGridAdapterV1
    from .native_local_trs_pose_v1 import native_local_trs_worlds_v1
    axis=model.axis;cfg=axis.config
    if (not cfg.factorized_native_graph or not isinstance(canonical_adapter,CanonicalGridAdapterV1)
            or out.articulation_h.ndim!=3 or out.articulation_h.shape[0]!=1):
        raise ValueError("MATERIAL_FACTORIZED_NATIVE_CORE_POLICY")
    n=out.articulation_h.shape[1]
    graph=axis.read_factorized_native_graph_v1(memory,joint_count=n)
    selected=getattr(axis,"v155_latent_parent",None) is not None
    if explicit_parents is not None and (not selected or fit_parents is not None):
        raise ValueError("MARS_EXPLICIT_GRAPH_POLICY")
    if selected:
        from .material_canonical_frame_v1 import canonical_axis_bins_v1
        from .material_record_exchange_v1 import CoupledMaterialRecordLatentsV1
        if (type(latent) is not CoupledMaterialRecordLatentsV1
                or latent.articulation.shape[:2]!=(1,n)
                or getattr(axis,"v156_latent_mechanics",None) is None
                or not bool(torch.isfinite(latent.articulation).all())):
            raise ValueError("MATERIAL_NATIVE_ADDRESS_LATENT_REQUIRED")
        raw_z=latent.articulation[0].float()
        bins=canonical_axis_bins_v1(raw_z[:,:3],canonical_adapter,
            coord_min=cfg.coord_min,coord_max=cfg.coord_max,coord_bins=cfg.coord_bins)
        if explicit_parents is None:
            parent_logits=axis.v155_latent_parent(raw_z)
        else:
            from .mars_physical_target_lane_v1 import explicit_parent_logits_v1
            parent_logits=explicit_parent_logits_v1(raw_z,explicit_parents,allow_forest=cfg.allow_deform_forest)
        graph={**graph,"parent_logits":parent_logits,
            "coord_logits":raw_z.new_full((n,3,cfg.coord_bins),-16.).scatter_(-1,bins[...,None],0.)}

    if fit_parents is None:
        identity,pose=axis.read_factorized_native_mechanics_v1(graph)
        order=identity["order"];parents=identity["causal_parents"]
    else:
        if (type(fit_parents) is not tuple or len(fit_parents)!=n
                or any(type(p) is not int or p< -1 or p>=i for i,p in enumerate(fit_parents))):
            raise ValueError("MATERIAL_FACTORIZED_NATIVE_FIT_ADDRESS")
        order=tuple(range(n));parents=fit_parents;identity=None
        pose=None
    logits=graph["coord_logits"][list(order)]
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("MATERIAL_FACTORIZED_NATIVE_COORD_NONFINITE")
    grid=cfg.coord_min+torch.arange(cfg.coord_bins,device=logits.device,dtype=logits.dtype)/(cfg.coord_bins-1)*(cfg.coord_max-cfg.coord_min)
    hard=grid[logits.argmax(-1)]
    if bool((hard.abs()>1+1e-9).any()):
        raise ValueError("MATERIAL_FACTORIZED_NATIVE_GRID_SUPPORT")
    soft=(logits.softmax(-1)*grid).sum(-1)
    xyz=canonical_adapter.to_anatomical(hard+(soft-soft.detach())).float()
    if selected:xyz=raw_z[list(order),:3]
    hidden=graph["hidden"][list(order)]
    if pose is None:pose=axis.read_native_reference_trs_v1(hidden,parents)
    # The model's material bind decoder consumes the SAME action ordering.
    ordered=replace(out,articulation_h=out.articulation_h[:,list(order)])
    bind=model.tessa.material_domain.record_bind_relation.decode_native(ordered,xyz)
    residual_base={}
    if selected:
        from .experts.axis.native_latent_readout_v181 import apply_native_mechanics_residual_v181
        if fit_parents is not None:
            residual_base=dict(native_residual_base=dict(bind_parameters=bind.parameters,pose=pose))
        bind,pose=apply_native_mechanics_residual_v181(axis.v156_latent_mechanics,
            raw_z[list(order)],bind,pose)

    # Training uses the existing reference loss's FK/inverse bind owner;
    # avoid a second differentiable replay in the same objective.
    runtime={} if fit_parents is not None else dict(
        worlds=native_local_trs_worlds_v1(parents,pose["translation"],pose["rotation6d"],pose["logscale"]),
        inverse_bind=bind.inverse_bind())
    return dict(graph_output=graph,graph_identity=identity,material_order=order,
        parents=parents,joint_xyz=xyz,joint_hidden=hidden,ordered=ordered,pose=pose,
        bind_relation=bind,**runtime,**residual_base,
        parent_control_frame_6d=axis.read_native_parent_control_v1(hidden,parents),
        source_graph_input=False,fit_parent_addresses=fit_parents is not None,
        skin_generated=False,executable_authority=False)


def run_generated_material_mechanics_v1(model,out,faces,*,
        executable_constraint_operators=RIG_CONSTRAINT_OPERATOR_IDS_V1,canonical_adapter=None,
        native_graph_core_only=False,native_post_graph_roles=False,native_dual_chart=False,
        native_dual_proposal=None,native_dual_checkpoint_sha256=None,native_dual_max_weights=None,
        native_latent=None):
    """Shared actual AXIS generation and MIRA hard FSQ decode on bind addresses.

    No teacher sequence, skin, or source alignment. Recompute all topology-
    dependent semantic, surface and articulation conditioning on each call.
    This function only proposes mechanics; no seam/physical/product admission.
    """
    if (type(native_graph_core_only) is not bool or type(native_post_graph_roles) is not bool
            or (native_post_graph_roles and not native_graph_core_only)):
        raise ValueError("MATERIAL_NATIVE_GRAPH_CORE_POLICY")
    if (type(native_dual_chart) is not bool or (native_dual_chart and not native_graph_core_only)
            or (native_dual_proposal is not None and (not native_dual_chart
                or native_dual_checkpoint_sha256 is None))
            or (native_dual_proposal is None and native_dual_checkpoint_sha256 is not None)
            or (native_dual_chart and (type(native_dual_max_weights) is not int or native_dual_max_weights<1))
            or (not native_dual_chart and native_dual_max_weights is not None)):
        raise ValueError("MATERIAL_NATIVE_DUAL_FREE_CHART_POLICY")
    if model.training or model.axis.training or model.mira.training:
        raise ValueError("MATERIAL_INFERENCE_REQUIRES_EVAL")
    if (not isinstance(executable_constraint_operators,(list,tuple))
        or len(set(executable_constraint_operators))!=len(executable_constraint_operators)
        or any(x not in RIG_CONSTRAINT_OPERATOR_IDS_V1 for x in executable_constraint_operators)):
        raise ValueError("MATERIAL_DISPATCH_CONSTRAINT_CAPABILITY_DOMAIN")
    if (faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype!=torch.long or not len(faces)
            or faces.device!=out.xyz.device or bool(((faces<0)|(faces>=out.xyz.shape[1])).any())):
        raise ValueError("MATERIAL_GENERATED_MECHANICS_FACE_DOMAIN")
    semantic_context=_material_semantic_context(model,out,faces)
    alignment=_material_body_alignment(model,out,faces)
    memory=_memory(model,out,faces,semantic_context=semantic_context,body_alignment=alignment)
    if native_graph_core_only:
        if not getattr(model.cfg,"material_native_local_trs_readout",False) or not model.axis.config.factorized_native_graph:
            raise ValueError("MATERIAL_NATIVE_GRAPH_CORE_POLICY")
        core=read_native_factorized_core_v1(model,out,memory,canonical_adapter,latent=native_latent)
        structure={}
        if model.axis.config.native_graph_structure_categories:
            from .native_graph_structure_v1 import native_graph_morphology_v1
            morphology=native_graph_morphology_v1(model,core["graph_output"],semantic_context)
            proposed=model.axis.read_graph_first_chain_parts_v1(core["graph_output"],morphology[0],
                skin_tokens_per_joint=model.cfg.skin_tokens_per_joint)
            if proposed["native_order"]!=core["material_order"]:
                raise ValueError("MATERIAL_NATIVE_GRAPH_STRUCTURE_ORDER_DRIFT")
            structure=dict(graph_structure=proposed,morphology_logits=morphology[:,list(core["material_order"])],
                joint_group_ids=proposed["native_joint_group_ids"][list(core["material_order"])])
        if native_post_graph_roles:
            from .experts.axis.native_post_graph_role_v81 import native_post_graph_role_proposals_v81
            structure["post_graph_role_proposals"]=native_post_graph_role_proposals_v81(
                model.axis.pointer_b_head,core["graph_output"]["hidden"],core["material_order"],
                len(model.cfg.humanoid_body_template_joint_names))
        if native_dual_chart:
            from .mira_native_dual_proposal_v1 import free_chart_sha256_v1,decode_native_dual_free_chart_proposal_v1
            if (model.mira.native_dual_relation is None
                    or out.xyz.shape[1]*len(core["parents"])>native_dual_max_weights):
                raise ValueError("MATERIAL_NATIVE_DUAL_FREE_CHART_DOMAIN")
            context,_,_=_surface_context(model,out,faces,native_incidence_only=True)
            chart=dict(context=context[0],xyz=out.xyz[0],faces=faces,joint_hidden=core["joint_hidden"],
                pivots=core["joint_xyz"],parents=torch.tensor(core["parents"],device=faces.device),
                joint_order=torch.tensor(core["material_order"],device=faces.device),
                adapter_sha256=canonical_adapter.sha256())
            structure.update(native_dual_chart=chart,native_dual_chart_sha256=free_chart_sha256_v1(
                chart,max_weights=native_dual_max_weights))
            if native_dual_proposal is not None:
                hard=decode_native_dual_free_chart_proposal_v1(model.mira,chart,native_dual_proposal,
                    trusted_checkpoint_sha256=native_dual_checkpoint_sha256,max_weights=native_dual_max_weights)
                structure.update(native_dual_proposal_sha256=native_dual_proposal.sha256(),
                    native_dual_proposed_skin=hard,latent_provenance="EXPLICIT_PROPOSAL_UNQUALIFIED")
        return {**core,**structure,"semantic_context":semantic_context,"alignment":alignment,"memory":memory,
            "authority":"UNQUALIFIED_GENERATED_NATIVE_GRAPH_BIND_TRS_CORE",
            "compiler_admission":False,"skin_generated":False}
    if getattr(model.cfg,"material_native_local_trs_readout",False):
        # No AR graph or source FSQ fallback. The stationary generated
        # native MIRA/structural program must still be integrated.
        raise ValueError("MATERIAL_NATIVE_TRS_GENERATED_RUNTIME_PENDING")
    roles=len(model.cfg.humanoid_body_template_joint_names)
    dynamic=model.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
    if roles and not dynamic:
        raise ValueError("MATERIAL_LOCKED_BODY_PREFIX_RETIRED_FOR_THIS_ROUTE")
    # Discrete events are fixed in backward; continuous causal and skin replay
    # below may retain gradients for research edit outcomes.
    with torch.no_grad():
        events,material_order=model.axis.generate_events(memory,tokens_per_joint=model.cfg.skin_tokens_per_joint,
            material_joint_addressing=True,
            allowed_constraint_operators=tuple(executable_constraint_operators),
            emit_mechanical_parts=model.cfg.emits_mechanical_parts,
            body_role_count=roles if dynamic else 0,
            dynamic_body_role_parents=model.cfg.humanoid_body_template_parents if dynamic else None,
            required_joint_count=out.articulation_h.shape[1])
    from .axis_executable_constraint_grammar_v1 import inspect_axis_v6_constraint_events_v1
    constraint_grammar=inspect_axis_v6_constraint_events_v1(events,
        executable_operators=executable_constraint_operators)
    if constraint_grammar.active_operator is not None:
        raise ValueError("MATERIAL_GENERATED_CONSTRAINT_UNFINISHED")
    from .material_record_joint_order_v1 import emitted_articulation_rows_v1
    emitted_articulation=emitted_articulation_rows_v1(out.articulation_h,material_order)
    seq=AXISSequenceV6.from_events(events,device=out.xyz.device)
    # A decoded skeleton cannot silently use a different set cardinality.
    # Count-constrained causal generation is a later hard-decoder gate.
    if int((seq.kind_ids==int(RigTokenKindV6.JOINT)).sum())!=out.articulation_h.shape[1]:
        raise ValueError("MATERIAL_ARTICULATION_COUNT_MISMATCH_HOLD")
    component_grounding=dynamic and semantic_context[0] is not None
    control=model.axis(memory,seq,material_joint_order=material_order,material_joint_replay=True,
                       return_causal_hidden=component_grounding)
    skin,_,normals,components,context,joints,valid=_skin(model,out,faces,seq,control,emitted=True,
        canonical_adapter=canonical_adapter)
    from .hierarchical_skin_field_v1 import axis_joint_group_ids_v1
    code_ids=seq.skin_code_ids[0,seq.kind_ids[0]==int(RigTokenKindV6.SKIN_CODE)].reshape(
        1,joints.shape[1],model.cfg.skin_tokens_per_joint)
    joint_xyz,parents=axis_joint_rest_from_sequence_v1(seq,model.axis.config)
    if canonical_adapter is not None:
        from .material_canonical_frame_v1 import CanonicalGridAdapterV1
        if not isinstance(canonical_adapter,CanonicalGridAdapterV1) or bool((joint_xyz.abs()>1+1e-9).any()):
            raise ValueError("MATERIAL_GENERATED_AXIS_GRID_SUPPORT_HOLD")
        joint_xyz=canonical_adapter.to_anatomical(joint_xyz).to(out.xyz)
    hard=model.mira.decode_discrete_skin_v1(context,out.xyz,joints,code_ids,
        vertex_normals=normals,joint_group_ids=axis_joint_group_ids_v1(seq)[None],faces=faces,
        joint_xyz=joint_xyz[None],joint_parents=torch.tensor(parents,device=out.xyz.device)[None])
    if not torch.allclose(hard,skin,atol=5.e-5,rtol=0.):
        raise RuntimeError("MATERIAL_GENERATED_FSQ_REPLAY_DRIFT")
    socket_prediction=None
    open_pin_prediction=None
    open_pin_status="NOT_CANONICAL_INDEXED_ROUTE"
    control_relation=None
    if canonical_adapter is not None:
        control_relation=model.tessa.material_domain.record_control_relation(
            seq,control,canonical_adapter,model.axis.config)
        from .material_indexed_socket_v1 import indexed_socket_readout_v1,indexed_open_pin_readout_v1
        from .attachment_face_correspondence_v1 import propose_socket_face_pairs_v1
        open_pin_status="ABSTAIN_NO_SOCKET_ANCHOR"
        if model.anchor_face_correspondence._socket_anchor_positions(seq)[0]:
            raw_socket=indexed_socket_readout_v1(model,out,faces,seq,control)
            socket_prediction=dict(readout=raw_socket,pairs=propose_socket_face_pairs_v1(raw_socket),
                authority="UNQUALIFIED_INDEXED_REFERENCE_SOCKET_HYPOTHESES")
            try:
                open_pin_prediction=indexed_open_pin_readout_v1(model,out,faces,seq,control)
                open_pin_status="UNQUALIFIED_INDEXED_OPEN_PIN_HYPOTHESES"
            except ValueError as exc:
                # Only typed topology/resource ineligibility may abstain;
                # bugs, wrong shape and nonfinite learned values remain errors.
                if str(exc) not in ("MATERIAL_PIN_INDEX_BUDGET_HOLD",
                        "RSS_VNEXT_NATIVE_OPEN_NONMANIFOLD_EDGE",
                        "RSS_VNEXT_NATIVE_OPEN_DUPLICATE_TRIANGLE"):
                    raise
                open_pin_status="HOLD:"+str(exc)
    return dict(semantic_context=semantic_context,alignment=alignment,memory=memory,
        open_pin_prediction=open_pin_prediction,open_pin_status=open_pin_status,
        socket_prediction=socket_prediction,control_relation=control_relation,
        constraint_grammar_status="VALIDATED_EXECUTABLE_OPERATOR_GRAMMAR_NOT_GLOBAL_FEASIBILITY",
        events=events,material_order=material_order,emitted_articulation=emitted_articulation,
        seq=seq,control=control,skin=skin,hard=hard,normals=normals,components=components,
        context=context,joints=joints,valid=valid,component_grounding=component_grounding,
        joint_xyz=joint_xyz,parents=parents,code_ids=code_ids)


@torch.no_grad()
def propose_record_bind_mechanics_v1(model,state,proposal,*,steps,max_faces,max_steps_per_owner,
        max_candidate_slots,chunk=512,generator=None,executable_constraint_operators=(),
        canonical_limits=None,slr_partition_policy=None,slr_mechanical_budget=None,
        allow_proposal_recovery=False,slr_relation_policy=None):
    """Observation-only bootstrap through existing D,Z/record/AXIS/MIRA owners.

    A complete free native record surface seeds the pose bridge. It is NOT
    the final edited surface, and cannot be used as a product mesh receipt.
    """
    from .contracts import RSSvNextSceneState
    from .material_record_replay_v1 import replay_material_records_v1
    from .material_record_pose_v1 import bind_to_canonical_v1
    from .material_corner_fans_v1 import material_corner_fans_v1
    domain=model.tessa.material_domain
    if (model.training or domain.training or domain.record_codec is None
            or not isinstance(state,RSSvNextSceneState)):
        raise ValueError("MATERIAL_RECORD_BOOTSTRAP_REQUIRES_EVAL")
    if any(type(v) is not int or v<1 for v in (max_faces,max_steps_per_owner,max_candidate_slots,chunk)):
        raise ValueError("MATERIAL_RECORD_BOOTSTRAP_BUDGET_DOMAIN")
    canonical=domain.record_codec.policy.coordinate_space=="ANATOMICAL_REFERENCE_V1"
    if type(allow_proposal_recovery) is not bool or (allow_proposal_recovery and not canonical):
        raise ValueError("MATERIAL_BOOTSTRAP_RECOVERY_POLICY_DOMAIN")
    if canonical:
        from .material_bind_relation_v1 import validate_generated_bind_limits_v1
        validate_generated_bind_limits_v1(canonical_limits)
        memory,observation_frame=domain.record_flow_memory_v1(state,proposal,return_frame=True)
    else:
        if canonical_limits is not None or slr_partition_policy is not None or slr_mechanical_budget is not None or slr_relation_policy is not None:
            raise ValueError("MATERIAL_LEGACY_FOREIGN_CANONICAL_LIMITS")
        memory=domain.record_flow_memory_v1(state,proposal)
    z=domain.flow.generate(memory,steps=steps,chunk=chunk,generator=generator)
    return _decode_record_bind_mechanics_v1(model,state,proposal,z,memory,
        observation_frame=observation_frame if canonical else None,max_faces=max_faces,
        max_steps_per_owner=max_steps_per_owner,max_candidate_slots=max_candidate_slots,chunk=chunk,
        executable_constraint_operators=executable_constraint_operators,canonical_limits=canonical_limits,
        slr_partition_policy=slr_partition_policy,slr_mechanical_budget=slr_mechanical_budget,
        allow_proposal_recovery=allow_proposal_recovery,slr_relation_policy=slr_relation_policy)


@torch.no_grad()
def _recover_bootstrap_carrier_v8(model,state,proposal,observation_frame,*,max_faces):
    """Existing proposal features and same anatomical frame; no native mesh.

    Only a fully static-eligible, nondegenerate proposal is eligible. Keep
    its original indexed rows; do not silently delete, weld or reorient.
    """
    from .material_record_edit_v1 import prepare_material_edit_v1,MaterialEditPlanV1
    from .material_corner_fans_v1 import measure_material_static_carrier_v1
    domain=model.tessa.material_domain
    h,_=domain.record_proposal_features_v1(state,proposal,model.iris)
    surface=prepare_material_edit_v1(proposal,h,MaterialEditPlanV1(),
        record_capacity=domain.record_codec.policy.max_vertices,max_vertices=domain.vertex_cap,
        max_faces=max_faces,observation_frame=observation_frame)
    bank=surface.bank;faces=surface.retained_faces
    tri=bank.xyz.double()[faces]
    if (not measure_material_static_carrier_v1(faces,len(bank.xyz))["static_topology_eligible"]
            or bool((torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)<=1e-10).any())):
        raise ValueError("MATERIAL_BOOTSTRAP_RECOVERY_PROPOSAL_HOLD")
    return bank,faces


@torch.no_grad()
def _decode_record_bind_mechanics_v1(model,state,proposal,z,memory,*,observation_frame,
        max_faces,max_steps_per_owner,max_candidate_slots,chunk=512,
        executable_constraint_operators=(),canonical_limits=None,
        slr_partition_policy=None,slr_mechanical_budget=None,allow_proposal_recovery=False,slr_relation_policy=None):
    """Shared decoder. Product entry above never accepts externally supplied Z.
    Factory diagnostic may call this private owner with native oracle Z/D.
    """
    from .material_record_replay_v1 import replay_material_records_v1
    from .material_corner_fans_v1 import material_corner_fans_v1
    domain=model.tessa.material_domain
    canonical=domain.record_codec.policy.coordinate_space=="ANATOMICAL_REFERENCE_V1"
    if model.training or domain.training:
        raise ValueError("MATERIAL_RECORD_BOOTSTRAP_REQUIRES_EVAL")
    if len(z.surface.cells)*domain.record_codec.policy.max_vertices>max_candidate_slots:
        raise ValueError("MATERIAL_RECORD_BOOTSTRAP_SLOT_BUDGET_HOLD")
    opened,ah=domain.decode_native_records_v1(z)
    replay=replay_material_records_v1(opened,domain.record_pointer,max_faces=max_faces,
        max_steps_per_owner=max_steps_per_owner,max_vertices=domain.vertex_cap,chunk=chunk)
    realized=opened.realize()
    if not torch.equal(realized.offsets.cpu(),replay.realized.offsets):
        raise ValueError("MATERIAL_RECORD_BOOTSTRAP_COUNT_DRIFT")
    faces=replay.faces.to(realized.xyz.device)
    if (not bool(torch.isfinite(realized.xyz).all())
            or (not canonical and bool((realized.xyz.abs()>1.00001).any()))):
        raise ValueError("MATERIAL_RECORD_BOOTSTRAP_GEOMETRY_HOLD")
    tri=realized.xyz.double()[faces]
    rejection=("MATERIAL_RECORD_BOOTSTRAP_GEOMETRY_HOLD" if not len(faces) else
        "MATERIAL_RECORD_BOOTSTRAP_DEGENERATE_FACE_HOLD"
        if bool((torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)<=1e-10).any())
        else None)
    recovery=None
    if allow_proposal_recovery:
        from .material_corner_fans_v1 import measure_material_static_carrier_v1
        if rejection is None and not measure_material_static_carrier_v1(faces,len(realized.xyz))["static_topology_eligible"]:
            rejection="MATERIAL_RECORD_BOOTSTRAP_STATIC_TOPOLOGY_HOLD"
        if rejection is not None:
            from .material_record_condition_v1 import tensor_pin_v1
            recovery=dict(policy="SAME_DZ_PROPOSAL_CARRIER_RECOVERY_V1",free_failure=rejection,
                free_vertex_count=len(realized.xyz),free_face_count=len(faces),
                free_faces_sha256=tensor_pin_v1(faces),free_xyz_sha256=tensor_pin_v1(realized.xyz),
                proposal_binding=proposal.binding_fields(),native_target_used=False)
            realized,faces=_recover_bootstrap_carrier_v8(model,state,proposal,observation_frame,max_faces=max_faces)
    elif rejection is not None:
        raise ValueError(rejection)
    mechanics_xyz=realized.xyz.to(realized.features) if recovery is not None else realized.xyz
    out=domain.record_mechanics_view_v1(mechanics_xyz[None],realized.features[None],ah)
    if canonical:
        from .material_canonical_frame_v1 import CanonicalGridAdapterV1
        from .material_bind_relation_v1 import basis6d_v1,require_generated_bind_replay_v1
        from dataclasses import replace
        # Generated extent, never native extent: cover free-opened surface and
        # sampled articulation addresses in the same anatomical space.
        support=torch.cat((out.xyz[0].double(),z.articulation[0,:,:3].double()),0)
        adapter=CanonicalGridAdapterV1.from_extent(support.amin(0),support.amax(0),fill=1.)
        m=run_generated_material_mechanics_v1(model,out,faces,
            executable_constraint_operators=executable_constraint_operators,canonical_adapter=adapter)
        # The causal order is a permutation of decoded articulation rows.
        ordered=replace(out,articulation_h=m["emitted_articulation"])
        bind=domain.record_bind_relation(ordered,m["joint_xyz"])
        seq=m["seq"]
        fp=torch.where(seq.kind_ids[0]==int(RigTokenKindV6.FRAME))[0]
        owners=seq.pointer_a[0,fp]
        if not torch.equal(owners.sort().values,torch.arange(len(m["joint_xyz"]),device=fp.device)):
            raise ValueError("MATERIAL_GENERATED_REFERENCE_FRAME_ADDRESS")
        # Use actual emitted frames, not a second forward rescore.
        basis=basis6d_v1(seq.frame_6d[0,fp[owners.argsort()]].float())
        posed,matrices,errors=require_generated_bind_replay_v1(
            bind,out.xyz[0],m["joint_xyz"],basis,m["hard"][0],m["parents"],
            limits=canonical_limits)
        # Sparse G lives in the original IRIS grid. Only sampling coordinates
        # are transformed; anatomical material identity is untouched.
        grid_xyz=observation_frame.as_adapter().to_grid(posed)
        fused,read=domain.record_pose_bridge.read_a(proposal,grid_xyz,realized.features,coverage_gated=True)
        fans=material_corner_fans_v1(faces,len(realized.xyz))
        bind_view=replace(ordered,xyz=bind.xyz[None])
        slr=domain.record_slr(out,faces)
        from .material_slr_v1 import partition_material_slr_v1
        partition=(partition_material_slr_v1(slr,policy=slr_partition_policy,faces=faces)
                   if slr_partition_policy is not None else None)
        result=dict(state=state,proposal_binding=proposal.binding_fields(),
            slr_prediction=slr,slr_partition=partition,slr_partition_policy=slr_partition_policy,
            slr_mechanical_budget=slr_mechanical_budget,
            latent=z,opened=opened,reference_view=out,bind_view=bind_view,
            bind_relation=bind,bind_faces=faces,mechanics=m,reference_basis=basis,
            condition_memory=memory,observation_frame=observation_frame,
            axis_grid_adapter=adapter,canonical_xyz=posed,canonical_skin_matrices=matrices,
            canonical_bind_errors=errors,transported_features=fused,sparse_coverage=read.coverage,
            raw_corner_fans=fans.summary(),
            authority="UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP",
            compiler_admission=False,mesh_candidate=None)
        from .material_reference_anchor_v1 import replay_reference_anchors_v1
        result["anchor_frame_replay"]=replay_reference_anchors_v1(result,model.axis.config)
        if recovery is not None:result["bootstrap_recovery"]=recovery
        if slr_mechanical_budget is not None:
            from .material_instance_mechanics_v1 import measure_instance_mechanics_v1
            result["instance_mechanics"]=measure_instance_mechanics_v1(result,
                max_instance_joint_entries=slr_mechanical_budget)
        if slr_relation_policy is not None:
            from .material_instance_mechanics_v1 import propose_instance_material_relations_v1
            result["instance_relation_proposals"]=propose_instance_material_relations_v1(result,policy=slr_relation_policy)
        return result
    m=run_generated_material_mechanics_v1(model,out,faces,
        executable_constraint_operators=executable_constraint_operators)
    matrices=domain.record_pose_bridge.matrices(m["emitted_articulation"],memory,m["joint_xyz"],m["parents"])
    posed,fused,read=domain.record_pose_bridge.transport(proposal,realized.xyz,realized.features,m["hard"][0],matrices)
    fans=material_corner_fans_v1(faces,len(realized.xyz))
    return dict(state=state,proposal_binding=proposal.binding_fields(),
        latent=z,opened=opened,bind_view=out,bind_faces=faces,mechanics=m,
        condition_memory=memory,canonical_xyz=posed,canonical_skin_matrices=matrices,
        transported_features=fused,sparse_coverage=read.coverage,raw_corner_fans=fans.summary(),
        authority="UNQUALIFIED_RECORD_BIND_MECHANICS_BOOTSTRAP",
        compiler_admission=False,mesh_candidate=None)


def reevaluate_record_edit_v1(model,bootstrap,surface,*,min_singular_value,
        executable_constraint_operators=()):
    """Two-pass predicted A->bind->A evaluation of one realized alternative.

    Provisional A skin is freshly evaluated with the bootstrap's predicted
    rig and FSQ codes, using posed joint pivots; it is a trial inverse seed,
    not source skin or a qualified bind decoder. The second pass generates
    actual AXIS events and MIRA weights again on the inferred bind surface.
    A cycle residual is evidence, not a sufficient edit objective.
    """
    from .material_record_edit_v1 import MaterialEditSurfaceV1
    from .material_record_edited_bind_v1 import edited_bind_vertices_v1,edited_canonical_cycle_v1
    from .hierarchical_skin_field_v1 import axis_joint_group_ids_v1
    if (model.training or model.axis.training or model.mira.training
            or type(surface) is not MaterialEditSurfaceV1
            or not isinstance(bootstrap,Mapping)
            or bootstrap.get("authority") not in ("UNQUALIFIED_RECORD_BIND_MECHANICS_BOOTSTRAP",
                 "UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP")):
        raise ValueError("MATERIAL_EDIT_REEVALUATION_DOMAIN")
    domain=model.tessa.material_domain
    if domain.record_codec is None:
        raise ValueError("MATERIAL_RECORD_TRIAL_NOT_CONFIGURED")
    canonical=domain.record_codec.policy.coordinate_space=="ANATOMICAL_REFERENCE_V1"
    if canonical != (bootstrap["authority"]=="UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP") or surface.coordinate_space!=domain.record_codec.policy.coordinate_space:
        raise ValueError("MATERIAL_EDIT_COORDINATE_AUTHORITY")
    if canonical:
        return _reevaluate_canonical_record_edit_v1(model,bootstrap,surface,
            executable_constraint_operators=executable_constraint_operators)
    initial=bootstrap["mechanics"]
    ah=bootstrap["bind_view"].articulation_h
    memory=bootstrap["condition_memory"]
    matrices=bootstrap["canonical_skin_matrices"]
    faces=surface.retained_faces
    h=surface.bank.features
    a=surface.bank.xyz.to(h)
    def check_geometry(x):
        if (x.ndim!=2 or x.shape[-1]!=3 or not bool(torch.isfinite(x).all())
                or bool((x.abs()>1.00001).any())
                or faces.ndim!=2 or faces.shape[-1]!=3 or faces.dtype!=torch.long
                or faces.device!=x.device or not len(faces)
                or bool(((faces<0)|(faces>=len(x))).any())):
            raise ValueError("MATERIAL_EDIT_REEVALUATION_GEOMETRY_HOLD")
        t=x.double()[faces]
        if bool((torch.cross(t[:,1]-t[:,0],t[:,2]-t[:,0],dim=-1).norm(dim=-1)<=1e-10).any()):
            raise ValueError("MATERIAL_EDIT_REEVALUATION_DEGENERATE_FACE_HOLD")
    check_geometry(a)
    a_view=domain.record_mechanics_view_v1(a[None],h[None],ah)
    context,normals,_=_surface_context(model,a_view,faces)
    # The same emitted joint order owns all four arrays. Do not reuse
    # bootstrap per-vertex weights, even for retained proposal rows.
    pivots_a=torch.einsum("jrc,jc->jr",matrices[:,:3,:3],initial["joint_xyz"].to(matrices))+matrices[:,:3,3]
    skin_a=model.mira.decode_discrete_skin_v1(context,a[None],initial["joints"],
        initial["code_ids"],vertex_normals=normals,
        joint_group_ids=axis_joint_group_ids_v1(initial["seq"])[None],faces=faces,
        joint_xyz=pivots_a.to(a)[None],
        joint_parents=torch.tensor(initial["parents"],device=a.device,dtype=torch.long)[None])
    bind=edited_bind_vertices_v1(surface,skin_a[0],matrices,
        min_singular_value=min_singular_value).to(h)
    check_geometry(bind)
    out=domain.record_mechanics_view_v1(bind[None],h[None],ah)
    fresh=run_generated_material_mechanics_v1(model,out,faces,
        executable_constraint_operators=executable_constraint_operators)
    new_matrices=domain.record_pose_bridge.matrices(fresh["emitted_articulation"],memory,
        fresh["joint_xyz"],fresh["parents"])
    mass=tessa_vertex_surface_mass_v1(a[None],faces)[0]
    posed,cycle=edited_canonical_cycle_v1(bind,fresh["hard"][0],new_matrices,a,mass)
    return dict(surface=surface,bind_view=out,faces=faces,provisional_a_skin=skin_a,
        mechanics=fresh,canonical_xyz=posed,canonical_skin_matrices=new_matrices,
        canonical_cycle_loss=cycle,authority="UNQUALIFIED_RECORD_EDIT_MECHANICAL_REEVALUATION",
        compiler_admission=False)


def _reevaluate_canonical_record_edit_v1(model,bootstrap,surface,*,executable_constraint_operators):
    """New topology -> reference AXIS/MIRA -> new learned bind -> replay.
    No copied bootstrap skin, no blended inverse, no second canonical pose.
    Residuals are outcomes, not automatic qualification.
    """
    from dataclasses import replace
    from .material_canonical_frame_v1 import CanonicalGridAdapterV1
    from .material_bind_relation_v1 import basis6d_v1,measure_generated_bind_replay_v1
    domain=model.tessa.material_domain
    a=surface.bank.xyz
    h=surface.bank.features
    faces=surface.retained_faces
    if (a.ndim!=2 or a.shape[-1]!=3 or not bool(torch.isfinite(a).all())
            or faces.ndim!=2 or faces.shape[-1]!=3 or faces.dtype!=torch.long
            or faces.device!=a.device or not len(faces)
            or bool(((faces<0)|(faces>=len(a))).any()) or surface.generated_bind_xyz.numel()):
        raise ValueError("MATERIAL_CANONICAL_EDIT_GEOMETRY_HOLD")
    tri=a.double()[faces]
    if bool((torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)<=1e-10).any()):
        raise ValueError("MATERIAL_EDIT_REEVALUATION_DEGENERATE_FACE_HOLD")
    # Unpermuted latent rows; each new causal run owns a fresh permutation.
    ah=bootstrap["reference_view"].articulation_h
    out=domain.record_mechanics_view_v1(a.to(h)[None],h[None],ah)
    support=torch.cat((a.double(),bootstrap["latent"].articulation[0,:,:3].double()),0)
    adapter=CanonicalGridAdapterV1.from_extent(support.amin(0),support.amax(0),fill=1.)
    fresh=run_generated_material_mechanics_v1(model,out,faces,
        executable_constraint_operators=executable_constraint_operators,canonical_adapter=adapter)
    ordered=replace(out,articulation_h=fresh["emitted_articulation"])
    bind=domain.record_bind_relation(ordered,fresh["joint_xyz"])
    seq=fresh["seq"]
    fp=torch.where(seq.kind_ids[0]==int(RigTokenKindV6.FRAME))[0]
    owners=seq.pointer_a[0,fp]
    if not torch.equal(owners.sort().values,torch.arange(len(fresh["joint_xyz"]),device=fp.device)):
        raise ValueError("MATERIAL_GENERATED_REFERENCE_FRAME_ADDRESS")
    basis=basis6d_v1(seq.frame_6d[0,fp[owners.argsort()]].float())
    posed,matrices,errors=measure_generated_bind_replay_v1(bind,out.xyz[0],
        fresh["joint_xyz"],basis,fresh["hard"][0],fresh["parents"])
    mass=tessa_vertex_surface_mass_v1(out.xyz,faces)[0]
    cycle=(mass*(posed-out.xyz[0]).square().sum(-1)).sum()
    bind_view=replace(ordered,xyz=bind.xyz[None])
    slr=domain.record_slr(out,faces)
    from .material_slr_v1 import partition_material_slr_v1
    policy=bootstrap.get("slr_partition_policy")
    partition=partition_material_slr_v1(slr,policy=policy,faces=faces) if policy is not None else None
    result=dict(surface=surface,reference_view=out,bind_view=bind_view,faces=faces,
        condition_memory=bootstrap["condition_memory"],
        slr_prediction=slr,slr_partition=partition,
        mechanics=fresh,bind_relation=bind,reference_basis=basis,axis_grid_adapter=adapter,
        canonical_xyz=posed,canonical_skin_matrices=matrices,canonical_cycle_loss=cycle,
        canonical_bind_errors=errors,
        authority="UNQUALIFIED_CANONICAL_RECORD_EDIT_MECHANICAL_REEVALUATION",
        compiler_admission=False)
    from .material_reference_anchor_v1 import replay_reference_anchors_v1
    result["anchor_frame_replay"]=replay_reference_anchors_v1(result,model.axis.config)
    budget=bootstrap.get("slr_mechanical_budget")
    if budget is not None:
        from .material_instance_mechanics_v1 import measure_instance_mechanics_v1
        result["instance_mechanics"]=measure_instance_mechanics_v1(result,max_instance_joint_entries=budget)
    return result


def evaluate_record_edit_alternatives_v1(model,state,proposal,bootstrap,choices,*,
        min_singular_value,max_choices,max_delta,max_faces,max_candidate_faces,
        max_steps_per_owner,cost_fn=None,cost_weights=None,executable_constraint_operators=(),
        search_budget=None,edit_penalty=0.,inference_only=False):
    """Actual mechanical rerun for each action; caller supplies qualified cost.

    choices=None enables learned address search and bounded continuation.
    Explicit choices retain the earlier single-decision research API.

    This is not an admitted training stage: behavior/control and independent
    outcome qualification are still required. No fake outcome is substituted.
    """
    if type(inference_only) is not bool or (inference_only and (
            choices is not None or cost_fn is not None or cost_weights is not None or edit_penalty!=0.)):
        raise ValueError("MATERIAL_EDIT_INFERENCE_FOREIGN_COST_OR_CHOICES")
    if (not isinstance(bootstrap,Mapping) or bootstrap.get("state") is not state
            or bootstrap.get("proposal_binding")!=proposal.binding_fields()
            or (not inference_only and not callable(cost_fn))):
        raise ValueError("MATERIAL_EDIT_BOOTSTRAP_BINDING_DRIFT")
    domain=model.tessa.material_domain
    h,_=domain.record_proposal_features_v1(state,proposal,model.iris)
    canonical=domain.record_codec.policy.coordinate_space=="ANATOMICAL_REFERENCE_V1"
    observation_frame=bootstrap.get("observation_frame") if canonical else None
    if inference_only and (not canonical or model.training or torch.is_grad_enabled()):
        raise ValueError("MATERIAL_EDIT_INFERENCE_V8_EVAL_REQUIRED")
    if canonical and observation_frame is None:
        raise ValueError("MATERIAL_EDIT_OBSERVATION_FRAME_REQUIRED")
    initial=bootstrap["mechanics"]
    outcomes=[]
    def evaluate(surface):
        if canonical and choices is None:
            from .material_edit_transaction_v8 import project_live_surface_v8
            surface,_=project_live_surface_v8(surface)
        outcome=reevaluate_record_edit_v1(model,bootstrap,surface,
            min_singular_value=min_singular_value,
            executable_constraint_operators=executable_constraint_operators)
        outcomes.append(outcome)
        return cost_fn(outcome)
    if choices is None:
        from .material_record_search_v1 import (MaterialEditSearchBudgetV1,MaterialEditContinuationV1,
            bounded_edit_rollout_v1,rank_edit_addresses_v1,legal_add_face_rows_v1,
            select_bounded_edit_path_v1,ranked_add_record_groups_v8)
        from .material_record_edit_v1 import MaterialEditPlanV1,propose_material_add_faces_v1
        from .material_record_edit_policy_v1 import MaterialEditChoiceV1
        if type(search_budget) is not MaterialEditSearchBudgetV1:
            raise ValueError("MATERIAL_EDIT_SEARCH_BUDGET_REQUIRED")
        search_budget.validate()
        # Bound the declared search branching factor by the existing
        # per-decision alternative budget, including KEEP/stop.
        if (type(max_choices) is not int or
                1+3*search_budget.per_kind+search_budget.add_records>max_choices):
            raise ValueError("MATERIAL_EDIT_SEARCH_CHOICE_BUDGET_HOLD")
        z=bootstrap["latent"]; memory=bootstrap["condition_memory"]
        decoded=bootstrap["opened"].realize()
        counts=decoded.offsets.diff()
        policy=domain.record_edit_policy
        realized_calls=0
        def realize(plan,delta,selected):
            nonlocal realized_calls
            realized_calls+=1
            if inference_only and realized_calls>search_budget.max_nodes:
                raise ValueError("MATERIAL_EDIT_INFERENCE_REALIZE_BUDGET_HOLD")
            extra={}
            if plan.add_records:
                if not canonical:
                    extra=dict(predicted_skin=initial["hard"][0],predicted_pivots=initial["joint_xyz"],
                        parents=initial["parents"],condition_memory=memory,material_joint_order=initial["material_order"])
                n=int(counts[list(plan.add_records)].sum())
                delta=torch.cat((delta,delta.new_zeros(n,3)))
            surface,_=domain.prepare_record_edit_v1(z,proposal,h,plan,delta_a=delta,max_faces=max_faces,
                observation_frame=observation_frame,**extra)
            return domain.apply_record_add_faces_v1(surface,selected,
                max_candidate_faces=max_candidate_faces,max_steps_per_owner=max_steps_per_owner,max_faces=max_faces)
        from .material_edit_transaction_v8 import MaterialEditTransactionStateV8,preview_live_add_v8,apply_live_edit_v8,project_live_surface_v8
        from .material_record_pose_v1 import fuse_selected_canonical_records_v1
        def opened_for(group):
            if not group:return None
            opened,_=domain.decode_native_records_v1(z)
            opened,_,_=fuse_selected_canonical_records_v1(domain.record_pose_bridge,proposal,opened,group,observation_frame)
            return opened
        def count_live():
            nonlocal realized_calls
            realized_calls+=1
            if realized_calls>search_budget.max_nodes:
                raise ValueError("MATERIAL_EDIT_TRANSACTION_REALIZE_BUDGET_HOLD")
        def live_apply(transaction,choice,packed):
            count_live()
            is_add=choice.kind=="ADD"
            return apply_live_edit_v8(transaction,choice,max_vertices=domain.vertex_cap,max_faces=max_faces,
                max_delta=max_delta,displacement=packed,
                opened=opened_for(choice.plan.add_records) if is_add else None,
                pointer=domain.record_pointer if is_add else None,max_candidate_faces=max_candidate_faces,
                max_steps_per_owner=max_steps_per_owner,enforce_static_topology=True)
        @torch.no_grad()
        def add_search(current):
            # Rank learned record seeds, then test bounded joint openings
            # on the actual mixed proposal/decoded pointer bank.
            available=domain.vertex_cap-len(current.surface.bank.xyz)
            excluded=()
            if current.transaction is not None:
                line=current.surface.vertex_lineage
                excluded=tuple(sorted(set(line[line[:,0]==2,1].tolist())))
            eligible=counts<=available
            if excluded:eligible[list(excluded)]=False
            admissible=torch.where(eligible)[0]
            features=decoded.record_features[admissible]
            stats=features.new_zeros(len(features),3)
            stats[:,0]=counts[admissible].to(features).log1p()
            stats[:,1]=.6931471805599453  # one-face proxy, real score follows realization
            current_bank=(project_live_surface_v8(current.surface)[0].bank
                          if current.transaction is not None else current.surface.bank)
            ranked=rank_edit_addresses_v1(policy,"ADD",features,current_bank.features.mean(0),
                memory,stats,limit=search_budget.add_records,chunk=search_budget.score_chunk)
            seeds=tuple(int(admissible[i]) for i in ranked)
            groups=(ranked_add_record_groups_v8(z.surface.cells,counts,seeds,
                available_vertices=available,max_groups=search_budget.add_records,
                max_group_records=search_budget.max_add_group_records,excluded=excluded) if canonical
                else tuple((rid,) for rid in seeds))
            if current.transaction is not None:
                # Reserve a face-only repair alternative after ADD, or when
                # no additional decoded record fits. Still obey total cap.
                if not groups:groups=((),)
                elif search_budget.add_records>1 and current.actions:
                    groups=groups[:search_budget.add_records-1]+((),)
            result=[]
            for group in groups:
                if current.transaction is not None:
                    count_live()
                    preview=preview_live_add_v8(current.transaction,group,opened=opened_for(group),
                        max_vertices=domain.vertex_cap,max_faces=max_faces)
                else:
                    plan=replace(current.plan,add_records=group)
                    preview=realize(plan,current.delta,())
                start=len(current.surface.bank.xyz)
                if current.transaction is not None:
                    preview,_=project_live_surface_v8(preview,new_vertex_start=start)
                    start=len(current_bank.xyz)
                candidates=propose_material_add_faces_v1(preview,domain.record_pointer,
                    max_faces=max_candidate_faces,max_steps_per_owner=max_steps_per_owner)
                rows=legal_add_face_rows_v1(preview,candidates,max_faces=max_faces,
                    max_subset_trials=search_budget.max_add_subset_trials,
                    new_vertex_start=start if current.transaction is not None else None)
                if rows:
                    result.append(MaterialEditChoiceV1("ADD",MaterialEditPlanV1(add_records=group),rows))
            return tuple(result)
        plan=MaterialEditPlanV1()
        delta=h.new_zeros(len(h),3)
        root_surface=realize(plan,delta,())
        root=MaterialEditContinuationV1(plan,delta,root_surface,
            transaction=MaterialEditTransactionStateV8(root_surface,allow_retirement=True) if canonical else None)
        if inference_only:
            decision=select_bounded_edit_path_v1(policy,root,memory,budget=search_budget,
                max_vertices=domain.vertex_cap,max_delta=max_delta,realize=realize,add_search=add_search,
                live_apply=live_apply if canonical else None)
            decision=replace(decision,realized_nodes=realized_calls)
            from .material_corner_fans_v1 import measure_material_static_carrier_v1
            selected,_=project_live_surface_v8(decision.selected.surface)
            decision=replace(decision,selected=replace(decision.selected,surface=selected))
            topology=measure_material_static_carrier_v1(selected.retained_faces,len(selected.bank.xyz))
            if not topology["static_topology_eligible"]:
                raise ValueError("MATERIAL_EDIT_FINAL_STATIC_TOPOLOGY_HOLD:"+",".join(topology["failures"]))
            outcome=reevaluate_record_edit_v1(model,bootstrap,decision.selected.surface,
                min_singular_value=min_singular_value,
                executable_constraint_operators=executable_constraint_operators)
            return decision,(outcome,)
        decision=bounded_edit_rollout_v1(policy,root,memory,budget=search_budget,
            max_vertices=domain.vertex_cap,max_delta=max_delta,edit_penalty=edit_penalty,
            realize=realize,add_search=add_search,evaluate=evaluate,cost_weights=cost_weights,
            live_apply=live_apply if canonical else None)
        return decision,tuple(outcomes)
    if search_budget is not None or edit_penalty!=0.:
        raise ValueError("MATERIAL_EDIT_SEARCH_FOREIGN_POLICY")
    decision=domain.record_edit_decision_v1(bootstrap["latent"],proposal,h,
        bootstrap["condition_memory"],choices,max_choices=max_choices,max_delta=max_delta,
        max_faces=max_faces,max_candidate_faces=max_candidate_faces,
        max_steps_per_owner=max_steps_per_owner,
        observation_frame=observation_frame,
        **({} if canonical else dict(predicted_skin=initial["hard"][0],
            predicted_pivots=initial["joint_xyz"],parents=initial["parents"],
            material_joint_order=initial["material_order"])),
        evaluate=evaluate,cost_weights=cost_weights)
    return decision,tuple(outcomes)


def record_behavior_edit_objective_v1(model,state,proposal,bootstrap,choices,*,
        teacher,source_poses,source_mask,probes,manifest,registry,
        max_samples,bandwidths,cost_weights,trace_chunk=256,gamma_source=None,
        aux_min_probability=None,canonical=None,canonical_axis=None,
        observation_grid_target=None,sequence=None,**edit_budgets):
    """Research loss on independently admitted global role interventions."""
    from .material_record_behavior_v1 import qualified_record_trace_cost_v1
    is_canonical=model.tessa.material_domain.record_codec.policy.coordinate_space=="ANATOMICAL_REFERENCE_V1"
    if is_canonical != (canonical is not None):
        raise ValueError("MATERIAL_TRACE_COORDINATE_AUTHORITY")
    support={"geometry","behavior","area","cycle"}
    if is_canonical:
        support.add("rigid_local_offset")
    if gamma_source is not None:
        support.add("gamma")
    if set(cost_weights)!=support:
        raise ValueError("MATERIAL_TRACE_COST_SUPPORT_REQUIRED")
    # Reuse the existing same-actor observation / upstream proposal binding.
    # Never infer same-actor identity merely from similar geometry.
    expected=material_flow_fields_v1(model,teacher,state,manifest,proposal=proposal,
        sequence=sequence,canonical=canonical,canonical_axis=canonical_axis,
        observation_grid_target=observation_grid_target,registry=registry)
    row=registry.get(teacher.source_qualification_key+":material_flow")
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("MATERIAL_TRACE_OBSERVATION_BINDING_HOLD")
    pf=record_proposal_binding_fields_v1(state,proposal)
    admitted=registry.get(teacher.source_qualification_key+":record_proposal")
    if (not isinstance(admitted,Mapping) or admitted.get("upstream_execution_qualified") is not True
            or admitted.get("dataset_manifest_sha256")!=manifest
            or admitted.get("source_qualification_key")!=teacher.source_qualification_key
            or any(admitted.get(k)!=v for k,v in pf.items())):
        raise ValueError("MATERIAL_RECORD_UPSTREAM_PROPOSAL_NOT_ADMITTED")
    cost=qualified_record_trace_cost_v1(model,teacher,source_poses=source_poses,
        source_mask=source_mask,probes=probes,manifest=manifest,registry=registry,
        max_samples=max_samples,bandwidths=bandwidths,chunk=trace_chunk,
        aux_min_probability=aux_min_probability,canonical=canonical)
    if is_canonical:
        from .material_record_edit_policy_v1 import MaterialEditOutcomeV1
        trace=cost
        def cost(outcome):
            return MaterialEditOutcomeV1(dict(**trace(outcome).terms,
                rigid_local_offset=outcome["canonical_bind_errors"]["rigid_local_offset"].square()))
    if gamma_source is not None:
        from .material_record_gamma_source_v1 import qualified_record_gamma_cost_v1
        from .material_record_edit_policy_v1 import MaterialEditOutcomeV1
        gamma=qualified_record_gamma_cost_v1(model,teacher,manifest=manifest,registry=registry,
            canonical=canonical,**gamma_source)
        trace_cost=cost
        def cost(outcome):
            return MaterialEditOutcomeV1(dict(**trace_cost(outcome).terms,gamma=gamma(outcome)))
    return evaluate_record_edit_alternatives_v1(model,state,proposal,bootstrap,choices,
        cost_fn=cost,cost_weights=cost_weights,**edit_budgets)


@torch.no_grad()
def propose_material_candidate_v1(model,state,*,steps:int,vertex_count=None,joint_count=None,
        max_candidates:int=2_000_000,max_wedges:int=2_000_000,generator=None,
        executable_constraint_operators=RIG_CONSTRAINT_OPERATOR_IDS_V1):
    if model.training or model.axis.training or model.tessa.material_domain.training:
        raise ValueError("MATERIAL_INFERENCE_REQUIRES_EVAL")
    from .contracts import RSSvNextSceneState
    if not isinstance(state,RSSvNextSceneState):
        raise ValueError("MATERIAL_INFERENCE_STATE")
    if (not isinstance(executable_constraint_operators,(list,tuple))
        or len(set(executable_constraint_operators))!=len(executable_constraint_operators)
        or any(x not in RIG_CONSTRAINT_OPERATOR_IDS_V1 for x in executable_constraint_operators)):
        raise ValueError("MATERIAL_DISPATCH_CONSTRAINT_CAPABILITY_DOMAIN")
    domain=model.tessa.material_domain
    if domain.record_codec is not None:
        raise ValueError("MATERIAL_RECORD_DOWNSTREAM_MIGRATION_REQUIRED")
    z=domain.flow.generate(state.local_features,query_xyz=state.query_xyz,
        scene_triplanes=state.scene_triplanes,steps=steps,
        vertex_count=vertex_count,joint_count=joint_count,generator=generator)
    out=domain.decode(z)
    faces=domain.assemble(out,max_candidates=max_candidates,max_wedges=max_wedges)
    from dataclasses import replace
    from .material_incidence_v1 import propose_material_incidence_v1,material_common_rest_v1
    incidence_proposal=propose_material_incidence_v1(out.incidence_embedding,out.xyz,faces,
        max_pairs=max_candidates)
    reps=incidence_proposal["representatives"]
    if reps is None:
        # No silent raw-only fallback on failed predicted quotient.
        raise ValueError("MATERIAL_GENERATED_INCIDENCE_HOLD:"+incidence_proposal["status"])
    # Archive representation is float32 unless original is float64.
    raw_rest=out.xyz.to(torch.float64 if out.xyz.dtype==torch.float64 else torch.float32)
    # Exact deterministic common-coordinate decode on predicted relation.
    # Raw IDs, face topology, and material descriptors are unchanged.
    rest=material_common_rest_v1(raw_rest.detach().cpu(),reps.cpu()).to(raw_rest.device)
    # Existing hard topology operator already checks raw frame and fan.
    # The learned quotient coordinate projection can collapse a triangle;
    # use the identical area threshold before any downstream conditioning.
    x=rest.detach().double().cpu()[0,faces.cpu()]
    if bool((torch.cross(x[:,1]-x[:,0],x[:,2]-x[:,0],dim=-1).norm(dim=-1)<=1.e-10).any()):
        raise ValueError("MATERIAL_COMMON_REST_DEGENERATE_FACE_HOLD")
    out=replace(out,xyz=rest)
    incidence_proposal["common_rest_decode_policy"]="CLASS_MEAN_LIFT_FP64_V1"
    incidence_proposal["preprojection_max_representative_gap"]=incidence_proposal["max_representative_gap"]
    incidence_proposal["max_projection_displacement"]=float(
        (rest.double()-raw_rest.double()).norm(dim=-1).max())
    incidence_proposal["max_representative_gap"]=0.
    incidence_proposal["exact_coordinate_agreement"]=True
    mechanics=run_generated_material_mechanics_v1(model,out,faces,
        executable_constraint_operators=executable_constraint_operators)
    semantic_context=mechanics["semantic_context"]
    alignment=mechanics["alignment"]
    memory=mechanics["memory"]
    events=mechanics["events"]
    material_order=mechanics["material_order"]
    seq=mechanics["seq"]
    control=mechanics["control"]
    skin=mechanics["skin"]
    hard=mechanics["hard"]
    normals=mechanics["normals"]
    components=mechanics["components"]
    context=mechanics["context"]
    joints=mechanics["joints"]
    valid=mechanics["valid"]
    component_grounding=mechanics["component_grounding"]
    from .material_domain_v1 import MATERIAL_MESH_ABI_V1
    from .material_incidence_v1 import audit_material_seam_skin_v1
    seam_audit=audit_material_seam_skin_v1(out.xyz,hard,reps)
    mesh=build_material_mesh_candidate_v1(model,state,out,faces,mechanics_context=context,
        normals=normals,components=components)
    component_proposal={}
    if component_grounding:
        from .axis_component_part_attention_v1 import propose_axis_component_part_addresses_v1
        component_proposal["axis_component_part_proposal"]=propose_axis_component_part_addresses_v1(
            axis=model.axis,memory=memory,causal_hidden=control["causal_hidden"],
            sequence=seq,component_key_ids=semantic_context[2],vertex_component_ids=components)
    # Preserve the legacy API fields for exact diagnostic callers, and
    # produce the actual Shape/Compiler proposal on the SAME index domain.
    return dict(**component_proposal,vertices=out.xyz,faces=faces,vertex_component_ids=components,normals=normals,
        state=state,mesh_candidate=mesh,mesh_status="UNQUALIFIED_MESH_CANDIDATE",
        topology_candidate_abi=MATERIAL_MESH_ABI_V1,
        structural_token_proposal=torch.empty((1,0),device=out.xyz.device,dtype=torch.long),
        material_topology_evidence=dict(edge_embedding=out.edge_embedding,
            face_embedding=out.face_embedding,max_candidates=max_candidates,max_wedges=max_wedges,
            raw_rest_xyz=raw_rest,incidence_embedding=out.incidence_embedding,
            incidence_representatives=reps),
        qualification_status="UNQUALIFIED_NEURAL_PROPOSAL",
        material_surface_features=out.surface_h,
        material_incidence_proposal=incidence_proposal,
        material_seam_skin_audit=seam_audit,
        material_joint_row_order=material_order,
        material_joint_row_authority="PREDICTED_ACTOR_LOCAL_ADDRESS_NOT_SOURCE_MATCH",
        observed_view_count=state.observed_rgba.shape[1],
        auxiliary_view_authority="LEARNED_PREDICTED_ONLY",
        control_status="UNQUALIFIED_AXISMIRA_CONTROL_CANDIDATE",control_event_proposal=events,
        material_identity_skin_replay=True,discrete_skin_weight_proposal=hard,
        skin_joint_hidden_states=joints,joint_valid_mask=valid,
        auxiliary_joint_category_taxonomy_sha256=model.cfg.humanoid_auxiliary_taxonomy_sha256,
        body_role_policy=model.cfg.axis_body_role_policy,
        humanoid_semantic_prediction=semantic_context[0],
        body_alignment_proposal=alignment,
        auxiliary_joint_category_proposal=_material_auxiliary_ownership(model,control,seq,semantic_context),
        rig_sequence=seq,skin=skin,latent=z,
        authority="UNQUALIFIED_MATERIAL_DOMAIN_CANDIDATE",compiler_admission=False)

