"""E05 observation pose measurement on the actual generated puppet.

Native reference/observation tensors are evaluation-only. Only the existing
observation bootstrap and pose bridge receive conditioning. Role identity,
not joint or vertex correspondence, is the comparison address.
"""
from collections.abc import Mapping
import torch
from models.axis.rig_program_model_v6 import RigTokenKindV6
from models.rss_vnext.contracts import RSSvNextSceneState
from models.rss_vnext.material_observation_pose_v1 import (
    GeneratedObservationPosePolicyV1,material_observation_pose_fields_v1,
    generated_observation_pose_fields_v1,_native_observation_source_values_v1,
    predict_v8_observation_pose_v1,replay_v8_observation_pose_v1)
from models.rss_vnext.humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1
from models.rss_vnext.material_record_behavior_v1 import surface_trace_v1,trace_mmd_v1
from models.rss_vnext.material_corner_fans_v1 import measure_material_static_carrier_v1
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.attachment_face_correspondence_v1 import axis_sequence_digest_v1
from .native_factory_flow_evaluator_v8 import symmetric_quadrature_distance_v8,_BOOTSTRAP_HOLDS


def _require(row,expected):
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("FACTORY_OBSERVATION_EVALUATOR_SOURCE_RECEIPT_HOLD")


def _role_rows(sequence):
    if sequence.kind_ids.ndim!=2 or sequence.kind_ids.shape[0]!=1:
        raise ValueError("FACTORY_OBSERVATION_ROLE_SEQUENCE_DOMAIN")
    return sequence.pointer_b[0,sequence.attention_mask[0].bool()&
        (sequence.kind_ids[0]==int(RigTokenKindV6.JOINT))]


def _pose_pivots(bind,matrices):
    if (bind.ndim!=2 or bind.shape[-1]!=3 or not len(bind)
            or matrices.shape!=(len(bind),4,4) or bind.device!=matrices.device
            or not bind.is_floating_point() or not matrices.is_floating_point()
            or not bool(torch.isfinite(bind).all() and torch.isfinite(matrices).all())
            or not torch.equal(matrices[:,3],matrices.new_tensor([0,0,0,1]).expand(len(bind),4))):
        raise ValueError("FACTORY_OBSERVATION_PIVOT_DOMAIN")
    return (matrices[:,:3,:3].double()@bind.double()[...,None]).squeeze(-1)+matrices[:,:3,3].double()


def reviewed_observation_role_pivot_fields_v8(*,native_fields,sequence,role_names,
        selected_roles,source_posed_pivots,evidence_sha256):
    """Exact external review candidate fields, NOT a minted review.

    Independently reviewed pivot locations/roles are required. An available
    source skin matrix or a rotation mask alone does not prove role support.
    """
    if (native_fields.get("schema")!="RSSvNext.NativeObservationPoseTeacher.v3"
            or type(role_names) is not tuple or not role_names
            or any(type(n) is not str or not n.strip() for n in role_names)
            or len(set(role_names))!=len(role_names)
            or type(selected_roles) is not tuple or not selected_roles
            or any(type(i) is not int or not 0<=i<len(role_names) for i in selected_roles)
            or tuple(sorted(set(selected_roles)))!=selected_roles
            or type(evidence_sha256) is not str or len(evidence_sha256)!=64
            or any(c not in "0123456789abcdef" for c in evidence_sha256)):
        raise ValueError("FACTORY_OBSERVATION_ROLE_REVIEW_DOMAIN")
    roles=_role_rows(sequence)
    if (source_posed_pivots.shape!=(len(roles),3)
            or source_posed_pivots.device!=roles.device
            or not source_posed_pivots.is_floating_point()
            or not bool(torch.isfinite(source_posed_pivots).all())
            or any(int((roles==i).sum())!=1 for i in selected_roles)):
        raise ValueError("FACTORY_OBSERVATION_SOURCE_ROLE_SUPPORT_HOLD")
    return dict(schema="BUSTED.ObservationRolePivotReview.v8.1",
        dataset_manifest_sha256=native_fields["dataset_manifest_sha256"],
        source_qualification_key=native_fields["source_qualification_key"],
        native_observation_receipt_sha256=digest_json(native_fields),
        source_axis_sequence_sha256=axis_sequence_digest_v1(sequence),
        role_names=list(role_names),selected_roles=list(selected_roles),
        source_posed_pivots_sha256=tensor_sha256_v1(source_posed_pivots),
        evidence_sha256=evidence_sha256,independent_role_and_posed_pivot_review=True,
        absolute_anatomical_pivot_positions_qualified=True)


def measure_reviewed_role_pivot_rmse_v8(*,source_roles,source_pivots,
        generated_roles,generated_pivots,selected_roles):
    if (source_roles.ndim!=1 or generated_roles.ndim!=1
        or source_roles.dtype!=torch.long or generated_roles.dtype!=torch.long
        or source_pivots.shape!=(len(source_roles),3)
        or generated_pivots.shape!=(len(generated_roles),3)
        or any(x.device!=source_pivots.device for x in (source_roles,generated_roles,generated_pivots))
        or not bool(torch.isfinite(source_pivots).all() and torch.isfinite(generated_pivots).all())
        or type(selected_roles) is not tuple or not selected_roles
        or any(type(i) is not int or i<0 for i in selected_roles)
        or len(set(selected_roles))!=len(selected_roles)):
        raise ValueError("FACTORY_OBSERVATION_ROLE_MEASURE_DOMAIN")
    rows=[];errors=[]
    for role in selected_roles:
        src=torch.where(source_roles==role)[0]
        gen=torch.where(generated_roles==role)[0]
        if len(src)!=1:
            raise ValueError("FACTORY_OBSERVATION_SOURCE_ROLE_SUPPORT_HOLD")
        if len(gen)!=1:
            rows.append(dict(role=role,status="MISSING" if not len(gen) else "AMBIGUOUS",
                             error_anatomical=None))
            continue
        d=(source_pivots[src[0]].double()-generated_pivots[gen[0]].double()).norm()
        errors.append(d);rows.append(dict(role=role,status="MEASURED",error_anatomical=float(d)))
    return dict(role_rows=rows,reviewed_role_count=len(selected_roles),measured_role_count=len(errors),
        role_coverage=len(errors)/len(selected_roles),
        rmse_anatomical=float(torch.stack(errors).square().mean().sqrt())
            if len(errors)==len(selected_roles) else None)


@torch.no_grad()
def measure_generated_observation_candidate_v8(model,candidate,*,native_reference,native_posed,
        native_faces,source_roles,source_posed_pivots,selected_roles,policy):
    if (type(policy) is not GeneratedObservationPosePolicyV1
            or candidate.get("authority")!="UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP"
            or candidate.get("compiler_admission") is not False):
        raise ValueError("FACTORY_OBSERVATION_BOOTSTRAP_DOMAIN")
    f=candidate["bind_faces"];x=candidate["canonical_xyz"]
    topology=measure_material_static_carrier_v1(f,len(x))
    result=dict(measurements=dict(generated_observation_replay_valid=None,
        observation_surface_distance_anatomical=None,observation_role_pivot_rmse_anatomical=None),
        generated_topology=topology,generated_vertex_count=len(x),generated_face_count=len(f),
        generated_joint_count=len(candidate["bind_relation"].joint_xyz))
    m=result["measurements"]
    if not topology["static_topology_eligible"]:
        m["generated_observation_replay_valid"]=0
        result["status"]="GENERATED_STATIC_TOPOLOGY_HOLD";return result
    # Exactly the runtime bridge and hard LBS path. No source input.
    pred=predict_v8_observation_pose_v1(model,candidate,condition_memory=candidate["condition_memory"])
    try:
        posed=replay_v8_observation_pose_v1(candidate,pred,candidate["mechanics"]["hard"][0])
    except ValueError as exc:
        if str(exc) not in ("MATERIAL_OBSERVATION_POSE_RIGID_HOLD",
                "MATERIAL_OBSERVATION_POSE_FK_HOLD","MATERIAL_OBSERVATION_POSE_REPLAY_DRIFT"):raise
        m["generated_observation_replay_valid"]=0;result["status"]=str(exc);return result
    m["generated_observation_replay_valid"]=1
    # Area quadrature in each posed surface, without global rigid alignment.
    # Absolute anatomical position is part of the observation task.
    source=surface_trace_v1(native_posed,native_faces,native_posed[None],max_samples=policy.max_samples)
    try:
        generated=surface_trace_v1(posed,f,posed[None],max_samples=policy.max_samples)
    except ValueError as exc:
        if str(exc)!="MATERIAL_TRACE_DEGENERATE_SURFACE_HOLD":raise
        result["status"]="GENERATED_OBSERVATION_DEGENERATE_SURFACE_HOLD";return result
    m["observation_surface_distance_anatomical"]=float(symmetric_quadrature_distance_v8(
        generated,source,chunk=policy.trace_chunk))
    result["posed_area_ratio"]=float(generated.area/source.area)
    a=surface_trace_v1(native_reference,native_faces,native_posed[None],max_samples=policy.max_samples)
    b=surface_trace_v1(x,f,posed[None],max_samples=policy.max_samples)
    result["observation_trace_mmd_squared"]=float(trace_mmd_v1(a,b,bandwidths=policy.bandwidths,
        chunk=policy.trace_chunk))
    roles=_role_rows(candidate["mechanics"]["seq"])
    pivots=_pose_pivots(candidate["bind_relation"].joint_xyz,pred.matrices)
    review=measure_reviewed_role_pivot_rmse_v8(source_roles=source_roles,
        source_pivots=source_posed_pivots,generated_roles=roles,
        generated_pivots=pivots,selected_roles=selected_roles)
    m["observation_role_pivot_rmse_anatomical"]=review["rmse_anatomical"]
    result.update(role_measurement=review,generated_posed_xyz_sha256=tensor_sha256_v1(posed),
        generated_pose_matrices_sha256=tensor_sha256_v1(pred.matrices),
        status="MEASURED_NOT_ADMITTED" if review["rmse_anatomical"] is not None
            else "GENERATED_OBSERVATION_ROLE_SUPPORT_HOLD")
    return result


@torch.no_grad()
def evaluate_native_observation_generation_v8(*,model,teacher,sequence,manifest,registry,
        canonical,canonical_axis,state=None,proposal,observation_grid_target,targets,policy,
        selected_roles,role_evidence_sha256,live_condition=None):
    if (any(m.training for m in model.modules())
        or model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
        or type(policy) is not GeneratedObservationPosePolicyV1):
        raise ValueError("FACTORY_OBSERVATION_EVALUATOR_V8_SINGLE_SOURCE_REQUIRED")
    fields,state=material_observation_pose_fields_v1(model,teacher,state,manifest,sequence=sequence,
        canonical=canonical,canonical_axis=canonical_axis,observation_grid_target=observation_grid_target,
        proposal=proposal,targets=targets,registry=registry,live_condition=live_condition,return_state=True)
    if (not isinstance(state,RSSvNextSceneState) or state.generated_view_count!=6
        or state.observed_rgba.ndim!=5 or state.observed_rgba.shape[:3]!=(1,1,4)
        or state.camera_features is not None):
        raise ValueError("FACTORY_OBSERVATION_EVALUATOR_V8_SINGLE_SOURCE_REQUIRED")
    key=teacher.source_qualification_key
    _require(registry.get(key+":native_observation_pose"),fields)
    generated_fields=generated_observation_pose_fields_v1(fields,policy)
    _require(registry.get(key+":generated_observation_pose"),generated_fields)
    if targets.vertex_mask.dtype!=torch.bool or not bool(targets.vertex_mask.all()):
        raise ValueError("FACTORY_OBSERVATION_FULL_SURFACE_SUPPORT_HOLD")
    w=teacher.source_face_witness;skin=teacher.native_skin
    auth=dict(manifest=manifest,source_key=key,registry=registry)
    native_reference,_,_=canonical.admit(w,skin,**auth)
    _,bind,_=canonical.bind_evaluation(w,skin,**auth)
    _,parents=axis_joint_rest_from_sequence_v1(sequence,model.axis.config)
    native_posed,_,_,_=_native_observation_source_values_v1(targets=targets,witness=w,native_skin=skin,
        canonical=canonical,native_bind_joints=bind,parents=parents)
    source_pivots=_pose_pivots(bind,canonical.frame.source_skin_to_anatomical(targets.source_skin_matrices))
    role_fields=reviewed_observation_role_pivot_fields_v8(native_fields=fields,sequence=sequence,
        role_names=tuple(model.cfg.humanoid_body_template_joint_names),selected_roles=selected_roles,
        source_posed_pivots=source_pivots,evidence_sha256=role_evidence_sha256)
    _require(registry.get(key+":observation_role_pivots"),role_fields)
    report=dict(schema="BUSTED.NativeGeneratedObservationMeasurement.v8.1",
        source_qualification_key=key,native_observation_receipt_sha256=digest_json(fields),
        generated_observation_receipt_sha256=digest_json(generated_fields),
        role_review_sha256=digest_json(role_fields),generation_policy_sha256=digest_json(policy.binding_fields()),
        measurements=dict(generated_observation_replay_valid=None,observation_surface_distance_anatomical=None,
            observation_role_pivot_rmse_anatomical=None),native_to_generated_correspondence=False,
        source_pose_teacher_forced=False,source_skin_teacher_forced=False,training_admission=False,
        compiler_admission=False)
    for k in ("condition_execution_policy","historical_live_flow_source_sha256",
              "evaluated_H_sha256","evaluated_triplanes_sha256"):
        if k in fields:report[k]=fields[k]
    try:
        candidate=policy.bootstrap(model,state,proposal)
    except ValueError as exc:
        if str(exc) not in _BOOTSTRAP_HOLDS:raise
        report["measurements"]["generated_observation_replay_valid"]=0
        report["status"]=str(exc);return report
    report.update(measure_generated_observation_candidate_v8(model,candidate,
        native_reference=native_reference,native_posed=native_posed,native_faces=w.faces,
        source_roles=_role_rows(sequence),source_posed_pivots=source_pivots,
        selected_roles=selected_roles,policy=policy))
    return report
