"""E05 FLOW phase evaluator, generated actor and independently indexed source.

The generation call receives exactly the existing observation-only bootstrap
inputs. Native source counts, poses, addresses and skin never enter it.
Finite source-area quadrature distance (anatomical length) and Gaussian
trace MMD squared (dimensionless) are separate metrics. Part recall here
means reviewed distinct BODY role / AUX region action addresses with all
requested probes executable, NOT complete part detection or physical DOF
proof. Missing generated probes stay in the denominator and behavior HOLDs.
"""
from collections.abc import Mapping
import torch
from models.rss_vnext.contracts import RSSvNextSceneState
from models.rss_vnext.material_observation_pose_v1 import GeneratedObservationPosePolicyV1
from models.rss_vnext.material_record_behavior_v1 import (
    RoleRotationProbeV1,qualified_record_trace_source_v1,surface_trace_v1,
    trace_mmd_v1,generated_role_probe_poses_v1)
from models.rss_vnext.material_record_aux_probe_v1 import AuxiliaryRotationProbeV1
from models.rss_vnext.material_corner_fans_v1 import measure_material_static_carrier_v1
from models.rss_vnext.native_material_training_v1 import (
    material_flow_fields_v1,record_proposal_binding_fields_v1)
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1


@torch.no_grad()
def symmetric_quadrature_distance_v8(a,b,*,chunk):
    """Equal directional mean of area-weighted nearest sampled squared
    distances, square-rooted. Finite quadrature, not exact mesh Hausdorff
    or correspondence. Uses only anatomical XYZ of each trace.
    """
    if type(chunk) is not int or not 1<=chunk<=1024:
        raise ValueError("FACTORY_FLOW_DISTANCE_CHUNK")
    def one(s,t):
        x=s.values[:,:3].double();y=t.values[:,:3].double()
        w=s.mass.double()
        if (x.ndim!=2 or y.ndim!=2 or x.shape[1]!=3 or y.shape[1]!=3
                or not len(x) or not len(y) or w.shape!=(len(x),)
                or x.device!=y.device or w.device!=x.device
                or not bool(torch.isfinite(x).all() and torch.isfinite(y).all() and torch.isfinite(w).all())
                or bool((w<0).any()) or not bool(w.sum()>0)):
            raise ValueError("FACTORY_FLOW_DISTANCE_DOMAIN")
        result=x.new_zeros(())
        for q,mass in zip(x.split(chunk),w.split(chunk)):
            best=q.new_full((len(q),),float("inf"))
            for k in y.split(chunk):
                # Direct Euclidean difference avoids cancellation for
                # nearby points with large absolute coordinates.
                d=torch.cdist(q,k,compute_mode="donot_use_mm_for_euclid_dist").square().amin(-1)
                best=torch.minimum(best,d)
            result=result+(mass*best).sum()
        return result/w.sum()
    return ((one(a,b)+one(b,a))*.5).sqrt()


def _part_address(p):
    if type(p) is RoleRotationProbeV1:
        return ("BODY_ROLE",p.role)
    if type(p) is AuxiliaryRotationProbeV1:
        return ("AUX_REGION",p.category,p.region_min,p.region_max)
    raise ValueError("FACTORY_FLOW_ACTION_ADDRESS_DOMAIN")


def _reviewed_action_recall_v8(probes,success):
    if len(probes)!=len(success) or not len(probes) or any(type(x) is not bool for x in success):
        raise ValueError("FACTORY_FLOW_ACTION_COVERAGE_DOMAIN")
    groups={}
    for p,ok in zip(probes,success):
        key=_part_address(p)
        groups[key]=groups.get(key,True) and ok
    return sum(groups.values())/len(groups),len(groups)


_ACTION_HOLDS={
    "MATERIAL_TRACE_ROLE_UNKNOWN_HOLD","MATERIAL_TRACE_DOF_UNKNOWN_HOLD",
    "MATERIAL_AUX_PROBE_AMBIGUOUS_INSTANCE_HOLD","MATERIAL_AUX_PROBE_COUPLED_PART_HOLD",
    "MATERIAL_TRACE_EMITTED_FRAME_HOLD",
}
_BOOTSTRAP_HOLDS={
    "MATERIAL_RECORD_BOOTSTRAP_SLOT_BUDGET_HOLD",
    "MATERIAL_RECORD_BOOTSTRAP_GEOMETRY_HOLD",
    "MATERIAL_RECORD_BOOTSTRAP_DEGENERATE_FACE_HOLD",
    "MATERIAL_RECORD_REPLAY_VERTEX_BUDGET_HOLD",
    "MATERIAL_POINTER_OWNER_BUDGET_HOLD","MATERIAL_POINTER_FACE_BUDGET_HOLD",
    "MATERIAL_GENERATED_BIND_REPLAY_HOLD","AXIS_MATERIAL_JOINT_ADDRESS_TIE_HOLD",
    "MATERIAL_ARTICULATION_COUNT_MISMATCH_HOLD",
}


@torch.no_grad()
def measure_generated_flow_candidate_v8(model,candidate,native,probes,*,policy,aux_min_probability):
    if (type(policy) is not GeneratedObservationPosePolicyV1
            or candidate.get("authority")!="UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP"
            or candidate.get("compiler_admission") is not False):
        raise ValueError("FACTORY_FLOW_BOOTSTRAP_DOMAIN")
    x=candidate["canonical_xyz"];f=candidate["bind_faces"]
    topology=measure_material_static_carrier_v1(f,len(x))
    result=dict(measurements=dict(generated_bootstrap_valid=int(topology["static_topology_eligible"]),
        generated_surface_distance_anatomical=None,qualified_part_recall=None,
        generated_behavior_distance=None),generated_topology=topology,
        generated_vertices=len(x),generated_faces=len(f),
        generated_joints=len(candidate["mechanics"]["joint_xyz"]))
    if not topology["static_topology_eligible"]:
        result["status"]="GENERATED_STATIC_TOPOLOGY_HOLD";return result
    # Geometry still has a measured value when part/behavior support fails.
    geom=surface_trace_v1(x,f,x[None],max_samples=policy.max_samples)
    m=result["measurements"]
    m["generated_surface_distance_anatomical"]=float(symmetric_quadrature_distance_v8(
        geom,native,chunk=policy.trace_chunk))
    # Diagnostic, not a fifth phase-gate metric.
    result["generated_to_source_area_ratio"]=float(geom.area/native.area)
    poses=[];success=[];failures=[]
    role_count=len(model.cfg.humanoid_body_template_joint_names)
    for i,p in enumerate(probes):
        aux=type(p) is AuxiliaryRotationProbeV1
        try:
            pose=generated_role_probe_poses_v1(candidate,(p,),role_count,
                model=model if aux else None,aux_min_probability=aux_min_probability if aux else None)
        except ValueError as exc:
            if str(exc) not in _ACTION_HOLDS:raise
            success.append(False);failures.append(dict(probe_index=i,reason=str(exc)))
            continue
        poses.append(pose[0]);success.append(True)
    recall,count=_reviewed_action_recall_v8(probes,success)
    m["qualified_part_recall"]=recall
    result.update(reviewed_action_address_count=count,requested_probe_count=len(probes),
        failed_probes=failures,executed_probe_count=sum(success))
    if not all(success):
        result["status"]="GENERATED_ACTION_SUPPORT_HOLD";return result
    student=surface_trace_v1(x,f,torch.stack(poses),max_samples=policy.max_samples)
    m["generated_behavior_distance"]=float(trace_mmd_v1(student,native,
        bandwidths=policy.bandwidths,chunk=policy.trace_chunk))
    result["status"]="MEASURED_NOT_ADMITTED"
    return result


@torch.no_grad()
def evaluate_native_flow_generation_v8(*,model,teacher,sequence,manifest,registry,
        canonical,canonical_axis,state=None,proposal,observation_grid_target,policy,
        source_poses,source_mask,probes,aux_min_probability=None,live_condition=None):
    live=live_condition is not None
    if live and state is not None:
        raise ValueError("FACTORY_FLOW_EVALUATOR_CACHED_LIVE_CONDITION")
    if (any(m.training for m in model.modules())
            or model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or type(policy) is not GeneratedObservationPosePolicyV1
            or (not live and (not isinstance(state,RSSvNextSceneState) or state.observed_rgba.ndim!=5
                or state.observed_rgba.shape[:3]!=(1,1,4) or state.camera_features is not None
                or state.generated_view_count!=6))):
        raise ValueError("FACTORY_FLOW_EVALUATOR_V8_SINGLE_OBSERVATION_REQUIRED")
    policy_fields=policy.binding_fields()
    key=teacher.source_qualification_key
    # Same pre-existing flow source and upstream execution pins as F16.
    flow=material_flow_fields_v1(model,teacher,state,manifest,proposal=proposal,sequence=sequence,
        canonical=canonical,canonical_axis=canonical_axis,observation_grid_target=observation_grid_target,
        registry=registry,**({"live_condition":live_condition} if live else {}))
    def require(row,expected):
        if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
            raise ValueError("FACTORY_FLOW_EVALUATOR_SOURCE_RECEIPT_HOLD")
    require(registry.get(key+":material_flow"),flow)
    if live:
        from models.rss_vnext.material_live_iris_v8 import encode_frozen_iris_condition_v8
        state=encode_frozen_iris_condition_v8(model,live_condition,manifest=manifest,source_key=key,
            asset=teacher.source_face_witness.source_asset_sha256,registry=registry)
    proposal_fields=record_proposal_binding_fields_v1(state,proposal)
    require(registry.get(key+":record_proposal"),dict(**proposal_fields,
        upstream_execution_qualified=True,dataset_manifest_sha256=manifest,source_qualification_key=key))
    native,trace_fields=qualified_record_trace_source_v1(model,teacher,
        source_poses=source_poses,source_mask=source_mask,probes=probes,manifest=manifest,
        registry=registry,max_samples=policy.max_samples,canonical=canonical,
        aux_min_probability=aux_min_probability)
    report=dict(schema="BUSTED.NativeGeneratedFlowMeasurement.v8.1",
        source_qualification_key=key,flow_source_sha256=digest_json(flow),
        trace_source_sha256=digest_json(trace_fields),generation_policy_sha256=digest_json(policy_fields),
        metrics_policy="SYMMETRIC_AREA_QUADRATURE_RMSE_AND_FULL_ROLE_TRACE_MMD_SQUARED_V1",
        part_recall_policy="ALL_REQUESTED_PROBES_PER_DISTINCT_REVIEWED_ACTION_ADDRESS_V1",
        measurements=dict(generated_bootstrap_valid=None,generated_surface_distance_anatomical=None,
            qualified_part_recall=None,generated_behavior_distance=None),
        native_to_generated_correspondence=False,native_structure_teacher_forced=False,
        native_skin_teacher_forced=False,training_admission=False,compiler_admission=False)
    if live:
        report.update(condition_execution_policy="FRESH_IRIS_PER_FORWARD_V8",
            evaluated_H_sha256=tensor_sha256_v1(state.local_features),
            evaluated_triplanes_sha256=tensor_sha256_v1(state.scene_triplanes))
    try:
        # The ONLY call producing candidate geometry/mechanics.
        candidate=policy.bootstrap(model,state,proposal)
    except ValueError as exc:
        if str(exc) not in _BOOTSTRAP_HOLDS:raise
        report["measurements"]["generated_bootstrap_valid"]=0
        report["status"]=str(exc);return report
    report.update(measure_generated_flow_candidate_v8(model,candidate,native,probes,
        policy=policy,aux_min_probability=aux_min_probability))
    report["generated_reference_xyz_sha256"]=tensor_sha256_v1(candidate["canonical_xyz"])
    report["generated_faces_sha256"]=tensor_sha256_v1(candidate["bind_faces"])
    report["generated_skin_sha256"]=tensor_sha256_v1(candidate["mechanics"]["hard"])
    return report
