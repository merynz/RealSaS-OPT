from __future__ import annotations

"""Conditional V8 bind admission through the EXISTING Compiler authorities.

External host registry must independently attest exact full-model execution,
original-source binding and observation-pose hypothesis replay. No receipt is
minted here for those claims; unavailable evidence is a hard HOLD.
"""
from collections.abc import Mapping
from hashlib import sha256
from dataclasses import replace
import math
import numpy as np
import torch
from compiler.realsas_compiler_core.types import QualificationError
from compiler.realsas_compiler_core.hashing import content_sha256
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.material_observation_pose_v1 import replay_v8_observation_pose_v1
from .rss_vnext_v8_reference_skin_replay_v1 import replay_v8_reference_skin_and_static_v1
from .rss_vnext_v8_bind_program_v1 import (
    exact_bind_mesh_rows_v1,lower_v8_bind_program_v1,_array,
    v8_socket_execution_sha256_v1,measure_v8_socket_surface_candidates_v1,v8_open_pin_wire_v1,
)
from . import rss_vnext_raw_mesh_admission_v1 as raw


def _sha(v):
    return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)


def observation_execution_fields_v1(outcome,pose,source,replay,*,scene_digest,socket_config=None):
    b=outcome["bind_relation"]; m=outcome["mechanics"]
    f=outcome.get("faces",outcome.get("bind_faces"))
    if not _sha(scene_digest):
        raise QualificationError("V8_OBSERVATION_SCENE_DIGEST")
    return dict(schema="RealSaS.RSSvNext.V8ObservationExecutionAdmission.v1",
        source_binding_sha256=source.source_binding_sha256,
        original_file_sha256=[sha256(v).hexdigest() for v in source.original_files],
        scene_content_sha256=scene_digest,checkpoint_sha256=replay["checkpoint_sha256"],
        reference_skin_replay_sha256=replay["replay_sha256"],
        faces_sha256=tensor_sha256_v1(f),bind_xyz_sha256=tensor_sha256_v1(b.xyz),
        bind_joint_sha256=tensor_sha256_v1(b.joint_xyz),bind_basis_sha256=tensor_sha256_v1(b.joint_basis),
        reference_basis_sha256=tensor_sha256_v1(outcome["reference_basis"]),
        observation_matrices_sha256=tensor_sha256_v1(pose.matrices),
        observation_xyz_sha256=tensor_sha256_v1(pose.xyz),
        conditioning_sha256=pose.conditioning_sha256,
        socket_execution_sha256=v8_socket_execution_sha256_v1(outcome,socket_config),
        full_model_output_independently_replayed=True,
        observation_pose_hypothesis_independently_replayed=True,
        original_views_same_pose_independently_reviewed=True,
        original_images_not_generated_views=True)


@torch.no_grad()
def admit_v8_bind_mesh_and_skin_v1(outcome,pose,*,source,scene_digest,execution_key,
        trusted_execution_registry,skin_policy,solver_limits,model_provenance,**replay_kwargs):
    """Reopen embedded decoder, replay observation LBS, measure original alpha.

    Returns no canonical artifact on failure. Mesh static admission is only
    fitted two-view observation evidence, not hidden geometry/pose truth.
    Existing Skin qualification may apply explicit bounded simplex correction;
    exact nonzero support and post-correction numerical drift are audited.
    """
    if (not isinstance(trusted_execution_registry,Mapping) or not isinstance(execution_key,str)
            or not execution_key or not isinstance(skin_policy,Mapping)
            or set(skin_policy)!={"max_simplex_repair_l1","max_total_correction_l1",
                                  "max_influences","max_canonical_weight_error"}):
        raise QualificationError("V8_ADMISSION_POLICY_REQUIRED")
    for k in ("max_simplex_repair_l1","max_total_correction_l1","max_canonical_weight_error"):
        v=skin_policy[k]
        if type(v) not in (float,int) or not math.isfinite(v) or v<0:
            raise QualificationError("V8_ADMISSION_SKIN_POLICY_DOMAIN")
    if skin_policy["max_simplex_repair_l1"]>5e-5 or skin_policy["max_canonical_weight_error"]>5e-5:
        raise QualificationError("V8_ADMISSION_SKIN_POLICY_TOO_WEAK")
    cfg=replay_kwargs["model_config"]
    if (type(skin_policy["max_influences"]) is not int
            or skin_policy["max_influences"]!=cfg.skin_max_influences):
        raise QualificationError("V8_ADMISSION_SKIN_INFLUENCE_POLICY")
    replay,actual,ref,codec=replay_v8_reference_skin_and_static_v1(outcome,source=source,
        _return_replay_tensors=True,**replay_kwargs)
    expected=observation_execution_fields_v1(outcome,pose,source,replay,scene_digest=scene_digest,
        socket_config=cfg.axis_config())
    trusted=trusted_execution_registry.get(execution_key)
    if not isinstance(trusted,Mapping) or any(trusted.get(k)!=v for k,v in expected.items()):
        raise QualificationError("V8_OBSERVATION_INDEPENDENT_EXECUTION_HOLD")
    obs=replay_v8_observation_pose_v1(outcome,pose,actual[0])
    b=outcome["bind_relation"]; m=outcome["mechanics"]
    f=outcome.get("faces",outcome.get("bind_faces"))
    x,faces,observation=_array(b.xyz),f.detach().cpu().numpy(),_array(obs)
    if (not replay["static"]["bind_quality"]["passed"]
            or not replay["static"]["reference_quality"]["passed"]):
        return None,None,None,dict(status="FAIL_BIND_OR_REFERENCE_QUALITY",replay=replay)
    observation_quality=raw._quality_metrics(observation,faces)
    matched,views=raw._measure_source_views(source,observation,faces) if observation_quality["passed"] else (False,[])
    for view in views:
        if not math.isfinite(view.get("silhouette_edge_p95_px",0.)):
            view["silhouette_edge_p95_px"]=None
    witness=dict(schema="RealSaS.RSSvNext.V8BindObservationStaticAdmission.v1",
        execution_evidence_sha256=content_sha256(expected),reference_skin_replay=replay,
        observation_xyz_sha256=tensor_sha256_v1(obs),observation_quality=observation_quality,
        original_view_results=views,source_static_silhouette_qualified=bool(matched),
        source_camera_calibrated=False,source_pose_truth_qualified=False,
        hidden_geometry_qualified=False,product_revision_minted=False)
    if not matched:
        return None,None,None,witness
    # Same actual indexed graph components; no inferred semantic weld.
    from models.rss_vnext.native_material_training_v1 import _component_ids
    comp=_component_ids(f,len(x)).detach().cpu().numpy()
    candidate,_,_,_=raw._candidate_from_tessa(xyz=x,faces=faces,component_ids=comp,
        receipt=dict(source_binding_sha256=source.source_binding_sha256,
            checkpoint_sha256=replay["checkpoint_sha256"]),
        scene_digest=scene_digest,bind_reference_v8=True)
    addresses=raw.build_surface_addressing(candidate)
    static=raw.StaticCanonicalMeshQualificationIR(
        candidate_mesh_binding_hash=candidate.candidate_lineage_hash,
        surface_addressing_binding_hash=addresses.addressing_hash,
        appearance_domain_binding_hash="",geometry_gate_binding_hash=content_sha256(witness),
        partition_binding_hash=candidate.partition_binding_hash,
        qualification_report=dict(status="PASS_STATIC_CANONICAL_CARRIER",
            static_quality_policy_passed=True,source_fidelity_qualification_passed=True,
            source_fidelity_scope="TWO_ORIGINAL_ALPHA_MASKS_REPLAYED_OBSERVATION_POSE_FITTED_CAMERAS",
            source_3d_geometry_qualified=False,source_original_camera_qualified=False,
            source_rgb_surface_ownership_qualified=False,source_hidden_surface_truth_claimed=False,
            demo_geometry_lineage=False),qualification_hash="",
        metadata=dict(source_geometry_unobserved=True,anatomical_bind_reference_observation_distinct=True))
    static=replace(static,qualification_hash=raw.static_mesh_qualification_hash(static))
    carrier=raw.build_mechanical_carrier_evidence_v1(candidate,static_qualification=static,surface_addressing=addresses)
    mesh=raw.mint_canonical_mesh_v1(candidate,static_qualification=static,carrier_evidence=carrier,
        proposal_evidence_refs=(replay["checkpoint_sha256"],scene_digest,content_sha256(witness)))
    lower=lower_v8_bind_program_v1(outcome,mesh,config=cfg.axis_config(),codec_binding=codec,
        model_provenance=model_provenance,limits=solver_limits)
    rig,code=lower["rig"],lower["codes"]
    if lower["reference_program"]["status"]!="PASS_MEASURED_REFERENCE_PROGRAM":
        return None,None,None,dict(witness,reference_program_status=lower["reference_program"]["status"])
    skin,skin_report,post=_mint_v8_replayed_skin_v1(outcome,mesh,rig,code,actual,
        policy=skin_policy,model_provenance=model_provenance)
    # The deployed canonical skin can include the existing bounded simplex
    # correction. Recheck the final geometry; don't promote pre-correction
    # image quality to deployed geometry evidence.
    from models.rss_vnext.material_bind_relation_v1 import reference_skin_from_bind_relation_v1
    from models.rss_vnext.material_record_pose_v1 import bind_to_canonical_v1
    mat=reference_skin_from_bind_relation_v1(b,m["joint_xyz"],outcome["reference_basis"])
    final_ref=bind_to_canonical_v1(b.xyz,post.to(b.xyz),mat)
    final_obs=replay_v8_observation_pose_v1(outcome,pose,post)
    reference_drift=float((final_ref-ref).abs().max())
    observation_drift=float((final_obs-obs).abs().max())
    tol=replay_kwargs.get("reference_atol",5e-5)
    if (not math.isfinite(reference_drift) or not math.isfinite(observation_drift)
            or max(reference_drift,observation_drift)>tol):
        raise QualificationError("V8_CANONICAL_SKIN_POSE_CORRECTION_DRIFT")
    final_quality=raw._quality_metrics(_array(final_obs),faces)
    final_match,final_views=(raw._measure_source_views(source,_array(final_obs),faces)
                            if final_quality["passed"] else (False,[]))
    for view in final_views:
        if not math.isfinite(view.get("silhouette_edge_p95_px",0.)):
            view["silhouette_edge_p95_px"]=None
    final=dict(reference_drift=reference_drift,observation_drift=observation_drift,
        final_observation_xyz_sha256=tensor_sha256_v1(final_obs),quality=final_quality,
        view_results=final_views,passed=bool(final_match))
    if not final_match:
        return None,None,None,dict(witness,status="FAIL_FINAL_CANONICAL_SKIN_OBSERVATION",
            final_skin_observation=final)
    # Only the already accepted independent execution context can supply a
    # V8 socket readout. Do not fabricate old RawRig/RawSkin receipt schemas.
    socket_receipts={}
    if expected["socket_execution_sha256"] is not None:
        measurement=measure_v8_socket_surface_candidates_v1(outcome,mesh,
            config=cfg.axis_config(),max_pairs=128)
        pin_wire=v8_open_pin_wire_v1(outcome,scene_content_sha256=scene_digest,
            checkpoint_sha256=expected["checkpoint_sha256"])
        socket_receipts=_v8_socket_candidate_receipts(mesh,rig,skin,measurement,expected,
            raw_pin_scores=pin_wire)
    return mesh,rig,skin,dict(witness,**socket_receipts,static_qualification=static.to_dict(),
        skin_report=skin_report,reference_program_status=lower["reference_program"]["status"],
        final_skin_observation=final,compiler_admission=False)


def _v8_socket_candidate_receipts(mesh,rig,skin,measurement,accepted_execution,*,raw_pin_scores=None):
    """Internal admission step; accepted_execution has passed trusted registry comparison.

    Receipt is a model hypothesis, not a contact registry or product release.
    Existing attachment program may explicitly select a candidate using these
    receipts and the existing structural/probe/runtime courts.
    """
    from compiler.realsas_compiler_core.mechanics_neural_attachment_candidates_v1 import (
        V8_RIG_SCHEMA,V8_SKIN_SCHEMA,measure_neural_attachment_candidates_v1,
    )
    if (not _sha(accepted_execution.get("socket_execution_sha256"))
            or measurement.get("socket_execution_sha256")!=accepted_execution["socket_execution_sha256"]):
        raise QualificationError("V8_SOCKET_INDEPENDENT_EXECUTION_DRIFT")
    parents=dict(canonical_mesh_lineage_hash=mesh.mesh_lineage_hash,
        canonical_rig_lineage_hash=rig.rig_lineage_hash,
        unified_checkpoint_sha256=accepted_execution["checkpoint_sha256"],
        original_source_content_sha256=accepted_execution["scene_content_sha256"],
        execution_evidence_sha256=content_sha256(accepted_execution),
        source_contact_qualified=False,attachment_qualified=False)
    r=dict(schema=V8_RIG_SCHEMA,**parents,
        socket_execution_sha256=accepted_execution["socket_execution_sha256"],
        socket_measurement=measurement)
    if raw_pin_scores is not None:
        from compiler.realsas_compiler_core.mechanics_open_pin_evidence_v1 import SCHEMA,validate_raw_scores_v1
        ids,events=validate_raw_scores_v1(raw_pin_scores)
        anchor_rows={x["anchor_event_index"]:x for x in measurement["anchor_frame_replay"]["rows"]}
        anchors={a.source_proposal_anchor_id:a.canonical_anchor_id for a in rig.attachment_anchors}
        by_source={v.source_candidate_vertex_id:v.canonical_mesh_vertex_id for v in mesh.vertices}
        try:
            canonical_ids=[by_source["RSSV:%08d"%i] for i in ids]
            anchor_ids=[anchors["P:A:%04d"%anchor_rows[i]["anchor_ordinal"]] for i in events]
        except KeyError as exc:
            raise QualificationError("V8_OPEN_PIN_CANONICAL_ADDRESS") from exc
        wire=dict(schema=SCHEMA,mesh_lineage_hash=mesh.mesh_lineage_hash,
            rig_lineage_hash=rig.rig_lineage_hash,raw_candidate=dict(raw_pin_scores),
            canonical_boundary_vertex_ids=canonical_ids,canonical_anchor_ids=anchor_ids,
            source_pin_truth_qualified=False,automatic_physics_activation=False)
        wire["replay_hash"]=content_sha256(wire)
        r["model_open_pin_replay"]=wire
    r["receipt_hash"]=content_sha256(r)
    s=dict(schema=V8_SKIN_SCHEMA,**parents,rig_receipt_hash=r["receipt_hash"],
        canonical_skin_lineage_hash=skin.skin_lineage_hash,
        neural_attachment_candidates=measure_neural_attachment_candidates_v1(
            mesh=mesh,rig=rig,skin=skin,rig_receipt=r))
    s["receipt_hash"]=content_sha256(s)
    return dict(neural_rig_receipt=r,neural_skin_receipt=s)


def _mint_v8_replayed_skin_v1(outcome,mesh,rig,code,actual,*,policy,model_provenance):
    """Internal worker step; actual must be the independently decoded tensor."""
    from models.mira.conditioning_v6 import build_mira_conditioning_v6,carrier_skin_proposal_from_decoded_v6
    from compiler.realsas_compiler_core.carrier_skin_v1 import qualify_carrier_skin_v1
    from compiler.realsas_compiler_core.canonical_skin_ir_v2 import mint_canonical_skin_v2
    from compiler.realsas_compiler_core.skin_code_ir_v1 import validate_skin_code_proposal_v1
    b=outcome["bind_relation"]; m=outcome["mechanics"]
    f=outcome.get("faces",outcome.get("bind_faces"))
    ordered=exact_bind_mesh_rows_v1(mesh,_array(b.xyz),f.detach().cpu().numpy())
    n,j=actual.shape[1:]
    source_joints=tuple("P:J:%04d"%i for i in range(j))
    validate_skin_code_proposal_v1(code,expected_proposal_joint_ids=source_joints,
        expected_rig_program_proposal_hash=code.rig_program_proposal_hash)
    by_code={v.proposal_joint_id:v.code_ids for v in code.rows}
    if tuple(by_code[k] for k in source_joints)!=tuple(tuple(row) for row in m["code_ids"][0].tolist()):
        raise QualificationError("V8_MINT_SKIN_CODE_DRIFT")
    by_vertex={v.canonical_mesh_vertex_id:i for i,v in enumerate(ordered)}
    by_joint={k:i for i,k in enumerate(source_joints)}
    if len(mesh.vertices)!=n or len(rig.joints)!=j or set(by_joint)!={v.source_proposal_joint_id for v in rig.joints}:
        raise QualificationError("V8_MINT_SKIN_ADDRESS_DRIFT")
    vi=[by_vertex[v.canonical_mesh_vertex_id] for v in mesh.vertices]
    ji=[by_joint[v.source_proposal_joint_id] for v in rig.joints]
    conditioning=build_mira_conditioning_v6(mesh,rig,device="cpu")
    weights=actual[0][vi][:,ji]
    proposal=carrier_skin_proposal_from_decoded_v6(weights,conditioning,
        model_provenance=model_provenance,max_influences=policy["max_influences"])
    qualified=qualify_carrier_skin_v1(conditioning.carrier,conditioning.skeleton,proposal,
        max_simplex_repair_l1=policy["max_simplex_repair_l1"],
        max_total_correction_l1=policy["max_total_correction_l1"],
        negative_tolerance=0.,max_influences=policy["max_influences"])
    skin=mint_canonical_skin_v2(mesh,rig,qualified_skin=qualified,
        skin_code_proposal_hash=code.proposal_lineage_hash,
        skin_codec_architecture_id=code.codec_architecture_id,
        skin_codec_checkpoint_hash=code.codec_checkpoint_hash)
    jmap={v.canonical_joint_id:by_joint[v.source_proposal_joint_id] for v in rig.joints}
    post=torch.zeros(n,j,dtype=torch.double)
    for row in skin.rows:
        i=by_vertex[row.canonical_mesh_vertex_id]
        for jid,w in row.influences:
            post[i,jmap[jid]]=w
    if not torch.equal(post>0,actual[0]>0):
        raise QualificationError("V8_MINT_SKIN_SUPPORT_DRIFT")
    error=float((post-actual[0].double()).abs().max())
    if error>policy["max_canonical_weight_error"]:
        raise QualificationError("V8_MINT_SKIN_WEIGHT_DRIFT")
    return skin,dict(canonical_skin_lineage_hash=skin.skin_lineage_hash,
        actual_decoded_skin_sha256=tensor_sha256_v1(actual),
        canonical_weight_max_abs_error=error,exact_nonzero_support=True,
        simplex_correction=qualified.qualification_report,
        source_skin_truth_qualified=False,product_release_qualified=False),post
