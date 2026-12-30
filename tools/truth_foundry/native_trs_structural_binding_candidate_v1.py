"""Bind independently addressed native structural targets to current model owners.

Candidate-only. A numerical/visual source review, a rights-review hash, or
an internally consistent binding is not a trusted TRAIN receipt. Optional
semantic/mechanical/appearance channels are not silently inferred. The
existing production teacher gate remains in force.
"""
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1,NativeFaceGeometryCandidateV1
from models.rss_vnext.material_record_address_v1 import (
    MaterialRecordPolicyV1,NativeMaterialRecordTargetsV1,native_material_record_targets_v1)
from .native_reference_render_plan_v1 import array_digest_v1
from .native_actor_trs_payload_candidate_v1 import resolve_native_trs_candidate_targets_v1
from .native_trs_record_v1 import verify_native_trs_source_join_v1

SCHEMA="BUSTED.NativeTRSStructuralBindingCandidate.v1"
POLICY="EXACT_ACTOR_SCOPE_NATIVE_TRS_STRUCTURAL_V1"


def _need(ok,why):
    if not ok:raise ValueError("NATIVE_TRS_STRUCTURAL_BINDING_"+why)


def _sha(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def native_record_target_fields_v1(t):
    """Hash exact integer topology targets; no backend-dependent FP reductions."""
    _need(type(t) is NativeMaterialRecordTargetsV1,"RECORD_TARGET_TYPE")
    return dict(policy=dict(cell_origin=list(t.policy.cell_origin),
        cell_spacing=t.policy.cell_spacing,max_vertices=t.policy.max_vertices,
        coordinate_space=t.policy.coordinate_space),
        arrays={k:tensor_sha256_v1(v) for k,v in vars(t).items() if isinstance(v,torch.Tensor)})


def _source_purpose(i):
    fields=("actor_key","family_key","split","manifest_sha256","rights_review_sha256","source_asset_sha256")
    _need(all(k in i for k in fields) and i["split"] in ("TRAIN","VAL","UNSEEN_TEST")
        and all(type(i[k]) is str and bool(i[k]) for k in fields)
        and all(_sha(i[k]) for k in fields[-3:]),"SOURCE_PURPOSE")
    # Pin the original purpose without pretending the referenced review is a
    # current independent license/admission decision.
    return {k:i[k] for k in fields}


def _bound(owner,target):
    return dict(state="BOUND_CANDIDATE",owner=owner,target=target,teacher_admission=False)


@torch.no_grad()
def prepare_native_trs_structural_binding_candidate_v1(raw_candidate,record,payload,*,policy,
        expected_scope_review_sha256,terminal_projection=None):
    _need(type(policy) is MaterialRecordPolicyV1 and policy.coordinate_space=="ANATOMICAL_REFERENCE_V1"
        and _sha(expected_scope_review_sha256),"POLICY")
    policy.validate()
    a,i,z,g=verify_native_trs_source_join_v1(raw_candidate,record,terminal_projection=terminal_projection)
    t,d=resolve_native_trs_candidate_targets_v1(record,payload)
    w=payload["witness"]
    _need(type(w) is NativeFaceGeometryCandidateV1 and d is not None
        and payload["actor_scope"]["review_sha256"]==expected_scope_review_sha256
        and payload["sample_mask"].dtype==torch.bool and bool(payload["sample_mask"].any()),
        "ACTOR_SCOPE_REQUIRED")
    # Existing codec builds targets from the FP32 reference chart. CPU
    # integer record addresses are identical to the GPU owner's addresses.
    ref=t["reference_xyz"].to(w.vertices).detach().cpu()
    faces=w.faces.detach().cpu()
    top=native_material_record_targets_v1(ref,faces,policy=policy)
    _need(torch.equal(top.restore_faces(),faces),"RECORD_ROUNDTRIP")
    if terminal_projection is not None:
        _need(payload["graph"].get("terminal_projection_sha256")==g["terminal_projection_sha256"]
              and payload["graph"].get("original_source_graph")==g["original_source_graph"]
              and payload["graph"].get("structural_only_native_nodes")==g["structural_only_native_nodes"],
              "PROJECTION_PAYLOAD_PIN")
    # Check original-address round trip before issuing any binding.
    v=d["native_vertex_rows"];f=d["native_face_ids"]
    _need(np.array_equal(v[d["faces"]],z["faces"][f])
        and np.array_equal(d["node_ids"],z["node_ids"])
        and np.array_equal(d["parents"],z["parents"]),"ADDRESS_ROUNDTRIP")
    common=dict(witness_sha256=w.receipt_sha256(),actor_domain_sha256=d["domain_sha256"],
        actor_sample_binding_sha256=payload["actor_scope"]["sample_binding_sha256"])
    ch={}
    ch["tessa_record"]=_bound("MaterialDomainV1.native_record_targets_v1",
        native_record_target_fields_v1(top))
    ch["axis_native_graph"]=_bound("native_material_trs_diagnostic_objective_v1",
        dict(node_ids_sha256=array_digest_v1(z["node_ids"]),parents_sha256=array_digest_v1(z["parents"]),
             action_count=len(record.parents),semantic_frame_qualified=False,legal_dof_qualified=False))
    ch["mira_native_skin"]=_bound("native_material_skin_loss_v1 / _native_material_fsq_fit_v1",
        dict(skin_sha256=tensor_sha256_v1(payload["skin"]),faces_sha256=tensor_sha256_v1(w.faces),
            bind_xyz_sha256=tensor_sha256_v1(w.vertices),component_ids_sha256=tensor_sha256_v1(w.face_component_ids),
            surface_measure="NATIVE_BIND_TRIANGLE_P1_VERTEX_MASS_V1"))
    ch["affine_bind"]=_bound("native_bind_relation_terms_v1",
        dict(bind_xyz_sha256=tensor_sha256_v1(t["bind_xyz"]),
            bind_parameters_sha256=tensor_sha256_v1(t["bind_parameters"])))
    ch["native_reference_trs"]=_bound("native_reference_trs_terms_v1",
        dict(reference_state_id=record.reference_state_id,
            arrays={k:tensor_sha256_v1(t["reference_pose"][k]) for k in
                ("translation","rotation6d","logscale","output_origin_offset","reference_xyz")}))
    ch["native_authored_pose"]=_bound("native_trs_authored_pose_loss_v1",
        dict(state_ids=list(record.motion_state_ids),reference_state_id=record.reference_state_id,
            source_bank_arrays={k:record.array_hashes[k] for k in ("translation","rotation6d","logscale","posed_xyz")},
            native_vertex_rows_sha256=array_digest_v1(v),sample_mask_sha256=tensor_sha256_v1(payload["sample_mask"])))
    identity=dict(schema=SCHEMA,policy=POLICY,source_candidate_sha256=record.source_candidate_sha256,
        binder_sha256=record.candidate_sha256,source_purpose=_source_purpose(i),
        scope_review_sha256=expected_scope_review_sha256,**common,channels=ch,
        withheld_channels=["axis_semantic_frame","axis_body_role","legal_dof","control_relation",
            "indexed_socket","indexed_open_pin","slr","native_material_appearance","pixel_footprint_visibility"],
        training_admission=False,teacher_admission=False)
    if terminal_projection is not None:
        identity["terminal_source_projection"]=dict(projection_sha256=g["terminal_projection_sha256"],
            original_source_graph_sha256=digest_json(g["original_source_graph"]),
            structural_only_native_nodes=g["structural_only_native_nodes"],
            action_graph_scope="DEFORMATION_VIEW_ONLY",
            full_source_graph_preserved=True,teacher_admission=False)
    # No full source target bank copy: motion rows are streamed by the
    # existing record owner with the same pinned actor vertex address map.
    return dict(identity=identity,binding_sha256=digest_json(identity),reference_targets=t,
        actor_domain=d,record_targets=top,teacher_admission=False)


def verify_native_trs_structural_binding_candidate_v1(raw_candidate,record,payload,*,policy,
        identity,expected_binding_sha256,terminal_projection=None):
    _need(type(identity) is dict and identity.get("schema")==SCHEMA
        and identity.get("teacher_admission") is False and identity.get("training_admission") is False
        and _sha(expected_binding_sha256) and digest_json(identity)==expected_binding_sha256,
        "EXTERNAL_PIN")
    actual=prepare_native_trs_structural_binding_candidate_v1(raw_candidate,record,payload,
        policy=policy,expected_scope_review_sha256=identity.get("scope_review_sha256"),terminal_projection=terminal_projection)
    _need(actual["identity"]==identity and actual["binding_sha256"]==expected_binding_sha256,"REPLAY_DRIFT")
    return actual
