"""Positive-only native role binding; no invented anatomical FRAME or legal DOF.

Consumes previously reviewed source-role subset and its exact binder frame
evidence. A global anatomical calibration is not a per-action semantic basis.
This is diagnostic transport, not production role qualification or admission.
"""
import numpy as np
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.busted_humanoid_taxonomy_v2 import ROLE_NAMES_V2
from models.rss_vnext.material_canonical_frame_v1 import CanonicalProfileV1
from .native_reference_render_plan_v1 import array_digest_v1
from .native_trs_record_v1 import verify_native_trs_source_join_v1
from .native_reference_role_program_v1 import derive_reviewed_axis_role_subset_v8

SCHEMA="BUSTED.NativeAxisPositiveRoleBindingCandidate.v1"


def _need(ok,why):
    if not ok:raise ValueError("NATIVE_AXIS_POSITIVE_ROLE_"+why)


def _role_calibration_parent_v1(bi,frame,evidence):
    """Global presentation gauge transport does not redefine anatomical roles.

    Replay the pinned original anatomical evidence; the new frame is not
    itself A19 calibration. Only the explicit orientation migration is accepted.
    """
    if frame.get("schema")!="BUSTED.NativeTRSGlobalOrientationTransportEvidence.v1":
        _need(set(evidence)=={"binder_identity","role_nodes","role_subset","frame_evidence"},
              "EVIDENCE_FIELDS")
        return frame
    _need(set(evidence)=={"binder_identity","role_nodes","role_subset","frame_evidence",
        "prior_binder_identity","prior_frame_evidence","orientation_review"},"EVIDENCE_FIELDS")
    from .native_trs_global_orientation_candidate_v1 import REVIEW_SCHEMA,reviewed_orientation_basis_v1
    old=evidence["prior_binder_identity"];original=evidence["prior_frame_evidence"]
    review=evidence["orientation_review"]
    _need(type(old) is dict and type(original) is dict and type(review) is dict
        and digest_json(old)==frame.get("prior_binder_sha256")
        and digest_json(original)==old.get("frame_review_sha256")==frame.get("prior_frame_review_sha256")
        and digest_json(review)==frame.get("orientation_review_sha256")
        and review.get("schema")==REVIEW_SCHEMA
        and review.get("teacher_admission") is False
        and review.get("previous_binder_sha256")==digest_json(old)
        and review.get("source_candidate_sha256")==bi.get("source_candidate_sha256")
        and review.get("reference_state_id")==bi.get("reference_state_id","default")
        and frame.get("nonroot_local_trs_unchanged") is True
        and frame.get("source_geometry_changed") is False
        and frame.get("reference_pose_changed") is False
        and frame.get("source_evaluator_reexecuted") is False
        and frame.get("training_admission") is False,"ORIENTATION_PARENT_PIN")
    # Only the exact mutable fields of the actual transport may differ.
    mutable={"frame_rotation","frame_review_sha256","arrays","max_fp64_error","max_fp32_error"}
    _need({k:v for k,v in bi.items() if k not in mutable}==
          {k:v for k,v in old.items() if k not in mutable},"ORIENTATION_SOURCE_DRIFT")
    changed={"translation","rotation6d","posed_xyz","reference_xyz","output_origin_offset","replay_error"}
    immutable={k:v for k,v in old["arrays"].items() if k not in changed}
    _need(immutable==frame.get("unchanged_array_sha256")
        and immutable=={k:v for k,v in bi["arrays"].items() if k not in changed},
        "ORIENTATION_ARRAY_DRIFT")
    B=reviewed_orientation_basis_v1(review["source_up"],review["source_front"])
    _need(np.allclose(B,bi["frame_rotation"],atol=1e-10,rtol=0)
        and np.allclose(B,frame["new_source_basis"],atol=1e-10,rtol=0)
        and np.allclose(B.T@np.asarray(old["frame_rotation"]),frame["chart_rotation"],atol=1e-10,rtol=0),
        "ORIENTATION_ROTATION_DRIFT")
    return original


def prepare_native_axis_positive_role_candidate_v1(raw_candidate,record,*,structural_binding,
        expected_structural_binding_sha256,evidence):
    a,i,z,g=verify_native_trs_source_join_v1(raw_candidate,record)
    _need(type(structural_binding) is dict and structural_binding.get("schema")=="BUSTED.NativeTRSStructuralBindingCandidate.v1"
        and digest_json(structural_binding)==expected_structural_binding_sha256
        and structural_binding.get("binder_sha256")==record.candidate_sha256
        and structural_binding.get("source_candidate_sha256")==record.source_candidate_sha256
        and structural_binding.get("teacher_admission") is False
        and structural_binding.get("training_admission") is False,"STRUCTURAL_PIN")
    _need(type(evidence) is dict and {"binder_identity","role_nodes","role_subset","frame_evidence"}<=set(evidence),
        "EVIDENCE_FIELDS")
    bi=evidence["binder_identity"];frame=evidence["frame_evidence"];sub=evidence["role_subset"]
    _need(type(bi) is dict and digest_json(bi)==record.candidate_sha256
        and bi.get("arrays")==dict(record.array_hashes)
        and type(frame) is dict and digest_json(frame)==bi.get("frame_review_sha256")
        and frame.get("teacher_admission") is False
        and type(sub) is dict,"BINDER_FRAME_PIN")
    calibration=_role_calibration_parent_v1(bi,frame,evidence)
    _need(calibration.get("teacher_admission") is False
        and calibration.get("profile_sha256")==CanonicalProfileV1.provisional_a().sha256(),"CALIBRATION_PIN")
    scene=dict(node_ids=list(range(len(a["parent_ids"]))),
        parent_ids=a["parent_ids"].tolist(),palette_node_ids=a["palette_node_ids"].tolist())
    derived=derive_reviewed_axis_role_subset_v8(scene,evidence["role_nodes"],sub.get("calibration_only_review") or None)
    _need(derived==sub and derived["axis_role_nodes"]==calibration.get("axis_role_nodes"),"REVIEWED_SUBSET_DRIFT")
    order={n:k for k,n in enumerate(record.node_ids)}
    ids=np.full(len(order),-1,np.int64)
    for role,n in enumerate(derived["axis_role_nodes"]):
        if n is not None:
            _need(n in order and ids[order[n]]==-1,"ROLE_ADDRESS")
            ids[order[n]]=role
    known=ids>=0
    # All unreviewed per-action FRAME values are genuinely absent.
    frames=np.zeros((len(ids),6),np.float32)
    frame_known=np.zeros(len(ids),np.bool_)
    ident=dict(schema=SCHEMA,binder_sha256=record.candidate_sha256,
        source_candidate_sha256=record.source_candidate_sha256,
        structural_binding_sha256=expected_structural_binding_sha256,
        axis_role_names=list(ROLE_NAMES_V2),frame_evidence_sha256=digest_json(frame),
        role_subset_sha256=digest_json(derived),reference_state_id=record.reference_state_id,
        role_ids_sha256=array_digest_v1(ids),role_known_sha256=array_digest_v1(known),
        frame_payload_sha256=array_digest_v1(frames),frame_known_sha256=array_digest_v1(frame_known),
        positive_role_count=int(known.sum()),role_policy="POSITIVE_ONLY_UNKNOWN_MINUS_ONE",
        frame_policy="UNOBSERVED_PER_ACTION_FRAME_ZERO_PAYLOAD_MASKED",
        semantic_frame_qualified=False,legal_dof_qualified=False,teacher_admission=False)
    if calibration is not frame:
        ident["original_calibration_sha256"]=digest_json(calibration)
        ident["orientation_review_sha256"]=frame["orientation_review_sha256"]
    return dict(identity=ident,binding_sha256=digest_json(ident),role_ids=ids,role_known=known,
        frame_6d=frames,frame_known=frame_known,teacher_admission=False)


def verify_native_axis_positive_role_candidate_v1(raw_candidate,record,*,structural_binding,
        expected_structural_binding_sha256,evidence,identity,expected_binding_sha256):
    _need(type(identity) is dict and identity.get("schema")==SCHEMA
        and identity.get("teacher_admission") is False
        and digest_json(identity)==expected_binding_sha256,"EXTERNAL_PIN")
    out=prepare_native_axis_positive_role_candidate_v1(raw_candidate,record,
        structural_binding=structural_binding,expected_structural_binding_sha256=expected_structural_binding_sha256,
        evidence=evidence)
    _need(out["identity"]==identity and out["binding_sha256"]==expected_binding_sha256,"REPLAY_DRIFT")
    return out
