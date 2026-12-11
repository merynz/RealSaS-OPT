"""Explicit visual-review SLR role transport on compact native actor addresses.

Carrier identity is not a physical role or removable instance. Separate
reviewed role decisions are mandatory; unreviewed groups remain unknown.
Candidate-only; no source, production teacher or training admission.
"""
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.busted_humanoid_taxonomy_v2 import SLR_ROLES_V8
from .native_reference_render_plan_v1 import array_digest_v1
from .native_carrier_review_v1 import compile_native_carrier_review_candidate_v1
from .native_trs_structural_binding_candidate_v1 import verify_native_trs_structural_binding_candidate_v1

SCHEMA="BUSTED.NativeTRSSLRRoleBindingCandidate.v1"
REVIEW_SCHEMA="BUSTED.NativeSLRRoleVisualReviewCandidate.v1"


def _need(ok,why):
    if not ok: raise ValueError("NATIVE_TRS_SLR_"+why)


def transport_reviewed_slr_roles_v1(carrier,role_review,actor_face_ids,*,expected_review_sha256):
    """Only explicit reviewed visual-role decisions; never infer from names."""
    n=carrier["namespace"]
    groups=n["groups"]
    l=carrier["face_layer_ids"]
    _need(type(role_review) is dict and set(role_review)=={"schema","carrier_review_sha256",
        "source_candidate_sha256","binder_sha256","role_names","decisions","teacher_admission"}
        and role_review["schema"]==REVIEW_SCHEMA
        and role_review["teacher_admission"] is False
        and digest_json(role_review)==expected_review_sha256
        and role_review["carrier_review_sha256"]==n["review_sha256"]
        and role_review["source_candidate_sha256"]==n["source_candidate_sha256"]
        and role_review["binder_sha256"]==n["binder_sha256"]
        and tuple(role_review["role_names"])==SLR_ROLES_V8,"ROLE_REVIEW_PIN")
    decisions=role_review["decisions"]
    _need(type(decisions) is dict and set(decisions)<=set(groups),"ROLE_REVIEW_GROUP")
    mapping=np.full(len(groups),-1,np.int64)
    for group,row in decisions.items():
        _need(type(row) is dict and set(row)=={"role","reason"}
            and row["role"] in SLR_ROLES_V8 and type(row["reason"]) is str
            and bool(row["reason"].strip()),"ROLE_REVIEW_DECISION")
        mapping[groups.index(group)]=SLR_ROLES_V8.index(row["role"])
    f=np.asarray(actor_face_ids)
    _need(l.dtype==np.int64 and l.ndim==1 and np.all((l>=-1)&(l<len(groups)))
        and f.dtype==np.int64 and f.ndim==1 and len(f)>0
        and np.all((f>=0)&(f<len(l))) and np.all(np.diff(f)>0),"FACE_ADDRESS")
    roles=np.full(len(f),-1,np.int64)
    selected=l[f];known=selected>=0
    roles[known]=mapping[selected[known]]
    return roles


@torch.no_grad()
def prepare_native_trs_slr_role_binding_candidate_v1(raw_candidate,record,payload,*,policy,
        structural_identity,expected_structural_binding_sha256,carrier_review,
        expected_carrier_review_sha256,role_review,expected_role_review_sha256):
    structural=verify_native_trs_structural_binding_candidate_v1(raw_candidate,record,payload,
        policy=policy,identity=structural_identity,expected_binding_sha256=expected_structural_binding_sha256)
    _need(carrier_review.get("binder_sha256")==record.candidate_sha256,"BINDER_PIN")
    carrier=compile_native_carrier_review_candidate_v1(raw_candidate,review=carrier_review,
        expected_review_sha256=expected_carrier_review_sha256)
    w=payload["witness"];d=structural["actor_domain"]
    role=transport_reviewed_slr_roles_v1(carrier,role_review,d["native_face_ids"],
        expected_review_sha256=expected_role_review_sha256)
    _need(len(role)==len(w.faces),"FACE_ADDRESS")
    # Role evidence is attached to exact source faces. Neither connectivity
    # nor same carrier/role implies a positive/negative removable instance.
    instance=np.full(len(role),-1,np.int64)
    pairs=np.empty((0,2),np.int64)
    known=role>=0
    identity=dict(schema=SCHEMA,structural_binding_sha256=expected_structural_binding_sha256,
        source_candidate_sha256=record.source_candidate_sha256,binder_sha256=record.candidate_sha256,
        actor_domain_sha256=d["domain_sha256"],witness_sha256=w.receipt_sha256(),
        carrier_review_sha256=expected_carrier_review_sha256,role_review_sha256=expected_role_review_sha256,
        carrier_namespace_sha256=carrier["namespace_sha256"],role_names=list(SLR_ROLES_V8),
        native_face_ids_sha256=array_digest_v1(d["native_face_ids"]),
        role_ids_sha256=array_digest_v1(role),role_known_sha256=array_digest_v1(known),
        instance_ids_sha256=array_digest_v1(instance),reviewed_pairs_sha256=array_digest_v1(pairs),
        role_counts={name:int((role==i).sum()) for i,name in enumerate(SLR_ROLES_V8)},
        role_known_count=int(known.sum()),role_unknown_count=int((~known).sum()),
        role_state="BOUND_CANDIDATE" if known.any() else "WITHHELD_UNKNOWN",
        instance_state="WITHHELD_NO_INDEPENDENT_REMOVAL_EVIDENCE",
        source_purpose=structural_identity["source_purpose"],teacher_admission=False,training_admission=False)
    return dict(identity=identity,binding_sha256=digest_json(identity),role_ids=role,
        role_known=known,instance_ids=instance,reviewed_pairs=pairs,teacher_admission=False)


def verify_native_trs_slr_role_binding_candidate_v1(*args,identity,expected_binding_sha256,**kwargs):
    _need(type(identity) is dict and identity.get("schema")==SCHEMA
        and identity.get("teacher_admission") is False and identity.get("training_admission") is False
        and digest_json(identity)==expected_binding_sha256,"BINDING_PIN")
    actual=prepare_native_trs_slr_role_binding_candidate_v1(*args,**kwargs)
    _need(actual["identity"]==identity and actual["binding_sha256"]==expected_binding_sha256,"BINDING_REPLAY")
    return actual
