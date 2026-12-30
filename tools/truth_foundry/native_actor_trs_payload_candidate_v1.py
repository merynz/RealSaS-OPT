"""Exact compact actor address bridge to the native TRS candidate owners.

This never mints a second source record. The full F00/TRS stays immutable.
Only a complete explicitly reviewed scope can activate a compact witness;
all action rows survive, including unsupported actions.
"""
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceGeometryCandidateV1
from .native_reference_render_plan_v1 import array_digest_v1
from .native_actor_scope_candidate_v1 import replay_native_actor_scope_review_v1
from .native_actor_topology_domain_candidate_v1 import (
    prepare_native_actor_topology_domain_candidate_v1,
    replay_native_actor_topology_domain_candidate_v1,
)
from .native_trs_record_v1 import NativeTRSRecordV1


def _need(ok,why):
    if not ok: raise ValueError("NATIVE_ACTOR_TRS_"+why)


def _samples(domain,sf,bary,mask):
    n=len(domain["source_to_actor_face"])
    _need(sf.dtype==np.int64 and sf.ndim==1 and len(sf)>0
        and np.all((sf>=0)&(sf<n)) and bary.dtype==np.float32
        and bary.shape==(len(sf),3) and np.isfinite(bary).all()
        and np.all(bary>=-1e-7) and np.all(bary<=1+1e-7)
        and np.allclose(bary.sum(1),1.,atol=1e-6,rtol=0)
        and mask.dtype==np.bool_ and mask.shape==sf.shape,"SOURCE_SAMPLE_DOMAIN")
    local=domain["source_to_actor_face"][sf]
    rows=np.flatnonzero(local>=0)
    _need(len(rows)>0 and mask[rows].any(),"ACTOR_SAMPLE_HOLD")
    pin=digest_json(dict(schema="BUSTED.NativeActorSampleBindingCandidate.v1",
        domain_sha256=domain["domain_sha256"],source_face_ids_sha256=array_digest_v1(sf),
        source_barycentric_sha256=array_digest_v1(bary),source_mask_sha256=array_digest_v1(mask),
        source_sample_rows_sha256=array_digest_v1(rows),teacher_admission=False))
    return rows,local[rows],bary[rows],mask[rows],pin


def _slice_reference(t,domain,device):
    vi=torch.as_tensor(domain["native_vertex_rows"],device=device,dtype=torch.long)
    out=dict(t)
    for k in ("bind_xyz","reference_xyz","skin"):
        out[k]=t[k][vi]
    out["faces"]=torch.as_tensor(domain["faces"],device=device,dtype=torch.long)
    out["reference_pose"]={**t["reference_pose"],"reference_xyz":out["reference_xyz"]}
    return out


def resolve_native_trs_candidate_targets_v1(record,payload):
    """Replay the address mapping against the *full* pinned record on every use.

    Full-source legacy payloads remain unchanged. A compact witness without
    its external scope pin and reversible sample map is rejected.
    """
    _need(type(record) is NativeTRSRecordV1 and type(payload) is dict
        and payload.get("teacher_admission") is False
        and payload.get("binder_sha256")==record.candidate_sha256
        and payload.get("source_candidate_sha256")==record.source_candidate_sha256,"PAYLOAD_PIN")
    w=payload["witness"]
    t=record.reference_targets(device=w.vertices.device)
    scoped=payload.get("actor_scope")
    if scoped is None:
        _need(getattr(w,"actor_domain_sha256",None) is None,"UNBOUND_SCOPE")
        return t,None
    _need(type(w) is NativeFaceGeometryCandidateV1 and type(scoped) is dict
        and set(scoped)=={"review","review_sha256","domain_sha256","source_sample_face_ids",
                         "source_sample_barycentric","source_sample_mask","source_sample_rows",
                         "sample_binding_sha256"},"SCOPE_FIELDS")
    z=record.arrays
    scope=replay_native_actor_scope_review_v1(z["faces"],len(z["bind_vertices"]),
        source_candidate_sha256=record.source_candidate_sha256,review=scoped["review"],
        expected_review_sha256=scoped["review_sha256"])
    domain=replay_native_actor_topology_domain_candidate_v1(record,scope)
    _need(domain["domain_sha256"]==scoped["domain_sha256"]==w.actor_domain_sha256,"SCOPE_PIN")
    rows,ids,bary,mask,pin=_samples(domain,*(np.asarray(scoped[k]) for k in
        ("source_sample_face_ids","source_sample_barycentric","source_sample_mask")))
    _need(np.array_equal(rows,scoped["source_sample_rows"]) and pin==scoped["sample_binding_sha256"],
        "SAMPLE_BINDING_PIN")
    t=_slice_reference(t,domain,w.vertices.device)
    same=lambda v,a: torch.equal(v,torch.as_tensor(a,device=v.device,dtype=v.dtype))
    _need(w.source_asset_sha256==record.source_asset_sha256
        and w.source_candidate_sha256==record.source_candidate_sha256
        and torch.equal(w.vertices,t["bind_xyz"].to(w.vertices))
        and torch.equal(w.faces,t["faces"]) and torch.equal(payload["skin"],t["skin"].to(payload["skin"]))
        and same(w.face_component_ids,domain["face_component_ids"])
        and same(w.sample_face_ids,ids) and same(w.sample_barycentric,bary)
        and payload["sample_mask"].dtype==torch.bool and same(payload["sample_mask"],mask)
        and tuple(payload["graph"]["axis_nodes"])==record.node_ids
        and tuple(payload["graph"]["axis_parents"])==record.parents,"SCOPED_ADDRESS_DRIFT")
    w.replay_geometry_v1()
    return t,domain


def prepare_native_actor_trs_payload_candidate_v1(raw_candidate,record,full_payload,*,review,expected_review_sha256,terminal_projection=None):
    """Use the real F00+TRS scope owner, then build the compact geometry witness."""
    import copy
    t,foreign=resolve_native_trs_candidate_targets_v1(record,full_payload)
    w=full_payload["witness"]
    _need(foreign is None and type(w) is NativeFaceGeometryCandidateV1
        and w.source_asset_sha256==record.source_asset_sha256
        and w.source_candidate_sha256==record.source_candidate_sha256
        and torch.equal(w.faces,t["faces"]) and torch.equal(w.vertices,t["bind_xyz"].to(w.vertices))
        and torch.equal(full_payload["skin"],t["skin"].to(full_payload["skin"]))
        and full_payload["sample_mask"].dtype==torch.bool,"FULL_SOURCE_REQUIRED")
    w.replay_geometry_v1()
    domain=prepare_native_actor_topology_domain_candidate_v1(raw_candidate,record,review=review,
        expected_review_sha256=expected_review_sha256,terminal_projection=terminal_projection)
    sf,bary,mask=(x.detach().cpu().numpy().copy() for x in
        (w.sample_face_ids,w.sample_barycentric,full_payload["sample_mask"]))
    rows,ids,b,m,pin=_samples(domain,sf,bary,mask)
    d=w.vertices.device; ts=_slice_reference(t,domain,d)
    cv=NativeFaceGeometryCandidateV1(ts["bind_xyz"].to(w.vertices),ts["faces"],
        torch.as_tensor(domain["face_component_ids"],device=d,dtype=torch.long),
        torch.as_tensor(ids,device=d,dtype=torch.long),torch.as_tensor(b,device=d,dtype=w.vertices.dtype),
        record.source_asset_sha256,record.source_candidate_sha256,domain["domain_sha256"])
    # The original record remains the authority; no compact NativeTRSRecordV1
    # with a misleading F00 identity and no qualified layer witness.
    payload=dict(witness=cv,skin=ts["skin"].to(full_payload["skin"]),reference=ts,
        graph=full_payload["graph"],sample_mask=torch.as_tensor(m,device=d,dtype=torch.bool),
        binder_sha256=record.candidate_sha256,source_candidate_sha256=record.source_candidate_sha256,
        actor_scope=dict(review=copy.deepcopy(review),review_sha256=expected_review_sha256,
            domain_sha256=domain["domain_sha256"],source_sample_face_ids=sf,
            source_sample_barycentric=bary,source_sample_mask=mask,source_sample_rows=rows,
            sample_binding_sha256=pin),teacher_admission=False)
    resolve_native_trs_candidate_targets_v1(record,payload)
    return payload
