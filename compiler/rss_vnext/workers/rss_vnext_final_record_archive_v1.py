"""Final V8 record edit archive, distinct from the free-record bootstrap ABI.

Replays the existing edit transaction, pinned ADD pointer, AXIS joint/frame
addresses and rigid FK/LBS on CPU. This is numerical candidate evidence, not
independent neural generation, FSQ re-decode, image fit or canonical admission.
Exact tensor byte transport preserves BF16 and native indexed identity.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict, fields, replace
from collections.abc import Mapping
import math
import numpy as np
import torch

from models.axis.rig_program_model_v6 import AXISSequenceV6, RigTokenKindV6
from models.rss_vnext.attachment_face_correspondence_v1 import axis_sequence_digest_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1, tensor_pin_v1
from models.rss_vnext.material_record_codec_v1 import OpenMaterialRecordsV1, RealizedMaterialRecordsV1
from models.rss_vnext.material_record_edit_v1 import (
    MaterialEditPlanV1, MaterialSplitV1, prepare_material_edit_v1, apply_material_add_faces_v1,
)
from models.rss_vnext.material_observation_anatomical_frame_v1 import ObservationAnatomicalFrameV1
from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1
from models.rss_vnext.material_bind_relation_v1 import basis6d_v1
from models.rss_vnext.humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1
from models.rss_vnext.material_corner_fans_v1 import material_corner_fans_v1
from .rss_vnext_material_record_release_v1 import RecordPointerCheckpointBindingV1
from .rss_vnext_material_record_replay_v1 import record_pointer_state_sha256_v1

ABI = "EXPLICIT_MATERIAL_FINAL_RECORD_EDIT_V1"
SCHEMA = "RSSvNext.FinalRecordEditArchive.v1"
FINAL_SCHEMA = "RSSvNext.SingleReferenceRecordEditCandidate.v1"
PREFIX = "tessa_final_record_"
SURFACE_FIELDS = (
    "reference_bank_xyz","reference_bank_features","record_features","record_offsets",
    "vertex_lineage","face_lineage","original_corner_ids","faces","reference_xyz",
    "bind_xyz","bind_joint_xyz","bind_joint_basis","reference_joint_xyz","reference_basis",
    "skin","mira_context","mira_joint_hidden","mira_normals",
    "reference_replay_xyz","reference_skin_matrices","observation_xyz","observation_matrices",
)
PROPOSAL_FIELDS = ("coords","features","vertices","faces","grid_to_a","mesh_to_a")
SEQ_FIELDS = tuple(f.name for f in fields(AXISSequenceV6))
FIELDS = frozenset(SURFACE_FIELDS + (
    "edit_delta","frame_center","frame_log_scale","axis_grid_center",
    "opened_count_logits","opened_xyz","opened_features","opened_record_features",
) + tuple("proposal_"+k for k in PROPOSAL_FIELDS) + tuple("axis_"+k for k in SEQ_FIELDS))
APPEARANCE_FIELDS = frozenset(("appearance_vertex_logits","appearance_lattice_logits",
    "appearance_opacity_logits","slr_face_role_logits","slr_face_instance_embedding",
    "graphics_region_membership_logits","graphics_region_relation_logits","graphics_region_relation_valid",
    "appearance_vertex_h_supported","appearance_lattice_h_supported"))

CONTROL_FIELDS=frozenset(("control_event_indices","control_parent_indices","bind_control_xyz",
    "reference_control_xyz","reference_control_rotation"))

POST_ADD_FIELDS=frozenset(("post_add_delta",))
TRANSACTION_FIELDS=frozenset(("transaction_delta",))
RETIREMENT_FIELDS=frozenset(("ledger_features","ledger_vertex_lineage","live_vertex_ids"))


def _field_domain(keys):
    keys=set(keys)
    if POST_ADD_FIELDS<=keys and TRANSACTION_FIELDS<=keys:return False
    if POST_ADD_FIELDS<=keys:keys-=POST_ADD_FIELDS
    if RETIREMENT_FIELDS<=keys:
        if not TRANSACTION_FIELDS<=keys:return False
        keys-=RETIREMENT_FIELDS
    if TRANSACTION_FIELDS<=keys:keys-=TRANSACTION_FIELDS
    return keys in (FIELDS,FIELDS|APPEARANCE_FIELDS,FIELDS|CONTROL_FIELDS,
                         FIELDS|APPEARANCE_FIELDS|CONTROL_FIELDS)

DTYPES = {str(t):t for t in (torch.float16,torch.bfloat16,torch.float32,torch.float64,torch.long,torch.bool)}


@dataclass(frozen=True)
class FinalRecordReplayBudgetV1:
    max_bytes: int
    max_vertices: int
    max_faces: int
    max_joints: int
    max_vertex_joint_pairs: int
    max_candidate_slots: int
    max_candidate_faces: int
    max_steps_per_owner: int
    max_actions: int
    max_trace_nodes: int
    record_capacity: int
    reference_cycle: float
    rigid_local_offset: float
    numeric_tolerance: float = 2e-5
    chunk: int = 512

    def validate(self):
        for k,v in asdict(self).items():
            if k in ("reference_cycle","rigid_local_offset","numeric_tolerance"):
                if type(v) not in (int,float) or not math.isfinite(v) or v<0:
                    raise ValueError("FINAL_RECORD_REPLAY_LIMIT")
            elif type(v) is not int or v<1:
                raise ValueError("FINAL_RECORD_REPLAY_BUDGET")
        if not 0<self.numeric_tolerance<=1e-4 or self.chunk>1024:
            raise ValueError("FINAL_RECORD_REPLAY_NUMERIC_POLICY")


def _sha(v):
    return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)


def _require_close(a,b,tolerance,reason):
    if a.shape!=b.shape or not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError(reason)
    if a.numel() and not bool((a.double()-b.double()).abs().max()<=tolerance):
        raise ValueError(reason)


def _exact(a,b,reason):
    if a.dtype!=b.dtype or a.shape!=b.shape or not torch.equal(a,b):
        raise ValueError(reason)


def _domain(x,shape):
    if x.shape!=shape or not x.is_floating_point() or not bool(torch.isfinite(x).all()):
        raise ValueError("FINAL_RECORD_TENSOR_DOMAIN")


def _proper(r,tol):
    d=r.double()
    if (not bool(torch.isfinite(d).all())
            or not torch.allclose(d.transpose(-1,-2)@d,torch.eye(3,dtype=torch.double).expand_as(d),atol=tol,rtol=0)
            or bool((torch.linalg.det(d)<=0).any())):
        raise ValueError("FINAL_RECORD_RIGID_FRAME_HOLD")


def validate_final_control_relation_v1(t,receipt,seq,adapter,axis_config,tol):
    """Verify event identity, parent order and reference frame convention.

    Learned bind deltas/rotations are transported predictions, not independently
    decoded head outputs or qualified attachment/contact truth.
    """
    ix=torch.where(seq.attention_mask[0].bool()&
                   (seq.kind_ids[0]==int(RigTokenKindV6.CONTROL)))[0]
    count=len(ix)
    if not CONTROL_FIELDS<=set(t):
        if count or "control_relation_sha256" in receipt:
            raise ValueError("FINAL_RECORD_CONTROL_RELATION_REQUIRED")
        return 0
    if receipt.get("control_relation_sha256")!={k:tensor_pin_v1(t[k]) for k in CONTROL_FIELDS}:
        raise ValueError("FINAL_RECORD_CONTROL_RELATION_PIN_DRIFT")
    _exact(t["control_event_indices"],ix,"FINAL_RECORD_CONTROL_EVENT_DRIFT")
    parents=seq.pointer_a[0,ix]
    _exact(t["control_parent_indices"],parents,"FINAL_RECORD_CONTROL_PARENT_DRIFT")
    if any(p< -1 or p>=i for i,p in enumerate(parents.tolist())):
        raise ValueError("FINAL_RECORD_CONTROL_PARENT_DOMAIN")
    for name,shape in (("bind_control_xyz",(count,3)),("reference_control_xyz",(count,3)),
                       ("reference_control_rotation",(count,3,3))):
        _domain(t[name],shape)
    _proper(t["reference_control_rotation"],tol)
    from models.rss_vnext.material_canonical_frame_v1 import canonical_axis_unbins_v1
    ref=canonical_axis_unbins_v1(seq.coord_indices[0,ix],adapter,coord_min=axis_config.coord_min,
        coord_max=axis_config.coord_max,coord_bins=axis_config.coord_bins).float()
    _require_close(ref,t["reference_control_xyz"],tol,"FINAL_RECORD_CONTROL_REFERENCE_DRIFT")
    return count


def _pose(m,x,skin,parents,tol,chunk):
    j=len(parents)
    _domain(m,(j,4,4))
    if not torch.equal(m[:,3],m.new_tensor([0,0,0,1]).expand(j,4)):
        raise ValueError("FINAL_RECORD_AFFINE_ROW_HOLD")
    _proper(m[:,:3,:3],tol)
    # Separate CPU numeric LBS contraction, bounded by chunk*J, no V*J*4*4.
    r=m[:,:3,:3].double(); t=m[:,:3,3].double()
    out=[]
    for p,w in zip(x.double().split(chunk),skin.double().split(chunk)):
        a=torch.einsum("vj,jkl->vkl",w,r)
        out.append((a@p[...,None]).squeeze(-1)+w@t)
    return torch.cat(out)


def _plan(raw):
    if not isinstance(raw,Mapping) or set(raw)!={"splits","delete_faces","add_records"}:
        raise ValueError("FINAL_RECORD_PLAN_FIELDS")
    return MaterialEditPlanV1(tuple(MaterialSplitV1(s["vertex"],tuple(map(tuple,s["corners"])))
        for s in raw["splits"]),tuple(raw["delete_faces"]),tuple(raw["add_records"]))


def _trace(receipt,budget):
    trace=receipt["decision_trace"]; actions=receipt["actions"]
    if (not isinstance(trace,(list,tuple)) or not 1<=len(trace)<=budget.max_actions
            or not isinstance(actions,(list,tuple)) or len(actions)>budget.max_actions
            or type(receipt["realization_count"]) is not int
            or not 1<=receipt["realization_count"]<=budget.max_trace_nodes):
        raise ValueError("FINAL_RECORD_TRACE_BUDGET")
    chosen=[]; stopped=False; realized=1
    continuation=receipt["search_budget"].get("continue_after_add",False)
    if type(continuation) is not bool:
        raise ValueError("FINAL_RECORD_TRACE_ACTION_DOMAIN")
    from models.rss_vnext.material_edit_transaction_v8 import CANDIDATE_REJECTION_CODES_V8
    typed_rejection=any("rejected_candidates" in row for row in trace)
    if typed_rejection and receipt.get("edit_transaction_policy") is None:
        raise ValueError("FINAL_RECORD_TRACE_REJECTION_POLICY")
    for depth,row in enumerate(trace):
        c,l,i=row["choices"],row["logits"],row["selected_index"]
        rejected=row.get("rejected_candidates",[])
        if (typed_rejection and "rejected_candidates" not in row
                or not isinstance(rejected,(list,tuple))
                or len(rejected)>budget.max_trace_nodes
                or any(not isinstance(r,dict) or set(r)!={"choice","reason"}
                       or not isinstance(r["choice"],dict)
                       or set(r["choice"])!={"kind","plan","add_faces","edit_vertices"}
                       or r["choice"]["kind"] not in ("ADD","EDIT","DELETE","SPLIT")
                       or r["reason"] not in CANDIDATE_REJECTION_CODES_V8 for r in rejected)):
            raise ValueError("FINAL_RECORD_TRACE_REJECTION_DOMAIN")
        # Rejected alternatives are producer evidence, not replayed proof.
        if any(digest_json(r["choice"]) in {digest_json(x) for x in c} for r in rejected):
            raise ValueError("FINAL_RECORD_TRACE_REJECTION_OVERLAP")
        if (stopped or row["depth"]!=depth or not 1<=len(c)<=budget.max_trace_nodes
                or len(c)!=len(l) or c[0]!={"kind":"KEEP"} or type(i) is not int
                or not all(type(v) in (float,int) and math.isfinite(v) for v in l)
                or i!=max(range(len(l)),key=l.__getitem__)):
            raise ValueError("FINAL_RECORD_TRACE_SELECTION_HOLD")
        realized+=len(c)-1+len(rejected)
        if realized>receipt['realization_count']:
            raise ValueError('FINAL_RECORD_TRACE_REALIZATION_DRIFT')
        if i==0: stopped=True
        else:
            chosen.append(c[i]); stopped=c[i]["kind"]=="ADD" and not continuation
    # Normalize tuple/list JSON representation when crossing archive boundary.
    if digest_json(chosen)!=digest_json(actions):
        raise ValueError("FINAL_RECORD_TRACE_ACTION_DRIFT")
    expected_stop=("KEEP" if trace[-1]["selected_index"]==0 else
                   "ADD_TERMINAL" if chosen[-1]["kind"]=="ADD" and not continuation else "DEPTH_LIMIT")
    if (receipt["stop_reason"]!=expected_stop
            or len(trace)>receipt["search_budget"]["depth"]
            or (expected_stop=="DEPTH_LIMIT" and len(trace)!=receipt["search_budget"]["depth"])):
        raise ValueError("FINAL_RECORD_TRACE_STOP_DRIFT")
    from models.rss_vnext.material_edit_transaction_v8 import POLICY,RETIREMENT_POLICY
    transaction=receipt.get("edit_transaction_policy")
    if transaction is not None:
        if transaction not in (POLICY,RETIREMENT_POLICY) or _plan(receipt["plan"])!=MaterialEditPlanV1():
            raise ValueError("FINAL_RECORD_TRANSACTION_POLICY")
        return MaterialEditPlanV1(),(),()
    splits=[]; deletes=[]; adds=[]; added_faces=();post_edits=[]
    for a in actions:
        p=_plan(a["plan"]);kind=a["kind"]
        flags=(bool(p.splits),bool(p.delete_faces),bool(p.add_records),bool(a["edit_vertices"]))
        if kind not in ("SPLIT","DELETE","ADD","EDIT") or flags!=tuple(kind==k for k in ("SPLIT","DELETE","ADD","EDIT")):
            raise ValueError("FINAL_RECORD_TRACE_ACTION_DOMAIN")
        if adds:
            if not continuation or kind!="EDIT":
                raise ValueError("FINAL_RECORD_TRACE_POST_ADD_ACTION_DOMAIN")
            ids=a["edit_vertices"]
            if (not isinstance(ids,(tuple,list)) or not ids
                    or any(type(i) is not int or i<0 for i in ids) or len(set(ids))!=len(ids)):
                raise ValueError("FINAL_RECORD_TRACE_POST_ADD_ADDRESS")
            post_edits.extend(ids)
        splits.extend(p.splits);deletes.extend(p.delete_faces);adds.extend(p.add_records)
        if kind=="ADD": added_faces=tuple(a["add_faces"])
        elif a["add_faces"]: raise ValueError("FINAL_RECORD_TRACE_ACTION_DOMAIN")
    plan=_plan(receipt["plan"])
    if plan!=MaterialEditPlanV1(tuple(splits),tuple(deletes),tuple(adds)):
        raise ValueError("FINAL_RECORD_TRACE_PLAN_DRIFT")
    return plan,added_faces,tuple(post_edits)


def _replay_transaction_v8(t,receipt,proposal,opened,frame,binding,budget):
    from models.rss_vnext.material_edit_transaction_v8 import MaterialEditTransactionStateV8,apply_live_edit_v8,RETIREMENT_POLICY,project_live_surface_v8
    from models.rss_vnext.material_record_edit_policy_v1 import MaterialEditChoiceV1
    retire=receipt.get("edit_transaction_policy")==RETIREMENT_POLICY
    if retire!=(RETIREMENT_FIELDS<=set(t)) or retire!=("transaction_ledger_sha256" in receipt):
        raise ValueError("FINAL_RECORD_RETIREMENT_FIELDS")
    if retire and receipt["transaction_ledger_sha256"]!={k:tensor_pin_v1(t[k]) for k in RETIREMENT_FIELDS}:
        raise ValueError("FINAL_RECORD_RETIREMENT_PIN_DRIFT")
    h=t["ledger_features"] if retire else t["reference_bank_features"];n=len(proposal.vertices)
    if h.ndim!=2 or not n<=len(h)<=budget.max_vertices or h.shape[1]!=binding.pointer.width:
        raise ValueError("FINAL_RECORD_TRANSACTION_LEDGER_BUDGET")
    _domain(t["edit_delta"],(n,3))
    if bool(t["edit_delta"].any()):raise ValueError("FINAL_RECORD_TRANSACTION_ROOT_DELTA")
    displacement=t["transaction_delta"]
    if displacement.ndim!=2 or displacement.shape[-1]!=3 or not displacement.is_floating_point():
        raise ValueError("FINAL_RECORD_TRANSACTION_DELTA_DOMAIN")
    # Claimed fused features are immutable after opening. Reconstruct the
    # same per-slot values from final lineage; each intermediate pointer sees
    # exactly the bank existing at that step. No arbitrary face payload.
    line=t["ledger_vertex_lineage"] if retire else t["vertex_lineage"];counts=opened.count_logits.argmax(-1)+1
    if line.shape!=(len(h),3) or line.dtype!=torch.long:
        raise ValueError("FINAL_RECORD_TRANSACTION_VERTEX_LINEAGE")
    features=opened.features.clone();seen=set()
    for i in torch.where(line[:,0]==2)[0].tolist():
        rid,slot=line[i,1:].tolist()
        if not 0<=rid<len(counts) or not 0<=slot<int(counts[rid]) or (rid,slot) in seen:
            raise ValueError("FINAL_RECORD_TRANSACTION_ADD_ADDRESS")
        seen.add((rid,slot));features[rid,slot]=h[i].to(features)
    opened=replace(opened,features=features)
    s=prepare_material_edit_v1(proposal,h[:n],MaterialEditPlanV1(),record_capacity=budget.record_capacity,
        max_vertices=budget.max_vertices,max_faces=budget.max_faces,observation_frame=frame,delta_a=t["edit_delta"])
    state=MaterialEditTransactionStateV8(s,allow_retirement=retire);cursor=0
    cap=receipt["search_budget"].get("max_add_group_records")
    if type(cap) is not int or not 1<=cap<=64:raise ValueError("FINAL_RECORD_TRANSACTION_GROUP_CAP")
    for raw in receipt["actions"]:
        if set(raw)!={"kind","plan","add_faces","edit_vertices"}:
            raise ValueError("FINAL_RECORD_TRANSACTION_ACTION_FIELDS")
        choice=MaterialEditChoiceV1(raw["kind"],_plan(raw["plan"]),tuple(raw["add_faces"]),tuple(raw["edit_vertices"]))
        if len(choice.plan.add_records)>cap:raise ValueError("FINAL_RECORD_TRANSACTION_GROUP_CAP")
        count=len(choice.edit_vertices);packed=None
        if choice.kind=="EDIT":
            packed=displacement[cursor:cursor+count];cursor+=count
        is_add=choice.kind=="ADD"
        state=apply_live_edit_v8(state,choice,max_vertices=budget.max_vertices,max_faces=receipt["max_faces"],
            max_delta=receipt.get("max_delta"),displacement=packed,
            opened=opened if is_add and choice.plan.add_records else None,pointer=binding.pointer if is_add else None,
            max_candidate_faces=receipt["max_candidate_faces"],max_steps_per_owner=receipt["max_steps_per_owner"],
            enforce_static_topology=any("rejected_candidates" in row for row in receipt["decision_trace"]))
    if cursor!=len(displacement) or type(receipt.get("next_face_id")) is not int or receipt["next_face_id"]!=state.next_face_id:
        raise ValueError("FINAL_RECORD_TRANSACTION_CLOCK_DRIFT")
    if retire:
        _exact(state.surface.vertex_lineage,line,"FINAL_RECORD_RETIREMENT_LEDGER_LINEAGE_DRIFT")
        _require_close(state.surface.bank.features,h,budget.numeric_tolerance,"FINAL_RECORD_RETIREMENT_LEDGER_FEATURE_DRIFT")
        surface,ids=project_live_surface_v8(state.surface)
        _exact(ids,t["live_vertex_ids"],"FINAL_RECORD_RETIREMENT_LIVE_IDS_DRIFT")
        return surface
    return state.surface


@torch.no_grad()
def replay_final_record_tensors_v1(t,receipt,*,binding,budget,axis_config,source_rgba_sha256,grid,mira_decoder=None):
    """External checkpoint/budget/config are consumer owned; no receipt mint."""
    budget.validate()
    if (type(binding) is not RecordPointerCheckpointBindingV1
            or binding.coordinate_space!="ANATOMICAL_REFERENCE_V1"
            or binding.pointer.training
            or record_pointer_state_sha256_v1(binding.pointer)!=binding.pointer_sha256
            or not _sha(source_rgba_sha256)):
        raise ValueError("FINAL_RECORD_RELEASE_TRUST_HOLD")
    if (not _field_domain(t) or any(not isinstance(v,torch.Tensor) or v.device.type!="cpu"
            or v.layout!=torch.strided or str(v.dtype) not in DTYPES
            or not bool(torch.isfinite(v).all()) for v in t.values())
            or sum(v.numel()*v.element_size() for v in t.values())>budget.max_bytes):
        raise ValueError("FINAL_RECORD_TENSOR_BUDGET_OR_DOMAIN")
    if (receipt.get("schema")!=FINAL_SCHEMA or receipt.get("coordinate_space")!="ANATOMICAL_REFERENCE_V1"
            or receipt.get("final_edit_selected") is not True or receipt.get("compiler_admission") is not False
            or receipt.get("original_observation_count")!=1
            or receipt.get("source_geometry_qualified") is not False
            or receipt.get("source_camera_calibrated") is not False
            or receipt.get("surface_tensor_sha256")!={k:tensor_pin_v1(t[k]) for k in SURFACE_FIELDS}
            or receipt.get("edit_delta_sha256")!=tensor_pin_v1(t["edit_delta"])):
        raise ValueError("FINAL_RECORD_PRODUCER_RECEIPT_DRIFT")
    if (any(type(receipt.get(k)) is not int or receipt[k]<1 for k in
                ("max_faces","max_candidate_faces","max_steps_per_owner"))
            or receipt["max_faces"]>budget.max_faces or receipt["max_candidate_faces"]>budget.max_candidate_faces
            or receipt["max_steps_per_owner"]>budget.max_steps_per_owner):
        raise ValueError("FINAL_RECORD_PRODUCER_BUDGET_HOLD")
    plan,selected,post_edits=_trace(receipt,budget)
    transaction=receipt.get("edit_transaction_policy") is not None
    from models.rss_vnext.material_edit_transaction_v8 import RETIREMENT_POLICY
    retire=receipt.get("edit_transaction_policy")==RETIREMENT_POLICY
    if retire!=(RETIREMENT_FIELDS<=set(t)) or retire!=("transaction_ledger_sha256" in receipt):
        raise ValueError("FINAL_RECORD_RETIREMENT_FIELDS")
    if transaction!=("transaction_delta" in t) or transaction!=("transaction_delta_sha256" in receipt):
        raise ValueError("FINAL_RECORD_TRANSACTION_DELTA_PRESENCE")
    if transaction and receipt["transaction_delta_sha256"]!=tensor_pin_v1(t["transaction_delta"]):
        raise ValueError("FINAL_RECORD_TRANSACTION_DELTA_PIN_DRIFT")
    if bool(post_edits)!=("post_add_delta" in t) or bool(post_edits)!=("post_add_delta_sha256" in receipt):
        raise ValueError("FINAL_RECORD_POST_ADD_DELTA_PRESENCE")
    if post_edits and receipt["post_add_delta_sha256"]!=tensor_pin_v1(t["post_add_delta"]):
        raise ValueError("FINAL_RECORD_POST_ADD_DELTA_PIN_DRIFT")
    p=receipt["proposal_binding"]
    proposal=MaterialShapeProposalV1(p["source_rgba_sha256"],p["upstream_revision"],
        p["checkpoint_manifest_sha256"],p["preprocessing_sha256"],p["grid_resolution"],
        **{k:t["proposal_"+k] for k in PROPOSAL_FIELDS})
    if proposal.source_rgba_sha256!=source_rgba_sha256 or proposal.binding_fields()!=p:
        raise ValueError("FINAL_RECORD_PROPOSAL_PARENT_DRIFT")
    x=t["reference_bank_xyz"];h=t["reference_bank_features"];f=t["faces"];n=len(x)
    if (not 1<=n<=budget.max_vertices or not 1<=len(f)<=receipt["max_faces"]
            or not 1<=len(proposal.vertices)<=budget.max_vertices
            or (not RETIREMENT_FIELDS<=set(t) and len(proposal.vertices)>n)
            or len(proposal.faces)>budget.max_faces):
        raise ValueError("FINAL_RECORD_GEOMETRY_BUDGET")
    _domain(x,(n,3));_domain(h,(n,binding.pointer.width))
    if APPEARANCE_FIELDS<=set(t):
        from models.rss_vnext.surface_appearance_lattice_v1 import lattice_subdivision_v1
        from .rss_vnext_final_record_appearance_v1 import validate_final_record_appearance_v1
        validate_final_record_appearance_v1({k:t[k] for k in APPEARANCE_FIELDS},
            vertex_count=n,face_count=len(f),subdivision=lattice_subdivision_v1(len(f)))
    if f.dtype!=torch.long or f.shape!=(len(f),3) or bool(((f<0)|(f>=n)).any()):
        raise ValueError("FINAL_RECORD_FACE_DOMAIN")
    counts=t["opened_count_logits"]
    if (counts.ndim!=2 or counts.shape[1]!=budget.record_capacity
            or not counts.numel() or counts.numel()>budget.max_candidate_slots):
        raise ValueError("FINAL_RECORD_SLOT_BUDGET")
    _domain(counts,counts.shape)
    _domain(t["opened_xyz"],(*counts.shape,3))
    _domain(t["opened_features"],(*counts.shape,h.shape[1]))
    _domain(t["opened_record_features"],(len(counts),h.shape[1]))
    opened=OpenMaterialRecordsV1(counts,t["opened_xyz"],t["opened_features"],t["opened_record_features"])
    frame=ObservationAnatomicalFrameV1(t["frame_center"],t["frame_log_scale"])
    if APPEARANCE_FIELDS<=set(t):
        from .rss_vnext_final_record_appearance_v1 import final_record_h_support_v2
        from models.rss_vnext.surface_appearance_lattice_v1 import lattice_subdivision_v1
        vertex_mask,lattice_mask=final_record_h_support_v2(t["reference_xyz"],f,frame,lattice_subdivision_v1(len(f)))
        if (not torch.equal(vertex_mask,t["appearance_vertex_h_supported"])
                or not torch.equal(lattice_mask,t["appearance_lattice_h_supported"])):
            raise ValueError("FINAL_RECORD_APPEARANCE_FRAME_SUPPORT_DRIFT")
    tol=budget.numeric_tolerance
    if transaction:
        surface=_replay_transaction_v8(t,receipt,proposal,opened,frame,binding,budget)
        _require_close(surface.bank.xyz,x,tol,"FINAL_RECORD_EDIT_XYZ_DRIFT")
        _exact(surface.vertex_lineage,t["vertex_lineage"],"FINAL_RECORD_VERTEX_LINEAGE_DRIFT")
        _exact(surface.bank.offsets,t["record_offsets"],"FINAL_RECORD_RECORD_OFFSETS_DRIFT")
        _require_close(surface.bank.features,h,tol,"FINAL_RECORD_EDIT_FEATURE_DRIFT")
        _require_close(surface.bank.record_features,t["record_features"],tol,"FINAL_RECORD_RECORD_FEATURE_DRIFT")
    else:
        old=len(proposal.vertices)+len(plan.splits);delta=t["edit_delta"]
        _domain(delta,(old,3))
        # ADD fusion changes only selected live features, not positions/counts.
        # These claimed fused features are bound by the archive, NOT recomputed
        # from the image encoder. The independently pinned pointer reads them.
        extra={}
        if plan.add_records:
            ids=plan.add_records
            group_cap=receipt["search_budget"].get("max_add_group_records",1)
            if (type(group_cap) is not int or not 1<=group_cap<=64 or not 1<=len(ids)<=group_cap
                    or len(set(ids))!=len(ids) or not selected):
                raise ValueError("FINAL_RECORD_ADD_PLAN_HOLD")
            if any(type(rid) is not int or not 0<=rid<len(counts) for rid in ids):
                raise ValueError("FINAL_RECORD_ADD_ADDRESS")
            sizes=[int(counts[rid].argmax())+1 for rid in ids]
            k=sum(sizes)
            if old+k!=n:
                raise ValueError("FINAL_RECORD_ADD_COUNT_DRIFT")
            features=opened.features.clone()
            offset=old
            for rid,size in zip(ids,sizes):
                features[rid,:size]=h[offset:offset+size].to(features)
                offset+=size
            opened=replace(opened,features=features)
            extra=dict(opened=opened,predicted_a_xyz=opened.realize().xyz)
            delta=torch.cat((delta,delta.new_zeros(k,3)))
        elif selected or old!=n:
            raise ValueError("FINAL_RECORD_VERTEX_COUNT_DRIFT")
        surface=prepare_material_edit_v1(proposal,h[:len(proposal.vertices)],plan,
            record_capacity=budget.record_capacity,max_vertices=budget.max_vertices,
            max_faces=budget.max_faces,observation_frame=frame,delta_a=delta,**extra)
        tol=budget.numeric_tolerance
        if post_edits:
            post=t["post_add_delta"];_domain(post,(n,3))
            if any(i>=n for i in post_edits):
                raise ValueError("FINAL_RECORD_TRACE_POST_ADD_ADDRESS")
            from collections import Counter
            counts_per_vertex=Counter(post_edits)
            allowed=post.new_zeros(n)
            max_delta=receipt.get("max_delta")
            if type(max_delta) not in (float,int) or not math.isfinite(max_delta) or max_delta<=0:
                raise ValueError("FINAL_RECORD_POST_ADD_DELTA_POLICY")
            for i,count in counts_per_vertex.items():allowed[i]=count*max_delta
            inactive=allowed==0
            if bool((post[inactive]!=0).any()) or bool((post.abs()>allowed[:,None]+tol).any()):
                raise ValueError("FINAL_RECORD_POST_ADD_DELTA_SUPPORT_HOLD")
            _require_close(surface.bank.xyz+post.to(surface.bank.xyz),x,tol,"FINAL_RECORD_EDIT_XYZ_DRIFT")
        else:
            _require_close(surface.bank.xyz,x,tol,"FINAL_RECORD_EDIT_XYZ_DRIFT")
        _exact(surface.vertex_lineage,t["vertex_lineage"],"FINAL_RECORD_VERTEX_LINEAGE_DRIFT")
        _exact(surface.bank.offsets,t["record_offsets"],"FINAL_RECORD_RECORD_OFFSETS_DRIFT")
        _require_close(surface.bank.features,h,tol,"FINAL_RECORD_EDIT_FEATURE_DRIFT")
        _require_close(surface.bank.record_features,t["record_features"],tol,"FINAL_RECORD_RECORD_FEATURE_DRIFT")
        if selected:
            # Pointer decision uses exact transported final bank features and
            # original edit owner; no arbitrary added face table accepted.
            # Pointer was evaluated BEFORE post-ADD coordinate edits.
            pointer_xyz=surface.bank.xyz if post_edits else x
            bank=RealizedMaterialRecordsV1(pointer_xyz,h,t["record_features"],t["record_offsets"])
            surface=replace(surface,bank=bank)
            surface=apply_material_add_faces_v1(surface,binding.pointer,selected,
                max_candidate_faces=receipt["max_candidate_faces"],max_steps_per_owner=receipt["max_steps_per_owner"],
                max_faces=receipt["max_faces"])
        if post_edits:
            degree=torch.bincount(surface.retained_faces.flatten(),minlength=n)
            if any(int(degree[i])==0 for i in post_edits):
                raise ValueError("FINAL_RECORD_TRACE_POST_ADD_ADDRESS")
            surface=replace(surface,bank=replace(surface.bank,xyz=x))
    for k,a in (("faces",surface.retained_faces),("face_lineage",surface.face_lineage),
                ("original_corner_ids",surface.original_corner_ids)):
        _exact(a,t[k],"FINAL_RECORD_"+k.upper()+"_DRIFT")
    ref=t["reference_xyz"];b=t["bind_xyz"];joints=t["reference_joint_xyz"]
    _domain(ref,(1,n,3));_domain(b,(n,3))
    _require_close(ref[0],x.to(ref),tol,"FINAL_RECORD_REFERENCE_ADDRESS_DRIFT")
    j=len(joints)
    if not 1<=j<=budget.max_joints or n*j>budget.max_vertex_joint_pairs:
        raise ValueError("FINAL_RECORD_MECHANICS_BUDGET")
    seq=AXISSequenceV6(**{k:t["axis_"+k] for k in SEQ_FIELDS})
    seq.validate(axis_config)
    if (seq.kind_ids.shape[0]!=1 or seq.attention_mask.dtype!=torch.bool
            or not bool(seq.attention_mask.all()) or axis_sequence_digest_v1(seq)!=receipt["axis_sequence_sha256"]):
        raise ValueError("FINAL_RECORD_AXIS_SEQUENCE_DRIFT")
    grid_adapter=CanonicalGridAdapterV1(t["axis_grid_center"],grid["radius_inf"],grid["fill"])
    grid_adapter.require_support(x)
    control_count=validate_final_control_relation_v1(t,receipt,seq,grid_adapter,axis_config,tol)
    q,parents=axis_joint_rest_from_sequence_v1(seq,axis_config)
    _require_close(grid_adapter.to_anatomical(q).to(joints),joints,tol,"FINAL_RECORD_AXIS_PIVOT_DRIFT")
    fp=torch.where(seq.kind_ids[0]==int(RigTokenKindV6.FRAME))[0]
    owners=seq.pointer_a[0,fp]
    if not torch.equal(owners.sort().values,torch.arange(j)):
        raise ValueError("FINAL_RECORD_AXIS_FRAME_ADDRESS")
    basis=basis6d_v1(seq.frame_6d[0,fp[owners.argsort()]].float())
    _require_close(basis,t["reference_basis"],tol,"FINAL_RECORD_AXIS_FRAME_DRIFT")
    bj=t["bind_joint_xyz"];bb=t["bind_joint_basis"];rb=t["reference_basis"]
    for a,shape in ((joints,(j,3)),(bj,(j,3)),(bb,(j,3,3)),(rb,(j,3,3)),(t["skin"],(1,n,j))):
        _domain(a,shape)
    _proper(bb,tol);_proper(rb,tol)
    w=t["skin"][0].double()
    if bool((w<0).any()) or not bool(((w.sum(-1)-1).abs()<=1e-4).all()):
        raise ValueError("FINAL_RECORD_SKIN_SIMPLEX_HOLD")
    # Decode emitted codes with the checkpoint-owned MIRA submodule, on
    # the original final REFERENCE addresses, never the inverse bind xyz.
    # Learned context/joint hidden tensors are transport inputs; this court
    # does not establish independent upstream neural generation.
    fsq_error=None
    if mira_decoder is not None:
        from compiler.rss_vnext.core.rss_vnext_discrete_skin_replay_v1 import replay_rss_vnext_discrete_skin_tensors_v1
        from models.rss_vnext.hierarchical_skin_field_v1 import axis_joint_group_ids_v1
        from models.rss_vnext.animation_ready_mesh import _normals_indexed
        if (mira_decoder.cfg.axis_config()!=axis_config
                or mira_decoder.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"):
            raise ValueError("FINAL_RECORD_MIRA_CONFIG_DRIFT")
        if getattr(axis_config,"allow_deform_forest",False):
            from compiler.rss_vnext.core.rss_vnext_humanoid_rig_proposal_v2 import validate_native_v8_deform_graph_v1
            jp=torch.where(seq.kind_ids[0]==int(RigTokenKindV6.JOINT))[0]
            rows=[dict(kind=2,pointer_a=int(seq.pointer_a[0,i]),pointer_b=int(seq.pointer_b[0,i])) for i in jp]
            graph=validate_native_v8_deform_graph_v1(rows,model_config=mira_decoder.cfg)
            if graph["parents"]!=parents:
                raise ValueError("FINAL_RECORD_FOREST_PARENT_DRIFT")
        code_ids=seq.skin_code_ids[0,seq.kind_ids[0]==int(RigTokenKindV6.SKIN_CODE)]
        if len(code_ids)!=j*mira_decoder.cfg.skin_tokens_per_joint:
            raise ValueError("FINAL_RECORD_FSQ_CODE_CARDINALITY")
        normals=_normals_indexed(ref.float(),f)
        _require_close(normals,t["mira_normals"],tol,"FINAL_RECORD_MIRA_NORMAL_DRIFT")
        fsq_error=replay_rss_vnext_discrete_skin_tensors_v1(
            decoder=mira_decoder,features=t["mira_context"],xyz=ref,
            joint_hidden=t["mira_joint_hidden"],token_ids=code_ids.reshape(1,j,-1),
            normals=t["mira_normals"],group_ids=axis_joint_group_ids_v1(seq)[None],
            faces=f,joint_xyz=joints[None],joint_parents=torch.tensor(parents,dtype=torch.long)[None],
            candidate_weights=t["skin"],require_exact_support=True)
    r=rb.double()@bb.double().transpose(-1,-2)
    tr=joints.double()-(r@bj.double()[...,None]).squeeze(-1)
    m=torch.eye(4,dtype=torch.double).repeat(j,1,1);m[:,:3,:3]=r;m[:,:3,3]=tr
    _require_close(m,t["reference_skin_matrices"],tol,"FINAL_RECORD_REFERENCE_MATRIX_DRIFT")
    y=_pose(m,b,w,parents,tol,budget.chunk)
    _require_close(y,t["reference_replay_xyz"],tol,"FINAL_RECORD_REFERENCE_LBS_DRIFT")
    cycle=float((y-ref[0].double()).norm(dim=-1).max())
    offset=0.
    for i,p in enumerate(parents):
        if p>=0:
            v=bb[p].double().T@(bj[i]-bj[p]).double()
            u=rb[p].double().T@(joints[i]-joints[p]).double()
            offset=max(offset,float((v-u).norm()))
    if cycle>budget.reference_cycle or offset>budget.rigid_local_offset:
        raise ValueError("FINAL_RECORD_REFERENCE_LIMIT_HOLD")
    obs=t["observation_matrices"]; z=_pose(obs,b,w,parents,tol,budget.chunk)
    _require_close(z,t["observation_xyz"],tol,"FINAL_RECORD_OBSERVATION_LBS_DRIFT")
    rot=obs[:,:3,:3].double();trans=obs[:,:3,3].double()
    posed=(rot@bj.double()[...,None]).squeeze(-1)+trans
    for i,p in enumerate(parents):
        if p>=0 and not bool((posed[i]-(rot[p]@bj[i].double()+trans[p])).norm()<=tol):
            raise ValueError("FINAL_RECORD_OBSERVATION_FK_HOLD")
    for a in (x,b,y,z):
        tri=a.double()[f]; area=torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)
        if not bool(torch.isfinite(area).all()) or bool((area<=1e-10).any()):
            raise ValueError("FINAL_RECORD_DEGENERATE_SURFACE_HOLD")
    fans=material_corner_fans_v1(f,n)
    return dict(schema="RSSvNext.FinalRecordNumericReplay.v1",abi=ABI,
        checkpoint_sha256=binding.checkpoint_sha256,pointer_sha256=binding.pointer_sha256,
        vertices=n,faces=len(f),joints=j,reference_cycle=cycle,rigid_local_offset=offset,
        corner_fans=fans.summary(),topology_transaction_replayed=True,
        control_relation_count=control_count,control_relation_independently_decoded=False,
        bind_reference_observation_numeric_replayed=True,
        neural_policy_independently_replayed=False,fsq_independently_redecoded=fsq_error is not None,
        fsq_max_abs_replay_error=fsq_error,upstream_mira_context_independently_generated=False,
        source_image_fit_qualified=False,canonical_mesh_qualified=False)


def _pack(t,budget):
    budget.validate()
    if not _field_domain(t) or sum(v.numel()*v.element_size() for v in t.values())>budget.max_bytes:
        raise ValueError("FINAL_RECORD_ARCHIVE_BUDGET")
    meta={};arrays={}
    for k,v in t.items():
        a=v.detach().cpu().contiguous()
        if str(a.dtype) not in DTYPES: raise ValueError("FINAL_RECORD_ARCHIVE_DTYPE")
        meta[k]=dict(dtype=str(a.dtype),shape=list(a.shape),sha256=tensor_pin_v1(a))
        arrays[PREFIX+k]=a.reshape(-1).view(torch.uint8).numpy().copy()
    return arrays,meta


def _unpack(arrays,meta,budget):
    budget.validate()
    if not _field_domain(meta) or set(arrays)!={PREFIX+k for k in meta}:
        raise ValueError("FINAL_RECORD_ARCHIVE_FIELDS")
    if sum(a.nbytes for a in arrays.values() if isinstance(a,np.ndarray))>budget.max_bytes:
        raise ValueError("FINAL_RECORD_ARCHIVE_BUDGET")
    t={}
    for k,m in meta.items():
        a=arrays[PREFIX+k]; dtype=DTYPES.get(m["dtype"]);shape=m["shape"]
        if (dtype is None or not isinstance(a,np.ndarray) or a.dtype!=np.uint8 or a.ndim!=1
                or not isinstance(shape,(list,tuple)) or len(shape)>4
                or any(type(s) is not int or s<0 for s in shape)
                or math.prod(shape)*torch.empty((),dtype=dtype).element_size()!=a.size):
            raise ValueError("FINAL_RECORD_ARCHIVE_ARRAY_DOMAIN")
        # Empty NumPy byte arrays have zero stride; dtype reinterpretation
        # requires stride 1 even when no elements exist.
        v=(torch.empty(shape,dtype=dtype) if not a.size else
           torch.from_numpy(a.copy()).view(dtype).reshape(shape))
        if tensor_pin_v1(v)!=m["sha256"]:
            raise ValueError("FINAL_RECORD_ARCHIVE_BYTES_DRIFT")
        t[k]=v
    return t


@torch.no_grad()
def encode_final_record_archive_v1(bootstrap_candidate,final,*,binding,budget,axis_config,source_rgba_sha256,mira_decoder=None,appearance=None):
    """Shape-side adapter from actual model candidate, no trusted mint."""
    if (final.get("authority")!="UNQUALIFIED_SINGLE_REFERENCE_RECORD_EDIT_CANDIDATE"
            or final.get("receipt_sha256")!=digest_json(final["receipt"])
            or final["receipt"]["bootstrap_receipt_sha256"]!=digest_json(bootstrap_candidate["receipt"])):
        raise ValueError("FINAL_RECORD_ARCHIVE_PARENT_DRIFT")
    o=final["outcome"];s=final["surface"];b=o["bind_relation"];m=o["mechanics"]
    obs=final["observation_pose"];p=bootstrap_candidate["upstream"].proposal
    bootstrap=bootstrap_candidate["bootstrap"];opened=bootstrap["opened"];frame=bootstrap["observation_frame"]
    adapter=o["axis_grid_adapter"]
    t=dict(reference_bank_xyz=s.bank.xyz,reference_bank_features=s.bank.features,
        record_features=s.bank.record_features,record_offsets=s.bank.offsets,
        vertex_lineage=s.vertex_lineage,face_lineage=s.face_lineage,original_corner_ids=s.original_corner_ids,
        faces=s.retained_faces,reference_xyz=o["reference_view"].xyz,bind_xyz=b.xyz,
        bind_joint_xyz=b.joint_xyz,bind_joint_basis=b.joint_basis,reference_joint_xyz=m["joint_xyz"],
        reference_basis=o["reference_basis"],skin=m["hard"],mira_context=m["context"],
        mira_joint_hidden=m["joints"],mira_normals=m["normals"],reference_replay_xyz=o["canonical_xyz"],
        reference_skin_matrices=o["canonical_skin_matrices"],observation_xyz=obs.xyz,
        observation_matrices=obs.matrices,edit_delta=final["decision"].selected.delta,
        frame_center=frame.center,frame_log_scale=frame.log_scale,axis_grid_center=adapter.center,
        opened_count_logits=opened.count_logits,opened_xyz=opened.xyz,opened_features=opened.features,
        opened_record_features=opened.record_features,
        **{"proposal_"+k:getattr(p,k) for k in PROPOSAL_FIELDS},
        **{"axis_"+k:getattr(m["seq"],k) for k in SEQ_FIELDS})
    selected=final["decision"].selected
    if selected.transaction is not None:
        t["transaction_delta"]=selected.packed_transaction_delta()
        tx=selected.transaction
        if tx.allow_retirement:
            from models.rss_vnext.material_edit_transaction_v8 import project_live_surface_v8
            _,ids=project_live_surface_v8(tx.surface)
            t.update(ledger_features=tx.surface.bank.features,ledger_vertex_lineage=tx.surface.vertex_lineage,
                live_vertex_ids=ids)
    post=selected.post_add_delta
    if post is not None:t["post_add_delta"]=post
    cr=m.get("control_relation")
    if cr is not None:
        from models.rss_vnext.material_control_relation_v1 import MaterialControlRelationV1
        if type(cr) is not MaterialControlRelationV1:
            raise ValueError("FINAL_RECORD_CONTROL_RELATION_TYPE")
        t.update(control_event_indices=torch.tensor(cr.event_indices,dtype=torch.long),
            control_parent_indices=torch.tensor(cr.parent_indices,dtype=torch.long),
            bind_control_xyz=cr.bind_xyz,reference_control_xyz=cr.reference_xyz,
            reference_control_rotation=cr.reference_rotation)
    if appearance is not None:
        if set(appearance)!=APPEARANCE_FIELDS:
            raise ValueError("FINAL_RECORD_APPEARANCE_FIELDS")
        t.update(appearance)
    arrays,meta=_pack(t,budget)
    envelope=dict(schema=SCHEMA,abi=ABI,producer_receipt=final["receipt"],tensors=meta,
        axis_grid=dict(radius_inf=adapter.radius_inf,fill=adapter.fill),
        checkpoint_sha256=binding.checkpoint_sha256)
    if appearance is not None:
        envelope["appearance_binding"]=dict(
            policy="MATERIAL_ADDRESSED_TRIANGULAR_SURFACE_LATTICE_V1",
            iris_query_frame_policy="ANATOMICAL_REFERENCE_TO_OBSERVATION_IRIS_GRID_V2",
            observation_frame_center_sha256=meta["frame_center"]["sha256"],
            observation_frame_log_scale_sha256=meta["frame_log_scale"]["sha256"],
            reference_xyz_sha256=meta["reference_xyz"]["sha256"],
            oriented_faces_sha256=meta["faces"]["sha256"],
            tensors={k:meta[k]["sha256"] for k in sorted(APPEARANCE_FIELDS)},
            source_rgb_ownership_qualified=False,independent_appearance_decode=False)
    replay_final_record_archive_v1(arrays,envelope,binding=binding,budget=budget,
        axis_config=axis_config,source_rgba_sha256=source_rgba_sha256,
        expected_archive_sha256=digest_json(envelope),mira_decoder=mira_decoder)
    return arrays,envelope


def replay_final_record_archive_v1(arrays,envelope,*,binding,budget,axis_config,
        source_rgba_sha256,expected_archive_sha256,mira_decoder=None,return_tensors=False):
    """Consumer checks content pin and independently replays numeric relations."""
    if (not _sha(expected_archive_sha256) or digest_json(envelope)!=expected_archive_sha256
            or envelope.get("schema")!=SCHEMA or envelope.get("abi")!=ABI
            or envelope.get("checkpoint_sha256")!=binding.checkpoint_sha256):
        raise ValueError("FINAL_RECORD_ARCHIVE_IDENTITY_DRIFT")
    t=_unpack(arrays,envelope["tensors"],budget)
    if APPEARANCE_FIELDS<=set(t):
        meta=envelope["tensors"]
        expected=dict(policy="MATERIAL_ADDRESSED_TRIANGULAR_SURFACE_LATTICE_V1",
            iris_query_frame_policy="ANATOMICAL_REFERENCE_TO_OBSERVATION_IRIS_GRID_V2",
            observation_frame_center_sha256=meta["frame_center"]["sha256"],
            observation_frame_log_scale_sha256=meta["frame_log_scale"]["sha256"],
            reference_xyz_sha256=meta["reference_xyz"]["sha256"],
            oriented_faces_sha256=meta["faces"]["sha256"],
            tensors={k:meta[k]["sha256"] for k in sorted(APPEARANCE_FIELDS)},
            source_rgb_ownership_qualified=False,independent_appearance_decode=False)
        if envelope.get("appearance_binding")!=expected:
            raise ValueError("FINAL_RECORD_APPEARANCE_BINDING_DRIFT")
    elif "appearance_binding" in envelope:
        raise ValueError("FINAL_RECORD_APPEARANCE_BINDING_DRIFT")
    report=replay_final_record_tensors_v1(t,envelope["producer_receipt"],binding=binding,
        budget=budget,axis_config=axis_config,source_rgba_sha256=source_rgba_sha256,
        grid=envelope["axis_grid"],mira_decoder=mira_decoder)
    return (report,t) if return_tensors else report
