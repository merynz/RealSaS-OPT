from __future__ import annotations

"""Explicit selected neural OPEN pin hypothesis, not native source truth.

No calibration threshold, skin repair or inferred material coefficients.
One complete OPEN component, a rigid common host and exact contact are
conservative sufficient conditions; all other cases abstain.
"""
from dataclasses import dataclass
import base64
import numpy as np
from .types import QualificationError
from .mechanics_source_qualified_surface_pin_v1 import _admit_open_patch
from .mechanics_open_pin_evidence_v1 import boundary_indices_v1
from .mechanics_neural_attachment_candidates_v1 import replay_neural_attachment_candidates_v1
from .mechanics_rigid_socket_authority_v1 import _bary,_sha
from .mechanics_live_runtime_v1 import _strict_lineage
from .mechanics_control_solver_v1 import ControlTransformIRV1,solve_control_pose_v1,deform_mesh_lbs_v1
from .mechanics_attachment_socket_runtime_v1 import verify_attachment_host_transport_v1
from .mechanics_xpbd_surface_v1 import (
    DeclaredXPBDSurfaceRequestV1, XPBDSurfaceDomainV1,prepare_declared_xpbd_surface_domain_v1,
)
from .canonical_mesh_ir_v1 import canonical_mesh_lineage_hash_v1
from .canonical_rig_ir_v2 import canonical_rig_lineage_hash_v2
from .canonical_skin_ir_v2 import canonical_skin_lineage_hash_v2
from .canonical_mechanics_ir_v1 import canonical_mechanics_lineage_hash_v1

AUTHORITY="COMPILER_EXPLICIT_PIN_HYPOTHESIS_NOT_SOURCE_CONTACT"


@dataclass(frozen=True)
class CandidateOpenPinDeclarationV1:
    attachment_id:str
    mesh_lineage_hash:str
    rig_lineage_hash:str
    skin_lineage_hash:str
    mechanics_lineage_hash:str
    held_component_id:str
    holder_component_id:str
    anchor_event_index:int
    anchor_id:str
    host_joint_id:str
    candidate_sha256:str
    pin_vertex_ids:tuple[str,...]


@dataclass(frozen=True)
class PreparedCandidateOpenPinV1:
    declaration:CandidateOpenPinDeclarationV1
    domain:XPBDSurfaceDomainV1
    held_face_index:int
    holder_face_index:int
    held_barycentric:tuple[float,float,float]
    holder_barycentric:tuple[float,float,float]
    selected_pin_logits:tuple[float,...]
    measured_host_motion:float
    authority:str=AUTHORITY
    source_pin_truth_qualified:bool=False
    source_material_truth_claimed:bool=False
    product_release_admission:bool=False


def verify_candidate_open_pin_frame_v1(mesh,rig,skin,pose,deform,prepared,*,control_state):
    d=prepared.declaration
    if ((deform.mesh_lineage_hash,deform.rig_lineage_hash,deform.skin_lineage_hash)
        !=(d.mesh_lineage_hash,d.rig_lineage_hash,d.skin_lineage_hash)
        or (mesh.mesh_lineage_hash,rig.rig_lineage_hash,skin.skin_lineage_hash)
        !=(d.mesh_lineage_hash,d.rig_lineage_hash,d.skin_lineage_hash)
        or tuple(deform.canonical_mesh_vertex_ids)!=tuple(v.canonical_mesh_vertex_id for v in mesh.vertices)):
        raise QualificationError("CANDIDATE_PIN_FRAME_LINEAGE")
    rest=np.asarray([v.P for v in mesh.vertices],dtype=np.float64)
    actual=np.asarray(deform.positions,dtype=np.float64)
    if actual.shape!=rest.shape or not np.isfinite(actual).all():
        raise QualificationError("CANDIDATE_PIN_FRAME_VERTEX_DOMAIN")
    span=float(np.linalg.norm(np.ptp(rest,axis=0)))
    tol=1.e-4*max(span,1.e-8)
    bind=verify_attachment_host_transport_v1(rig,pose,anchor_id=d.anchor_id,
        host_joint_id=d.host_joint_id,control_state=control_state,length_tolerance=tol)
    j=next(j for j in rig.joints if j.canonical_joint_id==d.host_joint_id)
    q=next(j for j in pose.joints if j.canonical_joint_id==d.host_joint_id)
    R=np.asarray(q.rotation_basis)
    target=np.asarray(q.solved_P)+R@(bind-np.asarray(j.P))
    idx={v:i for i,v in enumerate(deform.canonical_mesh_vertex_ids)}
    held=[idx[v] for v in mesh.faces[prepared.held_face_index]]
    holder=[idx[v] for v in mesh.faces[prepared.holder_face_index]]
    protected=[idx[v] for v in prepared.domain.pinned_vertex_ids]+holder
    expected=(rest[protected]-np.asarray(j.P))@R.T+np.asarray(q.solved_P)
    residual=max(float(np.max(np.linalg.norm(actual[protected]-expected,axis=-1))),
        float(np.linalg.norm(_bary(prepared.held_barycentric)@actual[held]-target)),
        float(np.linalg.norm(_bary(prepared.holder_barycentric)@actual[holder]-target)))
    if not np.isfinite(residual) or residual>tol:
        raise QualificationError("CANDIDATE_PIN_FINAL_CONTACT_DRIFT")
    return residual


def prepare_candidate_open_pin_v1(mesh,rig,skin,mechanics,*,declaration,rig_receipt,skin_receipt,host_probe):
    d=declaration
    if (type(d) is not CandidateOpenPinDeclarationV1 or not d.attachment_id
        or not _sha(d.candidate_sha256) or type(d.anchor_event_index) is not int
        or d.anchor_event_index<0 or type(d.pin_vertex_ids) is not tuple
        or not d.pin_vertex_ids or any(type(v) is not str for v in d.pin_vertex_ids)
        or tuple(sorted(set(d.pin_vertex_ids)))!=d.pin_vertex_ids
        or d.held_component_id==d.holder_component_id
        or type(host_probe) is not tuple or not 1<=len(host_probe)<=32
        or any(type(x) is not ControlTransformIRV1 for x in host_probe)):
        raise QualificationError("CANDIDATE_PIN_DECLARATION")
    _strict_lineage(mesh,rig,skin,mechanics)
    if (mesh.mesh_lineage_hash!=canonical_mesh_lineage_hash_v1(mesh)
        or rig.rig_lineage_hash!=canonical_rig_lineage_hash_v2(rig)
        or skin.skin_lineage_hash!=canonical_skin_lineage_hash_v2(skin)
        or mechanics.mechanics_lineage_hash!=canonical_mechanics_lineage_hash_v1(mechanics)
        or (d.mesh_lineage_hash,d.rig_lineage_hash,d.skin_lineage_hash,d.mechanics_lineage_hash)
        !=(mesh.mesh_lineage_hash,rig.rig_lineage_hash,skin.skin_lineage_hash,mechanics.mechanics_lineage_hash)):
        raise QualificationError("CANDIDATE_PIN_PARENT_DRIFT")
    replay=replay_neural_attachment_candidates_v1(mesh=mesh,rig=rig,skin=skin,
        rig_receipt=rig_receipt,skin_receipt=skin_receipt)
    rows=[x for x in replay["rows"] if x["anchor_event_index"]==d.anchor_event_index]
    if replay["candidate_hash"]!=d.candidate_sha256 or len(rows)!=1 or "open_pin_candidates" not in replay:
        raise QualificationError("CANDIDATE_PIN_REPLAY_ADDRESS")
    row=rows[0]
    if (row.get("canonical_anchor_id")!=d.anchor_id or row.get("joint_host_candidate")!=d.host_joint_id
        or row.get("attachment_qualified") is not False
        or row.get("articulated_part_candidates")):
        raise QualificationError("CANDIDATE_PIN_HOST_OR_MODE")
    held,holder=row.get("held"),row.get("holder")
    if (not isinstance(held,dict) or not isinstance(holder,dict)
        or held.get("component_id")!=d.held_component_id or holder.get("component_id")!=d.holder_component_id):
        raise QualificationError("CANDIDATE_PIN_DIRECTED_ADDRESS")
    owners={v.canonical_mesh_vertex_id:v.component_id for v in mesh.vertices}
    face_indices=tuple(i for i,f in enumerate(mesh.faces) if all(owners[v]==d.held_component_id for v in f))
    selected,_=_admit_open_patch(mesh,canonical_component_id=d.held_component_id,selected_face_indices=face_indices)
    pins=set(d.pin_vertex_ids)
    if not pins.issubset(boundary_indices_v1(selected)):
        raise QualificationError("CANDIDATE_PIN_NOT_HEM")
    hi,bi=held["canonical_face_index"],holder["canonical_face_index"]
    hb,bb=tuple(held["barycentric"]),tuple(holder["barycentric"])
    if (hi not in face_indices or not 0<=bi<len(mesh.faces)
        or any(owners[v]!=d.holder_component_id for v in mesh.faces[bi])
        or any(v not in pins for v,w in zip(mesh.faces[hi],_bary(hb)) if w>0.)):
        raise QualificationError("CANDIDATE_PIN_SOCKET_NOT_KINEMATIC")
    _bary(bb)
    wire=replay["open_pin_candidates"]; raw=wire["raw_candidate"]
    addresses=wire["canonical_boundary_vertex_ids"]
    if (d.anchor_event_index not in raw["anchor_event_indices"]
        or not pins.issubset(addresses)):
        raise QualificationError("CANDIDATE_PIN_SCORE_ADDRESS")
    ai=raw["anchor_event_indices"].index(d.anchor_event_index)
    scores=np.frombuffer(base64.b64decode(raw["scores_f32le_base64"],validate=True),dtype="<f4").reshape(
        len(raw["anchor_event_indices"]),len(addresses))
    # Explicit selection (not a model-selected threshold). Retain exact scores.
    logits=tuple(float(scores[ai,addresses.index(v)]) for v in d.pin_vertex_ids)
    weights={r.canonical_mesh_vertex_id:r.influences for r in skin.rows}
    if any(tuple((j,w) for j,w in weights[v] if w>0)!=((d.host_joint_id,1.),)
           for v in pins|set(mesh.faces[bi])):
        raise QualificationError("CANDIDATE_PIN_HOST_SKIN")
    domain=prepare_declared_xpbd_surface_domain_v1(mesh,rig,skin,mechanics,
        DeclaredXPBDSurfaceRequestV1(selected_faces=selected,pinned_vertex_ids=d.pin_vertex_ids))
    prepared=PreparedCandidateOpenPinV1(d,domain,hi,bi,hb,bb,logits,0.)
    rest=solve_control_pose_v1(rig,())
    posed=solve_control_pose_v1(rig,host_probe)
    for pose,state in ((rest,()),(posed,host_probe)):
        if any(not np.isfinite(x) or abs(x)>1.e-4 for _,x in pose.constraint_residuals):
            raise QualificationError("CANDIDATE_PIN_HOST_PROBE_CONSTRAINT")
        verify_candidate_open_pin_frame_v1(mesh,rig,skin,pose,deform_mesh_lbs_v1(mesh,rig,skin,pose),
            prepared,control_state=state)
    r=next(j for j in rest.joints if j.canonical_joint_id==d.host_joint_id)
    q=next(j for j in posed.joints if j.canonical_joint_id==d.host_joint_id)
    span=float(np.linalg.norm(np.ptp(np.asarray([v.P for v in mesh.vertices]),axis=0)))
    motion=float(np.linalg.norm(np.asarray(q.solved_P)-r.solved_P)+span*np.linalg.norm(
        np.asarray(q.rotation_basis)-r.rotation_basis))
    if motion<=1.e-3*max(span,1.e-8):
        raise QualificationError("CANDIDATE_PIN_HOST_MOTION_NOT_OBSERVED")
    from dataclasses import replace
    return replace(prepared,measured_host_motion=motion)
