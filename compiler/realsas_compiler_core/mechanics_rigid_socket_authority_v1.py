from __future__ import annotations

"""Conservative rigid socket admission for the existing canonical LBS solver.

A directed, independently attested contact is mandatory. Exact common joint
ownership is a sufficient (not necessary) structural condition. Runtime
checks actual final vertices, never overwrites them to manufacture a pass.
"""
from dataclasses import asdict,dataclass
from typing import Mapping
import numpy as np
from .hashing import content_sha256
from .types import QualificationError
from .canonical_mesh_ir_v1 import canonical_mesh_lineage_hash_v1,validate_canonical_mesh_domain_v1
from .canonical_rig_ir_v2 import canonical_rig_lineage_hash_v2,validate_canonical_rig_domain_v2
from .canonical_skin_ir_v2 import canonical_skin_lineage_hash_v2,validate_canonical_skin_domain_v2
from .canonical_mechanics_ir_v1 import canonical_mechanics_lineage_hash_v1
from .mechanics_live_runtime_v1 import _strict_lineage
from .mechanics_control_solver_v1 import solve_control_pose_v1,deform_mesh_lbs_v1
from .mechanics_attachment_socket_runtime_v1 import verify_attachment_host_transport_v1

SCHEMA="RealSaS.Mechanics.RigidSocketDeclaration.v1"
ADMISSION="INDEPENDENT_DIRECTED_RIGID_SOCKET_CONTACT_AND_HELDOUT_TRANSPORT"


@dataclass(frozen=True)
class RigidSocketDeclarationV1:
    attachment_id:str
    mesh_lineage_hash:str
    rig_lineage_hash:str
    skin_lineage_hash:str
    mechanics_lineage_hash:str
    held_component_id:str
    holder_component_id:str
    held_face_index:int
    holder_face_index:int
    held_barycentric:tuple[float,float,float]
    holder_barycentric:tuple[float,float,float]
    anchor_id:str
    host_joint_id:str
    independent_evidence_sha256:str

    def declaration_hash(self):
        return content_sha256({"schema":SCHEMA,**asdict(self)})


@dataclass(frozen=True)
class CandidateRigidSocketDeclarationV1:
    """Explicit selection of a replayed neural candidate, NOT source truth."""
    attachment_id:str
    mesh_lineage_hash:str
    rig_lineage_hash:str
    skin_lineage_hash:str
    mechanics_lineage_hash:str
    held_component_id:str
    holder_component_id:str
    held_face_index:int
    holder_face_index:int
    held_barycentric:tuple[float,float,float]
    holder_barycentric:tuple[float,float,float]
    anchor_id:str
    host_joint_id:str
    candidate_sha256:str
    anchor_event_index:int


@dataclass(frozen=True)
class PreparedRigidSocketV1:
    declaration:RigidSocketDeclarationV1 | CandidateRigidSocketDeclarationV1
    checked_vertex_ids:tuple[str,...]
    relative_tolerance:float=1.e-6
    mode:str="RIGID_SOCKET"
    authority:str="INDEPENDENT_SOURCE_CONTACT"


def _sha(x):
    return isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def _bary(x):
    a=np.asarray(x,dtype=np.float64)
    if a.shape!=(3,) or not np.isfinite(a).all() or np.any(a<0) or abs(a.sum()-1)>1.e-8:
        raise QualificationError("RIGID_SOCKET_BARYCENTRIC_INVALID")
    return a


def prepare_rigid_socket_v1(mesh,rig,skin,mechanics,*,declaration,
                            trusted_contact_registry:Mapping):
    d=declaration
    if not isinstance(d,RigidSocketDeclarationV1) or not isinstance(trusted_contact_registry,Mapping):
        raise QualificationError("RIGID_SOCKET_DECLARATION_REQUIRED")
    if not d.attachment_id or not _sha(d.independent_evidence_sha256):
        raise QualificationError("RIGID_SOCKET_EVIDENCE_ADDRESS")
    row=trusted_contact_registry.get(d.independent_evidence_sha256)
    expected={"admission_status":ADMISSION,
        "declaration_sha256":d.declaration_hash(),
        "directed_contact_independently_verified":True,
        "heldout_relative_transport_confirmed":True,
        "active_attachment_independently_declared":True,
        "generated_views_as_contact_truth":False}
    if not isinstance(row,Mapping) or any(
        (row.get(k) is not v if type(v) is bool else row.get(k)!=v)
        for k,v in expected.items()):
        raise QualificationError("RIGID_SOCKET_CONTACT_RECEIPT_REQUIRED")
    return _prepare_rigid_socket_geometry_v1(mesh,rig,skin,mechanics,d,
        authority="INDEPENDENT_SOURCE_CONTACT")


def prepare_candidate_rigid_socket_v1(mesh,rig,skin,mechanics,*,declaration,
                                      rig_receipt,skin_receipt):
    """Admit an explicit runtime hypothesis only after full candidate replay.

    No source-contact registry is minted. The same exact canonical contact,
    common skin and frame courts apply, and later frames must still pass.
    """
    from .mechanics_neural_attachment_candidates_v1 import replay_neural_attachment_candidates_v1
    d=declaration
    if (type(d) is not CandidateRigidSocketDeclarationV1 or not d.attachment_id
        or not _sha(d.candidate_sha256) or type(d.anchor_event_index) is not int
        or d.anchor_event_index<0):
        raise QualificationError("CANDIDATE_RIGID_SOCKET_DECLARATION")
    replay=replay_neural_attachment_candidates_v1(
        mesh=mesh,rig=rig,skin=skin,rig_receipt=rig_receipt,skin_receipt=skin_receipt)
    rows=[x for x in replay["rows"] if x["anchor_event_index"]==d.anchor_event_index]
    if replay["candidate_hash"]!=d.candidate_sha256 or len(rows)!=1:
        raise QualificationError("CANDIDATE_RIGID_SOCKET_REPLAY_ADDRESS")
    row=rows[0]
    if (row.get("canonical_anchor_id")!=d.anchor_id
        or row.get("joint_host_candidate")!=d.host_joint_id
        or "COMMON_EXACT_JOINT_LBS" not in row.get("structural_support",())
        or row.get("articulated_part_candidates")
        or row.get("attachment_qualified") is not False):
        raise QualificationError("CANDIDATE_RIGID_SOCKET_AMBIGUOUS_MODE")
    for side,cid,fi,bary in (
        ("held",d.held_component_id,d.held_face_index,d.held_barycentric),
        ("holder",d.holder_component_id,d.holder_face_index,d.holder_barycentric)):
        s=row.get(side)
        if (not isinstance(s,Mapping) or s.get("component_id")!=cid
            or s.get("canonical_face_index")!=fi
            or tuple(s.get("barycentric",()))!=tuple(bary)):
            raise QualificationError("CANDIDATE_RIGID_SOCKET_DIRECTED_ADDRESS_DRIFT")
    return _prepare_rigid_socket_geometry_v1(mesh,rig,skin,mechanics,d,
        authority="COMPILER_RUNTIME_HYPOTHESIS_NOT_SOURCE_CONTACT")


def _prepare_rigid_socket_geometry_v1(mesh,rig,skin,mechanics,d,*,authority):
    _strict_lineage(mesh,rig,skin,mechanics)
    validate_canonical_mesh_domain_v1(mesh)
    validate_canonical_rig_domain_v2(rig)
    validate_canonical_skin_domain_v2(skin)
    if (mesh.mesh_lineage_hash!=canonical_mesh_lineage_hash_v1(mesh)
        or rig.rig_lineage_hash!=canonical_rig_lineage_hash_v2(rig)
        or skin.skin_lineage_hash!=canonical_skin_lineage_hash_v2(skin)
        or mechanics.mechanics_lineage_hash!=canonical_mechanics_lineage_hash_v1(mechanics)
        or (d.mesh_lineage_hash,d.rig_lineage_hash,d.skin_lineage_hash,d.mechanics_lineage_hash)
          !=(mesh.mesh_lineage_hash,rig.rig_lineage_hash,skin.skin_lineage_hash,mechanics.mechanics_lineage_hash)):
        raise QualificationError("RIGID_SOCKET_CANONICAL_LINEAGE_DRIFT")
    if (d.held_component_id==d.holder_component_id
        or any(type(i) is not int or not 0<=i<len(mesh.faces)
               for i in (d.held_face_index,d.holder_face_index))):
        raise QualificationError("RIGID_SOCKET_DIRECTED_FACE_ADDRESS")
    vertices={v.canonical_mesh_vertex_id:v for v in mesh.vertices}
    held_face=mesh.faces[d.held_face_index]; holder_face=mesh.faces[d.holder_face_index]
    for face,comp in ((held_face,d.held_component_id),(holder_face,d.holder_component_id)):
        if any(vertices[i].component_id!=comp for i in face):
            raise QualificationError("RIGID_SOCKET_FACE_OWNER_DRIFT")
    for face,bary in ((held_face,d.held_barycentric),(holder_face,d.holder_barycentric)):
        _bary(bary)
        xyz=np.asarray([vertices[i].P for i in face])
        if np.linalg.norm(np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0]))<=1.e-14:
            raise QualificationError("RIGID_SOCKET_DEGENERATE_FACE")
    anchor=next((a for a in rig.attachment_anchors if a.canonical_anchor_id==d.anchor_id),None)
    if (anchor is None
        or d.host_joint_id not in {j.canonical_joint_id for j in rig.joints}):
        raise QualificationError("RIGID_SOCKET_HOST_JOINT_REQUIRED")
    checked=tuple(v.canonical_mesh_vertex_id for v in mesh.vertices
        if v.component_id==d.held_component_id or v.canonical_mesh_vertex_id in holder_face)
    skin_by={r.canonical_mesh_vertex_id:r for r in skin.rows}
    for vid in checked:
        r=skin_by.get(vid)
        if r is None or tuple((jid,w) for jid,w in r.influences if w>0)!=((d.host_joint_id,1.),):
            raise QualificationError("RIGID_SOCKET_COMMON_JOINT_OWNERSHIP_REQUIRED")
    prepared=PreparedRigidSocketV1(d,checked,authority=authority)
    pose=solve_control_pose_v1(rig,())
    span=float(np.linalg.norm(np.ptp(np.asarray([v.P for v in mesh.vertices]),axis=0)))
    tolerance=prepared.relative_tolerance*max(span,1.e-8)
    socket_bind=verify_attachment_host_transport_v1(rig,pose,anchor_id=d.anchor_id,
        host_joint_id=d.host_joint_id,control_state=(),length_tolerance=tolerance)
    # Common joint ownership preserves arbitrary separation. It does not
    # establish contact. Replay both declared barycentric points against
    # the same socket bind position, without moving any geometry.
    points=[_bary(b)@np.asarray([vertices[i].P for i in f],dtype=np.float64)
            for f,b in ((held_face,d.held_barycentric),(holder_face,d.holder_barycentric))]
    if max(float(np.linalg.norm(points[0]-points[1])),
           *(float(np.linalg.norm(p-socket_bind)) for p in points))>tolerance:
        raise QualificationError("RIGID_SOCKET_REST_CONTACT_DRIFT")
    verify_rigid_socket_frame_v1(mesh,rig,skin,pose,deform_mesh_lbs_v1(mesh,rig,skin,pose),prepared,control_state=())
    return prepared


def verify_rigid_socket_frame_v1(mesh,rig,skin,pose,deform,prepared,*,control_state=None):
    """Verify final held vertices and holder triangle in one proper SE(3)."""
    d=prepared.declaration
    if (d.mesh_lineage_hash!=mesh.mesh_lineage_hash or d.rig_lineage_hash!=rig.rig_lineage_hash
        or d.skin_lineage_hash!=skin.skin_lineage_hash or pose.rig_lineage_hash!=rig.rig_lineage_hash
        or pose.control_program_hash!=rig.control_program_hash
        or (deform.mesh_lineage_hash,deform.rig_lineage_hash,deform.skin_lineage_hash)
           !=(mesh.mesh_lineage_hash,rig.rig_lineage_hash,skin.skin_lineage_hash)
        or tuple(deform.canonical_mesh_vertex_ids)!=tuple(v.canonical_mesh_vertex_id for v in mesh.vertices)):
        raise QualificationError("RIGID_SOCKET_FRAME_LINEAGE_DRIFT")
    rest_joint=next(j for j in rig.joints if j.canonical_joint_id==d.host_joint_id)
    joint=next(j for j in pose.joints if j.canonical_joint_id==d.host_joint_id)
    R=np.asarray(joint.rotation_basis,dtype=np.float64)
    scale=np.asarray(joint.scale,dtype=np.float64)
    if (R.shape!=(3,3) or not np.isfinite(R).all()
        or not np.allclose(R.T@R,np.eye(3),atol=1.e-6,rtol=0)
        or abs(np.linalg.det(R)-1)>1.e-6
        or scale.shape!=(3,) or not np.allclose(scale,1.,atol=1.e-8,rtol=0)):
        raise QualificationError("RIGID_SOCKET_NONRIGID_HOST_TRANSFORM")
    rest=np.asarray([v.P for v in mesh.vertices],dtype=np.float64)
    actual=np.asarray(deform.positions,dtype=np.float64)
    if actual.shape!=rest.shape or not np.isfinite(actual).all():
        raise QualificationError("RIGID_SOCKET_FINAL_VERTEX_DOMAIN")
    ids={v.canonical_mesh_vertex_id:i for i,v in enumerate(mesh.vertices)}
    expected_ids=tuple(v.canonical_mesh_vertex_id for v in mesh.vertices
        if v.component_id==d.held_component_id or
        v.canonical_mesh_vertex_id in mesh.faces[d.holder_face_index])
    if (not expected_ids or prepared.checked_vertex_ids!=expected_ids
        or prepared.relative_tolerance!=1.e-6):
        raise QualificationError("RIGID_SOCKET_PREPARED_DOMAIN_DRIFT")
    indices=[ids[v] for v in prepared.checked_vertex_ids]
    expected=(rest[indices]-np.asarray(rest_joint.P))@R.T+np.asarray(joint.solved_P)
    residual=float(np.max(np.linalg.norm(actual[indices]-expected,axis=-1)))
    span=float(np.linalg.norm(np.ptp(rest,axis=0)))
    tolerance=prepared.relative_tolerance*max(span,1.e-8)
    verify_attachment_host_transport_v1(rig,pose,anchor_id=d.anchor_id,
        host_joint_id=d.host_joint_id,control_state=control_state,length_tolerance=tolerance)
    if not np.isfinite(residual) or residual>tolerance:
        raise QualificationError("RIGID_SOCKET_FINAL_RELATIVE_TRANSPORT_DRIFT")
    return residual
