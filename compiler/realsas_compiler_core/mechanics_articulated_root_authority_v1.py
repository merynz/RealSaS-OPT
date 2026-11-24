from __future__ import annotations

"""Explicit articulated attachment on the canonical AXIS PART and MIRA skin.

The root must follow its host, but the held surface must be independently
articulable. Verify the actual existing solver, never rewrite its output.
Only a single-root, exclusive auxiliary PART is admitted in this version.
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
from .mechanics_control_solver_v1 import ControlTransformIRV1,solve_control_pose_v1,deform_mesh_lbs_v1
from .mechanics_rigid_socket_authority_v1 import _bary,_sha
from .mechanics_attachment_socket_runtime_v1 import verify_attachment_host_transport_v1

SCHEMA="RealSaS.Mechanics.ArticulatedRootDeclaration.v1"
ADMISSION="INDEPENDENT_DIRECTED_ARTICULATED_ROOT_AND_HELDOUT_TRANSPORT"
PART_AUTHORITY="AXIS_LEARNED_CAUSAL_PART_GROUP_PROPOSAL_NOT_SEMANTIC_TRUTH"


@dataclass(frozen=True)
class ArticulatedRootDeclarationV1:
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
    root_joint_id:str
    part_ordinal:int
    independent_evidence_sha256:str

    def declaration_hash(self):
        return content_sha256({"schema":SCHEMA,**asdict(self)})


@dataclass(frozen=True)
class CandidateArticulatedRootDeclarationV1:
    """Explicit runtime choice, not independent source contact or motion."""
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
    root_joint_id:str
    part_ordinal:int
    candidate_sha256:str
    anchor_event_index:int


@dataclass(frozen=True)
class PreparedArticulatedRootV1:
    declaration:ArticulatedRootDeclarationV1 | CandidateArticulatedRootDeclarationV1
    auxiliary_joint_ids:tuple[str,...]
    held_vertex_ids:tuple[str,...]
    host_probe_motion:float
    auxiliary_probe_motion:float
    relative_tolerance:float=1.e-4
    mode:str="ARTICULATED_ROOT"
    authority:str="INDEPENDENT_SOURCE_CONTACT"


def _proper_joint(j):
    R=np.asarray(j.rotation_basis,dtype=np.float64)
    p=np.asarray(j.solved_P,dtype=np.float64)
    if (R.shape!=(3,3) or p.shape!=(3,) or not np.isfinite(R).all()
        or not np.isfinite(p).all() or not np.allclose(R.T@R,np.eye(3),atol=1.e-6,rtol=0)
        or abs(np.linalg.det(R)-1.)>1.e-6
        or not np.allclose(j.scale,(1.,1.,1.),atol=1.e-8,rtol=0)):
        raise QualificationError("ARTICULATED_ROOT_NONRIGID_JOINT_TRANSFORM")
    return p,R


def _part_joints(rig,d):
    parents={j.canonical_joint_id:j.parent_canonical_joint_id for j in rig.joints}
    selected=set()
    other=set()
    for chain in rig.chains:
        if (chain.metadata.get("mechanical_part_ordinal")==d.part_ordinal
            and chain.metadata.get("mechanical_part_authority")==PART_AUTHORITY):
            selected.update(chain.canonical_joint_ids)
        else:
            other.update(chain.canonical_joint_ids)
    selected.discard(d.host_joint_id)
    if (len(selected)<2 or d.root_joint_id not in selected
        or parents.get(d.root_joint_id)!=d.host_joint_id
        or selected&other
        or selected&set(rig.metadata.get("predicted_anatomical_role_joint_ids_unqualified",{}).values())):
        raise QualificationError("ARTICULATED_ROOT_PART_OWNERSHIP")
    for j in selected-{d.root_joint_id}:
        if parents[j] not in selected:
            raise QualificationError("ARTICULATED_ROOT_PART_NOT_SINGLE_ROOT")
    return tuple(j.canonical_joint_id for j in rig.joints if j.canonical_joint_id in selected)


def prepare_articulated_root_v1(mesh,rig,skin,mechanics,*,declaration,
        trusted_contact_registry:Mapping,host_probe,auxiliary_probe):
    d=declaration
    if (not isinstance(d,ArticulatedRootDeclarationV1)
        or not isinstance(trusted_contact_registry,Mapping)):
        raise QualificationError("ARTICULATED_ROOT_DECLARATION_REQUIRED")
    if (not d.attachment_id or not _sha(d.independent_evidence_sha256)
        or type(d.part_ordinal) is not int or d.part_ordinal<0):
        raise QualificationError("ARTICULATED_ROOT_EVIDENCE_ADDRESS")
    row=trusted_contact_registry.get(d.independent_evidence_sha256)
    expected={"admission_status":ADMISSION,"declaration_sha256":d.declaration_hash(),
        "directed_contact_independently_verified":True,
        "heldout_host_and_auxiliary_motion_confirmed":True,
        "active_attachment_independently_declared":True,
        "generated_views_as_contact_truth":False}
    if not isinstance(row,Mapping) or any(
        (row.get(k) is not v if type(v) is bool else row.get(k)!=v)
        for k,v in expected.items()):
        raise QualificationError("ARTICULATED_ROOT_CONTACT_RECEIPT_REQUIRED")
    return _prepare_articulated_geometry_v1(mesh,rig,skin,mechanics,d,
        host_probe=host_probe,auxiliary_probe=auxiliary_probe,
        authority="INDEPENDENT_SOURCE_CONTACT")


def prepare_candidate_articulated_root_v1(mesh,rig,skin,mechanics,*,declaration,
        rig_receipt,skin_receipt,host_probe,auxiliary_probe):
    """Replay the neural candidate, then measure actual host and AUX motion.

    No source registry is minted. Geometry, PART ownership, actual LBS and
    the two independent control interventions remain mandatory.
    """
    from .mechanics_neural_attachment_candidates_v1 import replay_neural_attachment_candidates_v1
    d=declaration
    if (type(d) is not CandidateArticulatedRootDeclarationV1
        or not d.attachment_id or not _sha(d.candidate_sha256)
        or type(d.anchor_event_index) is not int or d.anchor_event_index<0
        or type(d.part_ordinal) is not int or d.part_ordinal<0):
        raise QualificationError("CANDIDATE_ARTICULATED_DECLARATION")
    replay=replay_neural_attachment_candidates_v1(
        mesh=mesh,rig=rig,skin=skin,rig_receipt=rig_receipt,skin_receipt=skin_receipt)
    rows=[row for row in replay["rows"] if row["anchor_event_index"]==d.anchor_event_index]
    if replay["candidate_hash"]!=d.candidate_sha256 or len(rows)!=1:
        raise QualificationError("CANDIDATE_ARTICULATED_REPLAY_ADDRESS")
    row=rows[0]
    support=row.get("structural_support",())
    if (row.get("canonical_anchor_id")!=d.anchor_id
        or row.get("joint_host_candidate")!=d.host_joint_id
        or row.get("articulated_part_candidates")!=[d.part_ordinal]
        or "EXCLUSIVE_AUXILIARY_PART_LBS" not in support
        or "COMMON_EXACT_JOINT_LBS" in support
        or row.get("attachment_qualified") is not False):
        raise QualificationError("CANDIDATE_ARTICULATED_AMBIGUOUS_MODE")
    for side,cid,fi,bary in (
        ("held",d.held_component_id,d.held_face_index,d.held_barycentric),
        ("holder",d.holder_component_id,d.holder_face_index,d.holder_barycentric)):
        s=row.get(side)
        if (not isinstance(s,Mapping) or s.get("component_id")!=cid
            or s.get("canonical_face_index")!=fi
            or tuple(s.get("barycentric",()))!=tuple(bary)):
            raise QualificationError("CANDIDATE_ARTICULATED_DIRECTED_ADDRESS_DRIFT")
    return _prepare_articulated_geometry_v1(mesh,rig,skin,mechanics,d,
        host_probe=host_probe,auxiliary_probe=auxiliary_probe,
        authority="COMPILER_RUNTIME_HYPOTHESIS_NOT_SOURCE_CONTACT")


def _prepare_articulated_geometry_v1(mesh,rig,skin,mechanics,d,*,
        host_probe,auxiliary_probe,authority):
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
        raise QualificationError("ARTICULATED_ROOT_LINEAGE_DRIFT")
    if (d.held_component_id==d.holder_component_id
        or any(type(i) is not int or not 0<=i<len(mesh.faces)
               for i in (d.held_face_index,d.holder_face_index))):
        raise QualificationError("ARTICULATED_ROOT_FACE_ADDRESS")
    verts={v.canonical_mesh_vertex_id:v for v in mesh.vertices}
    joints={j.canonical_joint_id:j for j in rig.joints}
    held=mesh.faces[d.held_face_index]; holder=mesh.faces[d.holder_face_index]
    for face,cid in ((held,d.held_component_id),(holder,d.holder_component_id)):
        if any(verts[v].component_id!=cid for v in face):
            raise QualificationError("ARTICULATED_ROOT_FACE_OWNER")
        a,b,c=(np.asarray(verts[v].P) for v in face)
        if np.linalg.norm(np.cross(b-a,c-a))<=1.e-14:
            raise QualificationError("ARTICULATED_ROOT_DEGENERATE_FACE")
    aux=_part_joints(rig,d)
    anchor=next((a for a in rig.attachment_anchors if a.canonical_anchor_id==d.anchor_id),None)
    if anchor is None or d.host_joint_id not in joints:
        raise QualificationError("ARTICULATED_ROOT_HOST_ANCHOR")
    root=np.asarray(joints[d.root_joint_id].P)
    span=float(np.linalg.norm(np.ptp(np.asarray([v.P for v in mesh.vertices]),axis=0)))
    tol=1.e-4*max(span,1.e-8)
    held_point=_bary(d.held_barycentric)@np.asarray([verts[v].P for v in held])
    holder_point=_bary(d.holder_barycentric)@np.asarray([verts[v].P for v in holder])
    rest_pose=solve_control_pose_v1(rig,())
    socket_bind=verify_attachment_host_transport_v1(rig,rest_pose,anchor_id=d.anchor_id,
        host_joint_id=d.host_joint_id,control_state=(),length_tolerance=tol)
    if (np.linalg.norm(root-socket_bind)>tol
        or np.linalg.norm(held_point-root)>tol or np.linalg.norm(holder_point-root)>tol):
        raise QualificationError("ARTICULATED_ROOT_REST_CONTACT_DRIFT")
    held_ids=tuple(v for v in verts if verts[v].component_id==d.held_component_id)
    held_set=set(held_ids); aux_set=set(aux)
    weights={r.canonical_mesh_vertex_id:r.influences for r in skin.rows}
    if set(weights)!=set(verts):
        raise QualificationError("ARTICULATED_ROOT_SKIN_COVERAGE")
    influenced=set()
    for vid,entries in weights.items():
        active={j for j,w in entries if w>0.}
        if vid in held_set:
            if not active.issubset(aux_set|{d.host_joint_id}):
                raise QualificationError("ARTICULATED_ROOT_FOREIGN_HELD_INFLUENCE")
            influenced.update(active&aux_set)
        elif active&aux_set:
            raise QualificationError("ARTICULATED_ROOT_AUXILIARY_INFLUENCE_LEAK")
    if len(influenced)<2 or any(tuple((j,w) for j,w in weights[v] if w>0.)
                                !=((d.host_joint_id,1.),) for v in holder):
        raise QualificationError("ARTICULATED_ROOT_SKIN_SUPPORT")
    prepared=PreparedArticulatedRootV1(d,aux,held_ids,0.,0.,authority=authority)
    # Probes are executable control inputs, not asserted success flags.
    for state in (host_probe,auxiliary_probe):
        if (not isinstance(state,tuple) or not 1<=len(state)<=32
            or any(not isinstance(x,ControlTransformIRV1) for x in state)):
            raise QualificationError("ARTICULATED_ROOT_PROBE_DOMAIN")
    base_pose=rest_pose
    base=deform_mesh_lbs_v1(mesh,rig,skin,base_pose)
    verify_articulated_root_frame_v1(mesh,rig,skin,base_pose,base,prepared,control_state=())
    def observe(state):
        pose=solve_control_pose_v1(rig,state)
        if any(not np.isfinite(v) or abs(v)>tol for _,v in pose.constraint_residuals):
            raise QualificationError("ARTICULATED_ROOT_PROBE_CONSTRAINT_RESIDUAL")
        deform=deform_mesh_lbs_v1(mesh,rig,skin,pose)
        verify_articulated_root_frame_v1(mesh,rig,skin,pose,deform,prepared,control_state=state)
        p,R=_proper_joint(next(j for j in pose.joints if j.canonical_joint_id==d.host_joint_id))
        ids={v:i for i,v in enumerate(deform.canonical_mesh_vertex_ids)}
        xyz=np.asarray(deform.positions)[[ids[v] for v in held_ids]]
        return p,R,(xyz-p)@R
    bp,bR,bx=observe(())
    hp,hR,hx=observe(host_probe)
    ap,aR,ax=observe(auxiliary_probe)
    host_motion=float(np.linalg.norm(hp-bp)+span*np.linalg.norm(hR-bR))
    aux_motion=float(np.max(np.linalg.norm(ax-bx,axis=-1)))
    host_relative_drift=float(np.max(np.linalg.norm(hx-bx,axis=-1)))
    if (host_motion<=10*tol or host_relative_drift>tol
        or np.linalg.norm(ap-bp)+span*np.linalg.norm(aR-bR)>tol
        or aux_motion<=10*tol):
        raise QualificationError("ARTICULATED_ROOT_INDEPENDENT_MOTION_NOT_OBSERVED")
    return PreparedArticulatedRootV1(d,aux,held_ids,host_motion,aux_motion,authority=authority)


def verify_articulated_root_frame_v1(mesh,rig,skin,pose,deform,prepared,*,control_state=None):
    d=prepared.declaration
    if (d.mesh_lineage_hash!=mesh.mesh_lineage_hash or d.rig_lineage_hash!=rig.rig_lineage_hash
        or d.skin_lineage_hash!=skin.skin_lineage_hash or pose.rig_lineage_hash!=rig.rig_lineage_hash
        or pose.control_program_hash!=rig.control_program_hash
        or (deform.mesh_lineage_hash,deform.rig_lineage_hash,deform.skin_lineage_hash)
           !=(mesh.mesh_lineage_hash,rig.rig_lineage_hash,skin.skin_lineage_hash)
        or tuple(deform.canonical_mesh_vertex_ids)!=tuple(v.canonical_mesh_vertex_id for v in mesh.vertices)):
        raise QualificationError("ARTICULATED_ROOT_FRAME_LINEAGE_DRIFT")
    rest=np.asarray([v.P for v in mesh.vertices],dtype=np.float64)
    actual=np.asarray(deform.positions,dtype=np.float64)
    if actual.shape!=rest.shape or not np.isfinite(actual).all():
        raise QualificationError("ARTICULATED_ROOT_FRAME_VERTEX_DOMAIN")
    ids={v.canonical_mesh_vertex_id:i for i,v in enumerate(mesh.vertices)}
    joints={j.canonical_joint_id:j for j in rig.joints}
    posed={j.canonical_joint_id:j for j in pose.joints}
    p,R=_proper_joint(posed[d.host_joint_id])
    q,_=_proper_joint(posed[d.root_joint_id])
    origin=np.asarray(joints[d.host_joint_id].P)
    target=p+R@(np.asarray(joints[d.root_joint_id].P)-origin)
    hi=[ids[v] for v in mesh.faces[d.held_face_index]]
    bi=[ids[v] for v in mesh.faces[d.holder_face_index]]
    hp=_bary(d.held_barycentric)@actual[hi]
    bp=_bary(d.holder_barycentric)@actual[bi]
    expected_holder=(rest[bi]-origin)@R.T+p
    residual=max(float(np.linalg.norm(q-target)),float(np.linalg.norm(hp-target)),
                 float(np.linalg.norm(bp-target)),
                 float(np.max(np.linalg.norm(actual[bi]-expected_holder,axis=-1))))
    span=float(np.linalg.norm(np.ptp(rest,axis=0)))
    tolerance=prepared.relative_tolerance*max(span,1.e-8)
    verify_attachment_host_transport_v1(rig,pose,anchor_id=d.anchor_id,
        host_joint_id=d.host_joint_id,control_state=control_state,length_tolerance=tolerance)
    if not np.isfinite(residual) or residual>tolerance:
        raise QualificationError("ARTICULATED_ROOT_FINAL_CONTACT_DRIFT")
    return residual
