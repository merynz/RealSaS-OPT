from __future__ import annotations

"""Declared cross-parent relative 6D attachment bridge, research only.

A link between two distinct joint-owned grips is NOT inferred from proximity
or body part names. It exists only when supplied as a typed runtime contract
and SHA-bound to the exact canonical rig and control program.

The relative transform is in attachment A's declared local frame; it can
represent a shared rigid prop, but DOES NOT prove real source coupling,
material stiffness, collisions or friction. No source truth is minted.
"""

from dataclasses import asdict, dataclass, field, replace
import math
from typing import Sequence

import numpy as np

from .canonical_rig_ir_v2 import CanonicalRigIRV2
from .mechanics_attachment_frames_v1 import _matrix
from .mechanics_control_solver_v1 import MechanicsPoseIRV1
from .types import QualificationError

Mat3 = tuple[tuple[float,float,float], ...]
Vec3 = tuple[float,float,float]


@dataclass(frozen=True)
class DeclaredRelativeAttachmentBridgeV1:
    bridge_id: str
    anchor_a_id: str
    anchor_b_id: str
    a_to_b_local_P: Vec3
    a_to_b_local_basis: Mat3
    declaration_evidence_id: str
    rig_lineage_hash: str
    control_program_hash: str


@dataclass(frozen=True)
class PreparedRelativeAttachmentBridgeV1:
    bridge_id: str
    anchor_a_id: str
    anchor_b_id: str
    parent_a_id: str
    parent_b_id: str
    local_a_P: np.ndarray
    local_b_P: np.ndarray
    local_a_basis: np.ndarray
    local_b_basis: np.ndarray
    a_to_b_local_P: np.ndarray
    a_to_b_local_basis: np.ndarray


@dataclass(frozen=True)
class RelativeAttachmentBridgeResidualV1:
    bridge_id: str
    anchor_a_id: str
    anchor_b_id: str
    expected_world_b_P: Vec3
    actual_world_b_P: Vec3
    expected_world_b_basis: Mat3
    actual_world_b_basis: Mat3
    position_residual_world: float
    orientation_residual_rad: float


@dataclass(frozen=True)
class RelativeAttachmentBridgeCourtV1:
    status: str
    residuals: tuple[RelativeAttachmentBridgeResidualV1, ...]
    max_position_residual_world: float
    max_orientation_residual_rad: float
    metadata: dict = field(default_factory=dict)


def _vector3(value: object, code: str) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (ValueError,TypeError) as exc:
        raise QualificationError(code) from exc
    if arr.shape!=(3,) or not np.isfinite(arr).all():
        raise QualificationError(code)
    return arr.copy()


def prepare_declared_relative_attachment_bridges_v1(
    rig: CanonicalRigIRV2,
    bridges: Sequence[DeclaredRelativeAttachmentBridgeV1],
    *,
    maximum_bridges: int = 16,
) -> tuple[PreparedRelativeAttachmentBridgeV1, ...]:
    if not isinstance(maximum_bridges,int) or not 1<=maximum_bridges<=64:
        raise QualificationError("RELATIVE_BRIDGE_RESOURCE_POLICY_INVALID")
    if not bridges or len(bridges)>maximum_bridges:
        raise QualificationError("RELATIVE_BRIDGE_COUNT_INVALID")
    anchors={a.canonical_anchor_id:a for a in rig.attachment_anchors}
    joint_ids={j.canonical_joint_id for j in rig.joints}
    if len(anchors)!=len(rig.attachment_anchors) or len(joint_ids)!=len(rig.joints):
        raise QualificationError("RELATIVE_BRIDGE_RIG_DUPLICATE_IDS")
    seen_bridges=set()
    seen_pairs=set()
    output=[]
    for row in bridges:
        if not isinstance(row,DeclaredRelativeAttachmentBridgeV1):
            raise QualificationError("RELATIVE_BRIDGE_TYPED_DECLARATION_REQUIRED")
        if (not row.bridge_id or not row.declaration_evidence_id
                or row.bridge_id in seen_bridges):
            raise QualificationError("RELATIVE_BRIDGE_DECLARATION_ID_INVALID")
        if (row.rig_lineage_hash!=rig.rig_lineage_hash
                or row.control_program_hash!=rig.control_program_hash):
            raise QualificationError("RELATIVE_BRIDGE_AUTHORITY_LINEAGE_DRIFT")
        a_id,b_id=row.anchor_a_id,row.anchor_b_id
        if a_id==b_id or a_id not in anchors or b_id not in anchors:
            raise QualificationError("RELATIVE_BRIDGE_ANCHOR_PAIR_INVALID")
        pair=tuple(sorted((a_id,b_id)))
        if pair in seen_pairs:
            raise QualificationError("RELATIVE_BRIDGE_DUPLICATE_PAIR")
        seen_pairs.add(pair)
        seen_bridges.add(row.bridge_id)
        a,b=anchors[a_id],anchors[b_id]
        pa,pb=a.parent_canonical_joint_id,b.parent_canonical_joint_id
        if (pa not in joint_ids or pb not in joint_ids
                or a.parent_canonical_control_id is not None
                or b.parent_canonical_control_id is not None):
            raise QualificationError("RELATIVE_BRIDGE_PARENT_NOT_EXECUTABLE")
        if pa==pb:
            raise QualificationError("RELATIVE_BRIDGE_SAME_PARENT_USE_RIGIDITY_COURT")
        if "local_basis" not in a.metadata or "local_basis" not in b.metadata:
            raise QualificationError("RELATIVE_BRIDGE_UNDECLARED_LOCAL_FRAME")
        output.append(PreparedRelativeAttachmentBridgeV1(
            bridge_id=row.bridge_id,anchor_a_id=a_id,anchor_b_id=b_id,
            parent_a_id=pa,parent_b_id=pb,
            local_a_P=_vector3(a.local_P,"RELATIVE_BRIDGE_LOCAL_POSITION_INVALID"),
            local_b_P=_vector3(b.local_P,"RELATIVE_BRIDGE_LOCAL_POSITION_INVALID"),
            local_a_basis=_matrix(
                a.metadata["local_basis"],"RELATIVE_BRIDGE_LOCAL_BASIS_INVALID",
            ),
            local_b_basis=_matrix(
                b.metadata["local_basis"],"RELATIVE_BRIDGE_LOCAL_BASIS_INVALID",
            ),
            a_to_b_local_P=_vector3(
                row.a_to_b_local_P,"RELATIVE_BRIDGE_DECLARED_OFFSET_INVALID",
            ),
            a_to_b_local_basis=_matrix(
                row.a_to_b_local_basis,"RELATIVE_BRIDGE_DECLARED_ROTATION_INVALID",
            ),
        ))
    return tuple(output)


def evaluate_declared_relative_attachment_bridges_v1(
    rig: CanonicalRigIRV2,
    pose: MechanicsPoseIRV1,
    bridges: Sequence[DeclaredRelativeAttachmentBridgeV1],
    *,
    position_tolerance_world: float = 1e-3,
    orientation_tolerance_rad: float = 1e-3,
) -> RelativeAttachmentBridgeCourtV1:
    for tol,code in (
        (position_tolerance_world,"RELATIVE_BRIDGE_POSITION_TOLERANCE_INVALID"),
        (orientation_tolerance_rad,"RELATIVE_BRIDGE_ORIENTATION_TOLERANCE_INVALID"),
    ):
        if not math.isfinite(float(tol)) or float(tol)<=0:
            raise QualificationError(code)
    if orientation_tolerance_rad>math.pi:
        raise QualificationError("RELATIVE_BRIDGE_ORIENTATION_TOLERANCE_INVALID")
    prepared=prepare_declared_relative_attachment_bridges_v1(rig,bridges)
    if (pose.rig_lineage_hash!=rig.rig_lineage_hash
            or pose.control_program_hash!=rig.control_program_hash):
        raise QualificationError("RELATIVE_BRIDGE_POSE_LINEAGE_DRIFT")
    posed={j.canonical_joint_id:j for j in pose.joints}
    if len(posed)!=len(pose.joints) or len(posed)!=len(rig.joints):
        raise QualificationError("RELATIVE_BRIDGE_POSE_JOINT_COVERAGE")
    output=[]
    for link in prepared:
        ja,jb=posed[link.parent_a_id],posed[link.parent_b_id]
        ra=_matrix(ja.rotation_basis,"RELATIVE_BRIDGE_POSE_ROTATION_INVALID")
        rb=_matrix(jb.rotation_basis,"RELATIVE_BRIDGE_POSE_ROTATION_INVALID")
        pa=_vector3(ja.solved_P,"RELATIVE_BRIDGE_POSE_POSITION_INVALID")
        pb=_vector3(jb.solved_P,"RELATIVE_BRIDGE_POSE_POSITION_INVALID")
        grip_a=pa+ra@link.local_a_P
        grip_b=pb+rb@link.local_b_P
        R_a=ra@link.local_a_basis
        R_b=rb@link.local_b_basis
        expected_P=grip_a+R_a@link.a_to_b_local_P
        expected_R=R_a@link.a_to_b_local_basis
        err_p=float(np.linalg.norm(grip_b-expected_P))
        err_R=math.acos(float(np.clip(
            (np.trace(expected_R.T@R_b)-1.)/2.,-1.,1.,
        )))
        output.append(RelativeAttachmentBridgeResidualV1(
            bridge_id=link.bridge_id,
            anchor_a_id=link.anchor_a_id,
            anchor_b_id=link.anchor_b_id,
            expected_world_b_P=tuple(map(float,expected_P)),
            actual_world_b_P=tuple(map(float,grip_b)),
            expected_world_b_basis=tuple(tuple(map(float,row)) for row in expected_R),
            actual_world_b_basis=tuple(tuple(map(float,row)) for row in R_b),
            position_residual_world=err_p,
            orientation_residual_rad=err_R,
        ))
    max_p=max((r.position_residual_world for r in output),default=0.)
    max_R=max((r.orientation_residual_rad for r in output),default=0.)
    return RelativeAttachmentBridgeCourtV1(
        status=("PASS_DECLARED_RELATIVE_BRIDGE_COURT"
                if max_p<=position_tolerance_world and max_R<=orientation_tolerance_rad
                else "FAIL_DECLARED_RELATIVE_BRIDGE_COURT"),
        residuals=tuple(output),max_position_residual_world=max_p,
        max_orientation_residual_rad=max_R,
        metadata={
            "rig_lineage_hash":rig.rig_lineage_hash,
            "control_program_hash":rig.control_program_hash,
            "authority":"EXPLICIT_RUNTIME_RELATIVE_ATTACHMENT_RESEARCH_ONLY",
            "independent_court_after_pose":True,
            "declared_coupling_does_not_prove_source_or_shared_object":True,
            "physical_contact_force_or_friction_claimed":False,
            "model_or_graphics_authority_minted":False,
        },
    )


__all__=[
    "DeclaredRelativeAttachmentBridgeV1",
    "PreparedRelativeAttachmentBridgeV1",
    "RelativeAttachmentBridgeResidualV1",
    "RelativeAttachmentBridgeCourtV1",
    "prepare_declared_relative_attachment_bridges_v1",
    "evaluate_declared_relative_attachment_bridges_v1",
]


def execute_declared_native_indexed_attachment_goals_v1(*,state_index,goals,solver_inputs,
        native_faces,native_bind_xyz,skin_indptr,skin_columns,skin_weights,
        expected_program_sha256=None):
    """Exact native indexed Compiler bridge to the existing affine goal solver.

    The caller supplies the current primary TRS state and explicit editor
    goals. Compact only addressed triangle corners, preserving original face
    identities in the receipt. No nearest transfer, M*, or new deform edge.
    The stable program hash binds the complete native row domain, explicit
    goal IDs/intervals and candidate control policy, excluding the current
    primary TRS. An optional expected pin rejects drift between calls.
    This is not yet the canonical ControllablePuppetSession dispatch.
    """
    import torch
    from models.rss_vnext.native_material_constraint_solver_v1 import execute_native_material_goal_program_v1
    if (type(goals) is not tuple or not 1<=len(goals)<=64 or type(solver_inputs) is not dict
        or {"faces","bind_xyz","skin"}&set(solver_inputs)):
        raise QualificationError("NATIVE_INDEXED_ATTACHMENT_INPUT_DOMAIN")
    v=native_bind_xyz;n=len(v);j=len(solver_inputs["parents"])
    f=native_faces;ip=skin_indptr;col=skin_columns;w=skin_weights
    if (v.shape!=(n,3) or f.ndim!=2 or f.shape[1]!=3 or f.dtype!=torch.long
        or ip.shape!=(n+1,) or ip.dtype!=torch.long or col.ndim!=1 or col.dtype!=torch.long or w.shape!=col.shape
        or int(ip[0])!=0 or int(ip[-1])!=len(col) or bool((ip[1:]<ip[:-1]).any())
        or any(x.device!=v.device for x in (f,ip,col,w)) or w.dtype!=v.dtype
        or bool(((f<0)|(f>=n)).any()) or bool(((col<0)|(col>=j)).any())
        or not bool(torch.isfinite(v).all() and torch.isfinite(w).all()) or bool((w<0).any())):
        raise QualificationError("NATIVE_INDEXED_ATTACHMENT_CSR_DOMAIN")
    if any(type(g) is not dict or set(g)!={"id","face_pair","barycentric","anchor_action",
            "target_local_gap","active_start","active_end"} or type(g["face_pair"]) is not tuple
            or len(g["face_pair"])!=2 or any(type(i) is not int for i in g["face_pair"])
            or not isinstance(g["barycentric"],torch.Tensor)
            or not isinstance(g["target_local_gap"],torch.Tensor) for g in goals):
        raise QualificationError("NATIVE_INDEXED_ATTACHMENT_GOAL_ROW_DOMAIN")
    face_ids=sorted({i for g in goals for i in g["face_pair"]})
    if not face_ids or any(type(i) is not int or not 0<=i<len(f) for i in face_ids):
        raise QualificationError("NATIVE_INDEXED_ATTACHMENT_FACE_DOMAIN")
    faces=f[face_ids];vertices,inv=torch.unique(faces.reshape(-1),sorted=True,return_inverse=True)
    skin=v.new_zeros((len(vertices),j))
    for i,k in enumerate(vertices.tolist()):
        lo,hi=int(ip[k]),int(ip[k+1]);c=col[lo:hi];weights=w[lo:hi]
        if not len(c) or c.unique().numel()!=len(c) or abs(float(weights.sum())-1.)>1e-5:
            raise QualificationError("NATIVE_INDEXED_ATTACHMENT_SKIN_ROW_DOMAIN")
        skin[i,c]=weights
    # Bind the exact native row domain, not the compact temporary solver
    # indices. Deliberately exclude the changing primary local TRS.
    from .hashing import content_sha256
    from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
    static_tensors=("inverse_bind","output_origin_offset","parent_control_frame_6d",
                    "reviewed_candidate_mask","lower_radians","upper_radians")
    program_fields=dict(schema="RealSaS.NativeIndexedAttachmentGoalProgram.v1",
        native_faces_sha256=tensor_sha256_v1(f),native_bind_xyz_sha256=tensor_sha256_v1(v),
        skin_indptr_sha256=tensor_sha256_v1(ip),skin_columns_sha256=tensor_sha256_v1(col),
        skin_weights_sha256=tensor_sha256_v1(w),parents=solver_inputs["parents"],
        free_actions=solver_inputs["free_actions"],
        tolerance=solver_inputs["tolerance"],max_iterations=solver_inputs.get("max_iterations",40),
        damping=solver_inputs.get("damping",1e-5),
        static_tensors={k:tensor_sha256_v1(solver_inputs[k]) for k in static_tensors},
        goals=[{**g,"barycentric":tensor_sha256_v1(g["barycentric"]),
                "target_local_gap":tensor_sha256_v1(g["target_local_gap"])} for g in goals])
    program_pin=content_sha256(program_fields)
    if expected_program_sha256 is not None and expected_program_sha256!=program_pin:
        raise QualificationError("NATIVE_INDEXED_ATTACHMENT_PROGRAM_LINEAGE_DRIFT")
    fm={v:i for i,v in enumerate(face_ids)}
    local=tuple({**g,"face_pair":tuple(fm[i] for i in g["face_pair"])} for g in goals)
    out=execute_native_material_goal_program_v1(state_index=state_index,goals=local,
        solver_inputs={**solver_inputs,"faces":inv.reshape(-1,3),"bind_xyz":v[vertices],"skin":skin})
    return {**out,"program_sha256":program_pin,"native_face_ids":tuple(face_ids),"native_vertex_ids":tuple(vertices.tolist()),
            "native_goal_face_pairs":tuple(g["face_pair"] for g in goals),
            "deform_graph_modified":False,"automatic_activation":False,"product_release_admission":False}


@dataclass(frozen=True)
class NativeAffineGoalIRV1:
    goal_id: str
    face_pair: tuple[int,int]  # exact canonical ordered face rows
    barycentric: tuple[Vec3,Vec3]
    anchor_joint_id: str
    target_local_gap: Vec3
    active_start: int
    active_end: int | None


@dataclass(frozen=True)
class NativeAffineGoalProgramIRV1:
    """Explicit editor policy; never a predicted or source-qualified contact."""
    mesh_lineage_hash: str
    rig_lineage_hash: str
    skin_lineage_hash: str
    goals: tuple[NativeAffineGoalIRV1,...]
    # Explicit parent-local candidate axes and numeric trial bounds.
    # Each row is (canonical joint ID, frame6d, lower rad, upper rad).
    free_rows: tuple[tuple[str,tuple[float,...],float,float],...]
    tolerance: float
    max_iterations: int = 40
    damping: float = 1e-5

    def to_dict(self):
        return asdict(self)


def native_affine_goal_program_sha256_v1(program):
    from .hashing import content_sha256
    if type(program) is not NativeAffineGoalProgramIRV1:
        raise QualificationError("NATIVE_AFFINE_EDITOR_PROGRAM_TYPE")
    return content_sha256(program.to_dict())


def validate_native_affine_editor_program_v1(mesh,rig,skin,program,*,expected_program_sha256):
    from .canonical_rig_ir_v2 import native_affine_bind_v2
    if (native_affine_goal_program_sha256_v1(program)!=expected_program_sha256
            or program.mesh_lineage_hash!=mesh.mesh_lineage_hash
            or program.rig_lineage_hash!=rig.rig_lineage_hash
            or program.skin_lineage_hash!=skin.skin_lineage_hash
            or rig.mesh_lineage_hash!=mesh.mesh_lineage_hash
            or skin.mesh_lineage_hash!=mesh.mesh_lineage_hash
            or skin.deform_structure_hash!=rig.deform_structure_hash):
        raise QualificationError("NATIVE_AFFINE_EDITOR_PROGRAM_LINEAGE_DRIFT")
    b=native_affine_bind_v2(rig)
    if b is None:raise QualificationError("NATIVE_AFFINE_EDITOR_BIND_REQUIRED")
    ids,parents,_,_,bind_ids,_=b;by={k:i for i,k in enumerate(ids)}
    if bind_ids!=tuple(v.canonical_mesh_vertex_id for v in mesh.vertices):
        raise QualificationError("NATIVE_AFFINE_EDITOR_BIND_VERTEX_ORDER")
    if (type(program.goals) is not tuple or not 1<=len(program.goals)<=64
            or type(program.free_rows) is not tuple or len(program.free_rows)>32
            or not math.isfinite(program.tolerance) or program.tolerance<=0
            or not math.isfinite(program.damping) or program.damping<=0
            or type(program.max_iterations) is not int or not 1<=program.max_iterations<=100):
        raise QualificationError("NATIVE_AFFINE_EDITOR_PROGRAM_POLICY")
    names=set()
    for g in program.goals:
        if (type(g) is not NativeAffineGoalIRV1 or type(g.goal_id) is not str or not g.goal_id.strip()
                or g.goal_id in names or type(g.face_pair) is not tuple or len(g.face_pair)!=2
                or g.face_pair[0]==g.face_pair[1] or any(type(k) is not int or not 0<=k<len(mesh.faces) for k in g.face_pair)
                or g.anchor_joint_id not in by or type(g.active_start) is not int or g.active_start<0
                or (g.active_end is not None and (type(g.active_end) is not int or g.active_end<=g.active_start))):
            raise QualificationError("NATIVE_AFFINE_EDITOR_GOAL_ADDRESS")
        beta=np.asarray(g.barycentric,dtype=np.float64);gap=np.asarray(g.target_local_gap,dtype=np.float64)
        if (beta.shape!=(2,3) or gap.shape!=(3,) or not np.isfinite(beta).all() or not np.isfinite(gap).all()
                or np.any(beta<0) or np.any(abs(beta.sum(-1)-1)>1e-6)):
            raise QualificationError("NATIVE_AFFINE_EDITOR_GOAL_BARYCENTRIC")
        names.add(g.goal_id)
    seen=set()
    for row in program.free_rows:
        if type(row) is not tuple or len(row)!=4:
            raise QualificationError("NATIVE_AFFINE_EDITOR_FREE_ROW")
        jid,frame,lo,hi=row
        if jid not in by or jid in seen or parents[by[jid]]<0:
            raise QualificationError("NATIVE_AFFINE_EDITOR_FREE_ACTION")
        a=np.asarray(frame,dtype=np.float64)
        if (a.shape!=(6,) or not np.isfinite(a).all() or np.linalg.norm(a[:3])<=1e-6
                or np.linalg.norm(np.cross(a[:3]/np.linalg.norm(a[:3]),a[3:]))<=1e-6
                or not math.isfinite(lo) or not math.isfinite(hi) or not -math.pi<=lo<=0<=hi<=math.pi or lo>=hi):
            raise QualificationError("NATIVE_AFFINE_EDITOR_FREE_AXIS")
        seen.add(jid)


def execute_native_affine_editor_program_v1(mesh,rig,skin,pose,program,*,state_index,expected_program_sha256):
    """Lower exact canonical address rows into the existing indexed bridge.

    No new solver, no constraint inference, no rigid-pose conversion. A HOLD
    raises before the caller can publish a corrected frame.
    """
    import torch
    from .mechanics_control_solver_v1 import _native_affine_execution_domain_v1
    validate_native_affine_editor_program_v1(mesh,rig,skin,program,expected_program_sha256=expected_program_sha256)
    ids,parents,ib,offset,vertices,indexed,bind_xyz=_native_affine_execution_domain_v1(mesh,rig,skin,pose)
    by={k:i for i,k in enumerate(ids)};vi={k:i for i,k in enumerate(vertices)};d=torch.float64
    def real(v):return torch.tensor(np.asarray(v,dtype=np.float64),dtype=d)
    frame=torch.zeros((len(ids),6),dtype=d);mask=torch.zeros(len(ids),dtype=torch.bool)
    free=[];lo=[];hi=[]
    for jid,basis,a,b in program.free_rows:
        k=by[jid];free.append(k);lo.append(a);hi.append(b);frame[k]=real(basis);mask[k]=True
    ip=[0];col=[];w=[]
    for row in indexed:
        for k,v in row:col.append(k);w.append(v)
        ip.append(len(col))
    goals=tuple(dict(id=g.goal_id,face_pair=g.face_pair,barycentric=real(g.barycentric),
        anchor_action=by[g.anchor_joint_id],target_local_gap=real(g.target_local_gap),
        active_start=g.active_start,active_end=g.active_end) for g in program.goals)
    out=execute_declared_native_indexed_attachment_goals_v1(state_index=state_index,goals=goals,
        solver_inputs=dict(parents=parents,translation=real(pose.translation),rotation6d=real(pose.rotation6d),
            logscale=real(pose.logscale),inverse_bind=real(ib),output_origin_offset=real(offset),
            parent_control_frame_6d=frame,reviewed_candidate_mask=mask,free_actions=tuple(free),
            lower_radians=real(lo),upper_radians=real(hi),tolerance=program.tolerance,
            max_iterations=program.max_iterations,damping=program.damping),
        native_faces=torch.tensor([[vi[k] for k in f] for f in mesh.faces],dtype=torch.long),
        native_bind_xyz=real(bind_xyz),skin_indptr=torch.tensor(ip,dtype=torch.long),
        skin_columns=torch.tensor(col,dtype=torch.long),skin_weights=real(w))
    if out["status"] not in ("PASS_DIAGNOSTIC_GOAL","PASS_PRIMARY_POSE_NO_ACTIVE_GOAL"):
        raise QualificationError("NATIVE_AFFINE_EDITOR_GOAL_HOLD:"+out["status"])
    corrected=replace(pose,rotation6d=tuple(tuple(row) for row in out["rotation6d"].tolist()))
    receipt=dict(program_sha256=expected_program_sha256,indexed_program_sha256=out["program_sha256"],
        state_index=state_index,status=out["status"],goal_ids=out["goal_ids"],active_goal_ids=out["active_goal_ids"],
        final_pair_residual_l2=tuple(out["final_pair_residual_l2"].tolist()) if "final_pair_residual_l2" in out else (),
        source_constraint_qualified=False,product_release_admission=False)
    return corrected,receipt
