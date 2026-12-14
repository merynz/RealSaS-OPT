from __future__ import annotations

"""Deterministic Mechanics execution for CanonicalRigIR.v2 control programs.

AXIS decides *what* the rig/control/constraint program is. Compiler qualification
checks that the program is legal. This module is the execution semantics: given a
runtime control pose, solve the deform-joint pose and apply CanonicalSkin via LBS.
It contains no learned inference and never changes the canonical rig topology.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence
from types import MappingProxyType
import math

import numpy as np

from .canonical_mesh_ir_v1 import CanonicalMeshIR
from .canonical_rig_ir_v2 import CanonicalRigIRV2, NATIVE_AFFINE_BIND_KEY_V2, native_affine_bind_v2
from .canonical_skin_ir_v2 import CanonicalSkinIRV2
from .rig_constraint_schema_v1 import validate_rig_constraint_operator_v1
from .types import QualificationError

Json = dict[str, Any]
Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]  # w,x,y,z
Mat3 = tuple[Vec3, Vec3, Vec3]


@dataclass(frozen=True)
class ControlTransformIRV1:
    canonical_control_id: str
    translation: Vec3 = (0.0, 0.0, 0.0)
    rotation_quat_wxyz: Quat = (1.0, 0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class SolvedJointTransformIRV1:
    canonical_joint_id: str
    rest_P: Vec3
    solved_P: Vec3
    rotation_basis: Mat3
    scale: Vec3 = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class MechanicsPoseIRV1:
    joints: tuple[SolvedJointTransformIRV1, ...]
    rig_lineage_hash: str
    control_program_hash: str
    constraint_residuals: tuple[tuple[str, float], ...] = ()
    metadata: Json = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class NativeAffineMechanicsPoseIRV1:
    """Exact parent-local TRS command, not a lossy SolvedJointTransform projection."""
    joint_ids: tuple[str,...]
    translation: tuple[Vec3,...]
    rotation6d: tuple[tuple[float,...],...]
    logscale: tuple[Vec3,...]
    rig_lineage_hash: str
    control_program_hash: str

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def constraint_residuals(self):
        # No implicit legacy constraint execution.
        return ()


@dataclass(frozen=True)
class DeformedMeshIRV1:
    canonical_mesh_vertex_ids: tuple[str, ...]
    positions: tuple[Vec3, ...]
    mesh_lineage_hash: str
    skin_lineage_hash: str
    rig_lineage_hash: str
    metadata: Json = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _v3(value: Sequence[float], code: str) -> np.ndarray:
    out = np.asarray(tuple(map(float, value)), dtype=np.float64)
    if out.shape != (3,) or not np.isfinite(out).all():
        raise QualificationError(code)
    return out


def _quat_matrix(value: Sequence[float]) -> np.ndarray:
    q = np.asarray(tuple(map(float, value)), dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise QualificationError("MECHANICS_CONTROL_QUAT_INVALID")
    n = float(np.linalg.norm(q))
    if n <= 1e-12:
        raise QualificationError("MECHANICS_CONTROL_QUAT_DEGENERATE")
    w, x, y, z = q / n
    return np.asarray([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w,     2*x*z + 2*y*w],
        [2*x*y + 2*z*w,     1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w,     2*y*z + 2*x*w,     1 - 2*x*x - 2*y*y],
    ], dtype=np.float64)


def _normalize(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        if fallback is None:
            raise QualificationError("MECHANICS_VECTOR_DEGENERATE")
        f = np.asarray(fallback, dtype=np.float64)
        fn = float(np.linalg.norm(f))
        if fn <= 1e-12:
            raise QualificationError("MECHANICS_FALLBACK_VECTOR_DEGENERATE")
        return f / fn
    return v / n


def _minimal_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = _normalize(a)
    b = _normalize(b)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-10:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-10:
        trial = np.asarray((1.0, 0.0, 0.0))
        if abs(float(np.dot(a, trial))) > 0.9:
            trial = np.asarray((0.0, 1.0, 0.0))
        axis = _normalize(np.cross(a, trial))
        return _axis_angle(axis, math.pi)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    vx = np.asarray([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
    return np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = _normalize(axis)
    x, y, z = axis
    c, s = math.cos(float(angle)), math.sin(float(angle))
    C = 1.0 - c
    return np.asarray([
        [c + x*x*C, x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s, c + y*y*C, y*z*C - x*s],
        [z*x*C - y*s, z*y*C + x*s, c + z*z*C],
    ], dtype=np.float64)


def _blend_rotation_basis(current: np.ndarray, target: np.ndarray, weight: float) -> np.ndarray:
    """Shortest-arc SO(3) interpolation; never snap a partially weighted rig.

    For an exact 180-degree difference, choose a deterministic eigen-axis.
    The result remains a proper orthonormal basis instead of a linear matrix
    blend, which would shrink or shear canonical skinning transforms.
    """
    if weight <= 0.0:
        return current.copy()
    if weight >= 1.0:
        return target.copy()
    relative = target @ current.T
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    angle = math.acos(cosine)
    if angle <= 1e-10:
        return current.copy()
    if math.pi - angle < 1e-5:
        eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (relative + relative.T))
        axis = eigenvectors[:, int(np.argmax(eigenvalues))]
        # Deterministic sign across equivalent 180-degree axes.
        dominant = int(np.argmax(np.abs(axis)))
        if axis[dominant] < 0:
            axis = -axis
    else:
        axis = np.asarray((
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ), dtype=np.float64) / (2.0 * math.sin(angle))
    return _axis_angle(axis, angle * weight) @ current


def _control_world_transforms(rig: CanonicalRigIRV2, authored: Mapping[str, ControlTransformIRV1]):
    controls = {c.canonical_control_id: c for c in rig.controls}
    unknown = set(authored) - set(controls)
    if unknown:
        raise QualificationError("MECHANICS_CONTROL_STATE_UNKNOWN:" + ",".join(sorted(unknown)))
    memo: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    visiting: set[str] = set()

    def solve(cid: str):
        if cid in memo:
            return memo[cid]
        if cid in visiting:
            raise QualificationError("MECHANICS_CONTROL_PARENT_CYCLE")
        visiting.add(cid)
        c = controls[cid]
        state = authored.get(cid, ControlTransformIRV1(cid))
        t = _v3(state.translation, "MECHANICS_CONTROL_TRANSLATION_INVALID")
        r = _quat_matrix(state.rotation_quat_wxyz)
        s = _v3(state.scale, "MECHANICS_CONTROL_SCALE_INVALID")
        if np.any(s <= 0.0):
            raise QualificationError("MECHANICS_CONTROL_SCALE_NONPOSITIVE")
        local_rest = _v3(c.rest_P, "MECHANICS_CONTROL_REST_INVALID")
        local_p = local_rest + t
        parent = c.parent_canonical_control_id
        if parent is None:
            world_p, world_r, world_s = local_p, r, s
        else:
            if parent not in controls:
                raise QualificationError("MECHANICS_CONTROL_PARENT_UNKNOWN")
            pp, pr, ps = solve(parent)
            parent_rest = _v3(controls[parent].rest_P, "MECHANICS_CONTROL_PARENT_REST_INVALID")
            relative = local_p - parent_rest
            world_p = pp + pr @ (relative * ps)
            world_r = pr @ r
            world_s = ps * s
        visiting.remove(cid)
        memo[cid] = (world_p, world_r, world_s)
        return memo[cid]

    for cid in controls:
        solve(cid)
    return memo


def control_world_transforms_v1(
    rig: CanonicalRigIRV2,
    control_transforms: Sequence[ControlTransformIRV1] = (),
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Resolve the exact Mechanics parent-control world transforms for editors.

    This shares the real solver authority. The editor must never guess a child
    handle's world position from rest+local delta when a parent is rotated or
    non-uniformly scaled. Returned arrays are ephemeral, not canonical data.
    """
    authored = {state.canonical_control_id: state for state in control_transforms}
    if len(authored) != len(control_transforms):
        raise QualificationError("MECHANICS_CONTROL_STATE_DUPLICATE")
    return _control_world_transforms(rig, authored)


def _rigid_reference_rotation_v1(value):
    R=np.asarray(value,dtype=np.float64)
    if (R.shape!=(3,3) or not np.isfinite(R).all()
            or not np.allclose(R.T@R,np.eye(3),atol=1e-6,rtol=0)
            or abs(float(np.linalg.det(R))-1.)>1e-6):
        raise QualificationError("REFERENCE_CONTROL_ROTATION_DOMAIN")
    return R


def _rotation_quat_wxyz_v1(R):
    # Largest component branch, stable also near pi. Input already proper.
    scores=np.array([1+np.trace(R),1+2*R[0,0]-np.trace(R),
        1+2*R[1,1]-np.trace(R),1+2*R[2,2]-np.trace(R)])
    k=int(np.argmax(scores))
    s=2.*math.sqrt(max(float(scores[k]),0.))
    if s<=1e-12:
        raise QualificationError("REFERENCE_CONTROL_QUAT_DOMAIN")
    if k==0:
        q=np.array([s/4,(R[2,1]-R[1,2])/s,(R[0,2]-R[2,0])/s,(R[1,0]-R[0,1])/s])
    elif k==1:
        q=np.array([(R[2,1]-R[1,2])/s,s/4,(R[0,1]+R[1,0])/s,(R[0,2]+R[2,0])/s])
    elif k==2:
        q=np.array([(R[0,2]-R[2,0])/s,(R[0,1]+R[1,0])/s,s/4,(R[1,2]+R[2,1])/s])
    else:
        q=np.array([(R[1,0]-R[0,1])/s,(R[0,2]+R[2,0])/s,(R[1,2]+R[2,1])/s,s/4])
    q/=np.linalg.norm(q)
    return tuple(map(float,q))


def reconstruct_rigid_reference_control_state_v1(rig,*,world_frames,tolerance):
    """Inverse of existing unit-scale control hierarchy; exact ID coverage.

    This is an explicit target replay, not an IK solve or new authored
    control program. No nearest joint or fabricated local orientation.
    """
    if not math.isfinite(tolerance) or tolerance<=0:
        raise QualificationError("REFERENCE_CONTROL_TOLERANCE")
    controls={c.canonical_control_id:c for c in rig.controls}
    if len(controls)!=len(rig.controls) or set(world_frames)!=set(controls):
        raise QualificationError("REFERENCE_CONTROL_COVERAGE")
    target={k:(_v3(p,"REFERENCE_CONTROL_POINT_DOMAIN"),_rigid_reference_rotation_v1(R))
            for k,(p,R) in world_frames.items()}
    rows=[]
    for cid,c in controls.items():
        p,R=target[cid]
        b=_v3(c.rest_P,"REFERENCE_CONTROL_REST_DOMAIN")
        parent=c.parent_canonical_control_id
        if parent is None:
            t=p-b; local=R
        else:
            if parent not in controls:
                raise QualificationError("REFERENCE_CONTROL_PARENT_DOMAIN")
            pp,pr=target[parent]
            pb=_v3(controls[parent].rest_P,"REFERENCE_CONTROL_REST_DOMAIN")
            t=pr.T@(p-pp)-(b-pb)
            local=pr.T@R
        rows.append(ControlTransformIRV1(cid,tuple(map(float,t)),
            _rotation_quat_wxyz_v1(local)))
    state=tuple(rows)
    actual=control_world_transforms_v1(rig,state)
    for cid,(p,R) in target.items():
        q,S,scale=actual[cid]
        if (np.linalg.norm(p-q)>tolerance or np.linalg.norm(R-S)>tolerance
                or not np.allclose(scale,1.,atol=1e-12,rtol=0)):
            raise QualificationError("REFERENCE_CONTROL_WORLD_REPLAY_HOLD")
    return state


def evaluate_rigid_reference_program_v1(rig,*,world_frames,joint_targets,limits):
    """Execute the actual declared solver, independently compare joint
    world positions, rest-relative rotations and constraint residuals.
    A successful replay is one measured pose, not global IK feasibility.
    """
    names={"control_replay","joint_position","joint_rotation_frobenius","constraint_residual"}
    if (not isinstance(limits,Mapping) or set(limits)!=names
            or any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in limits.values())):
        raise QualificationError("REFERENCE_PROGRAM_LIMITS")
    if not rig.joints or set(joint_targets)!={j.canonical_joint_id for j in rig.joints}:
        raise QualificationError("REFERENCE_PROGRAM_JOINT_COVERAGE")
    targets={k:(_v3(p,"REFERENCE_JOINT_POINT_DOMAIN"),_rigid_reference_rotation_v1(R))
            for k,(p,R) in joint_targets.items()}
    state=reconstruct_rigid_reference_control_state_v1(rig,world_frames=world_frames,
        tolerance=limits["control_replay"])
    pose=solve_control_pose_v1(rig,state)
    if set(targets)!={j.canonical_joint_id for j in pose.joints}:
        raise QualificationError("REFERENCE_PROGRAM_SOLVED_JOINT_COVERAGE")
    pos=rot=0.
    for j in pose.joints:
        p,R=targets[j.canonical_joint_id]
        if not np.allclose(j.scale,1.,atol=1e-8,rtol=0):
            raise QualificationError("REFERENCE_PROGRAM_NONRIGID_SOLVER_HOLD")
        pos=max(pos,float(np.linalg.norm(np.asarray(j.solved_P)-p)))
        rot=max(rot,float(np.linalg.norm(_rigid_reference_rotation_v1(j.rotation_basis)-R)))
    constraint_ids=[k for k,_ in pose.constraint_residuals]
    if (len(set(constraint_ids))!=len(constraint_ids)
            or set(constraint_ids)!={c.canonical_constraint_id for c in rig.constraints}):
        raise QualificationError("REFERENCE_PROGRAM_CONSTRAINT_RESIDUAL_COVERAGE")
    values=[float(v) for _,v in pose.constraint_residuals]
    if any(not math.isfinite(v) or v<0 for v in values):
        raise QualificationError("REFERENCE_PROGRAM_CONSTRAINT_RESIDUAL_DOMAIN")
    errors=dict(joint_position=pos,joint_rotation_frobenius=rot,constraint_residual=max(values,default=0.))
    from .mechanics_declared_dof_court_v1 import measure_rigid_declared_dof_v1
    dof=measure_rigid_declared_dof_v1(rig,pose,position_tolerance=limits["joint_position"],
        rotation_tolerance=limits["joint_rotation_frobenius"])
    evidence=pose.metadata["constraint_execution_evidence"]
    operators_pass=all(e["committed_position_error_world"]<=limits["constraint_residual"]
        and e["committed_rotation_error_frobenius"]<=limits["joint_rotation_frobenius"]
        and e["committed_scale_error"]<=limits["joint_rotation_frobenius"]
        and (e["aim_direction_defined"] is not False)
        and (e["operator"]!="AIM" or e["weight"]<1. or
             (e["aim_target_error_rad"] is not None and
              2.*math.sqrt(2.)*math.sin(e["aim_target_error_rad"]/2.)<=limits["joint_rotation_frobenius"]))
        for e in evidence)
    passed=(all(v<=limits[k] for k,v in errors.items()) and
            dof["status"]=="PASS_MEASURED_RIGID_DECLARED_DOF" and operators_pass)
    return dict(state=state,pose=pose,errors=errors,declared_dof_measurement=dof,
        constraint_execution_evidence=evidence,ordered_constraint_postconditions_passed=operators_pass,
        status="PASS_MEASURED_REFERENCE_PROGRAM" if passed else "FAIL_MEASURED_REFERENCE_PROGRAM",
        global_ik_feasibility_certified=False,attachment_qualified=False,compiler_admission=False)


def _fabrik(
    rest: list[np.ndarray],
    current: list[np.ndarray],
    target: np.ndarray,
    *,
    max_stretch: float,
    iterations: int = 24,
    tolerance: float = 1e-5,
) -> tuple[list[np.ndarray], float]:
    if len(current) < 2:
        return current, float(np.linalg.norm(current[-1] - target))
    lengths = [float(np.linalg.norm(rest[i+1] - rest[i])) for i in range(len(rest)-1)]
    if any(x <= 1e-10 for x in lengths):
        raise QualificationError("MECHANICS_IK_ZERO_LENGTH_SEGMENT")
    root = current[0].copy()
    distance = float(np.linalg.norm(target - root))
    total = float(sum(lengths))
    stretch = max(1.0, float(max_stretch))
    if distance > total * stretch:
        direction = _normalize(target - root)
        scale = stretch
        out = [root]
        for length in lengths:
            out.append(out[-1] + direction * length * scale)
        return out, float(np.linalg.norm(out[-1] - target))
    if distance > total:
        # bounded stretch just enough to reach target.
        scale = min(stretch, distance / total)
        lengths = [x * scale for x in lengths]
    out = [p.copy() for p in current]
    for _ in range(max(1, int(iterations))):
        out[-1] = target.copy()
        for i in range(len(out)-2, -1, -1):
            direction = _normalize(out[i] - out[i+1], rest[i] - rest[i+1])
            out[i] = out[i+1] + direction * lengths[i]
        out[0] = root.copy()
        for i in range(len(out)-1):
            direction = _normalize(out[i+1] - out[i], rest[i+1] - rest[i])
            out[i+1] = out[i] + direction * lengths[i]
        if float(np.linalg.norm(out[-1] - target)) <= tolerance:
            break
    return out, float(np.linalg.norm(out[-1] - target))


def _apply_pole(points: list[np.ndarray], pole: np.ndarray, weight: float) -> list[np.ndarray]:
    if len(points) < 3 or weight <= 0.0:
        return points
    root, end = points[0], points[-1]
    axis = end - root
    axis_n = float(np.linalg.norm(axis))
    if axis_n <= 1e-10:
        return points
    axis = axis / axis_n
    pole_vec = pole - root
    pole_plane = pole_vec - axis * float(np.dot(pole_vec, axis))
    if float(np.linalg.norm(pole_plane)) <= 1e-10:
        return points
    pole_dir = _normalize(pole_plane)
    # A single rotation about the root-end axis preserves EVERY segment
    # length, including interior-interior segments of long chains. Independent
    # pole angles for each interior joint silently alter those lengths.
    # Use the first nondegenerate radial as the declared bend reference.
    for point in points[1:-1]:
        rel=point-root
        radial=rel-axis*float(np.dot(rel,axis))
        if float(np.linalg.norm(radial))<=1e-10:continue
        current_dir=_normalize(radial)
        cross=float(np.dot(axis,np.cross(current_dir,pole_dir)))
        dot=float(np.clip(np.dot(current_dir,pole_dir),-1.,1.))
        angle=math.atan2(cross,dot)*min(max(float(weight),0.),1.)
        R=_axis_angle(axis,angle)
        return [root.copy()]+[root+R@(p-root) for p in points[1:-1]]+[end.copy()]
    return points


def _transport_chain_solution_v1(ids,rest,pos,desired,rotations,scales,children,weight):
    """Commit achieved chain points AND coherent rest-relative skin frames.

    Preserve prior twist by applying only the swing needed to align the
    previously authored (scaled) rest segment to the achieved segment.
    Terminal inherits the last swing; explicit later operators can override.
    Off-chain descendants follow their nearest solved ancestor once, using
    its incremental rigid motion. No new joint/control or source inference.
    Segment length changes remain positional (not invented scale DOFs).
    """
    if weight<=0.:return
    before={j:pos[j].copy() for j in ids}
    achieved={j:before[j]*(1.-weight)+p*weight for j,p in zip(ids,desired)}
    I=np.eye(3,dtype=np.float64);one=np.ones(3,dtype=np.float64)
    corrections={}
    last=I
    for i,j in enumerate(ids):
        prior=rotations.get(j,I)
        if i+1<len(ids):
            child=ids[i+1]
            # Compare to the actual rest-world affine skin transform, not
            # a stale previous point direction after another constraint.
            source=prior@((rest[child]-rest[j])*scales.get(j,one))
            target=achieved[child]-achieved[j]
            if min(float(np.linalg.norm(source)),float(np.linalg.norm(target)))>1e-10:
                last=_minimal_rotation(source,target)
            else:
                last=I
        corrections[j]=last
        rotations[j]=last@prior
        pos[j]=achieved[j]
    chain=set(ids)
    for j in ids:
        correction=corrections[j]
        # Nested chain roots are not transported twice.
        queue=[c for c in children[j] if c not in chain]
        while queue:
            c=queue.pop()
            if c in chain:continue
            pos[c]=achieved[j]+correction@(pos[c]-before[j])
            rotations[c]=correction@rotations.get(c,I)
            queue.extend(children[c])


@dataclass(frozen=True, eq=False)
class PreparedArticulationGraphV1:
    """Session-local execution plan, never a new canonical authority.

    Rest arrays have immutable byte backing. The graph is bound to the exact
    frozen rig object; a replacement revision requires a new preparation.
    Mutable constraint parameters still go through the original runtime gate.
    """
    rig: CanonicalRigIRV2
    joint_by: Mapping
    rest: Mapping
    children: Mapping
    direct_rows: tuple
    chain_by: Mapping


def _immutable_vec3(v, code):
    return np.frombuffer(_v3(v,code).astype(np.float64).tobytes(),dtype=np.float64)


def prepare_articulation_graph_v1(rig: CanonicalRigIRV2) -> PreparedArticulationGraphV1:
    joint_by={j.canonical_joint_id:j for j in rig.joints}
    if not joint_by or len(joint_by)!=len(rig.joints):
        raise QualificationError("MECHANICS_RIG_JOINT_DOMAIN_INVALID")
    rest={jid:_immutable_vec3(j.P,"MECHANICS_JOINT_REST_INVALID") for jid,j in joint_by.items()}
    children={jid:[] for jid in joint_by}
    roots=[]
    for jid,j in joint_by.items():
        parent=j.parent_canonical_joint_id
        if parent is None:roots.append(jid)
        elif parent not in joint_by:
            raise QualificationError("MECHANICS_JOINT_PARENT_UNKNOWN")
        else:children[parent].append(jid)
    depths={};order=[];queue=[(j,0) for j in reversed(roots)]
    while queue:
        jid,depth=queue.pop()
        if jid in depths:raise QualificationError("MECHANICS_JOINT_PARENT_CYCLE")
        depths[jid]=depth;order.append(jid)
        queue.extend((child,depth+1) for child in reversed(children[jid]))
    if len(order)!=len(joint_by):
        raise QualificationError("MECHANICS_JOINT_PARENT_CYCLE")
    direct=[(i,c) for i,c in enumerate(rig.controls)
        if c.control_kind in {"GLOBAL","ROOT","FK","SOCKET_CONTROL"}]
    for _,c in direct:
        if any(jid not in joint_by for jid in c.target_canonical_joint_ids):
            raise QualificationError("MECHANICS_CONTROL_TARGET_UNKNOWN")
    direct.sort(key=lambda pair:(min((depths[j] for j in pair[1].target_canonical_joint_ids),
        default=10**9),pair[0]))
    # Each direct write is a complete rest-relative overwrite. Only the
    # latest writer at any ancestor survives, including overlapping targets.
    # Propagate its execution rank once instead of storing every subtree.
    local_rank={}
    control_rest=[]
    for rank,(_,c) in enumerate(direct):
        control_rest.append(_immutable_vec3(c.rest_P,"MECHANICS_CONTROL_REST_INVALID"))
        for jid in c.target_canonical_joint_ids:local_rank[jid]=rank
    winning={}
    rows=[]
    for jid in order:
        parent=joint_by[jid].parent_canonical_joint_id
        rank=max(local_rank.get(jid,-1),winning.get(parent,-1))
        winning[jid]=rank
        if rank>=0:
            cid=direct[rank][1].canonical_control_id
            rel=_immutable_vec3(rest[jid]-control_rest[rank],"MECHANICS_JOINT_REST_INVALID")
            rows.append((jid,cid,rel))
    return PreparedArticulationGraphV1(rig,MappingProxyType(joint_by),
        MappingProxyType(rest),MappingProxyType({j:tuple(c) for j,c in children.items()}),
        tuple(rows),MappingProxyType({c.canonical_chain_id:c for c in rig.chains}))


def solve_control_pose_v1(
    rig: CanonicalRigIRV2,
    control_transforms: Sequence[ControlTransformIRV1] = (),
    *, prepared_articulation: PreparedArticulationGraphV1 | None = None,
) -> MechanicsPoseIRV1:
    if NATIVE_AFFINE_BIND_KEY_V2 in rig.metadata:
        raise QualificationError("MECHANICS_NATIVE_AFFINE_EXPLICIT_POSE_REQUIRED")
    if prepared_articulation is not None and (type(prepared_articulation) is not PreparedArticulationGraphV1
            or prepared_articulation.rig is not rig):
        raise QualificationError("MECHANICS_PREPARED_ARTICULATION_RIG_DRIFT")
    joint_by = (prepared_articulation.joint_by if prepared_articulation is not None
                else {j.canonical_joint_id: j for j in rig.joints})
    if len(joint_by) != len(rig.joints) or not joint_by:
        raise QualificationError("MECHANICS_RIG_JOINT_DOMAIN_INVALID")
    authored = {x.canonical_control_id: x for x in control_transforms}
    if len(authored) != len(control_transforms):
        raise QualificationError("MECHANICS_CONTROL_STATE_DUPLICATE")
    cw = _control_world_transforms(rig, authored)

    rest = (prepared_articulation.rest if prepared_articulation is not None else
        {jid: _v3(j.P, "MECHANICS_JOINT_REST_INVALID") for jid, j in joint_by.items()})
    pos = {jid: p.copy() for jid, p in rest.items()}
    explicit_rot: dict[str, np.ndarray] = {}
    explicit_scale: dict[str, np.ndarray] = {}

    if prepared_articulation is not None:
        for jid,cid,rel in prepared_articulation.direct_rows:
            world_p,world_r,world_s=cw[cid]
            pos[jid]=world_p+world_r@(rel*world_s)
            explicit_rot[jid]=world_r
            explicit_scale[jid]=world_s.copy()
        chain_by=prepared_articulation.chain_by
        children=prepared_articulation.children
    else:
        # Direct animator controls apply rigid transforms to the entire declared
        # deform subtree. Earlier V1 logic moved only target joints, tearing the
        # chain and making ROOT/FK drags physically inconsistent.
        #
        # Sort shallow-to-deep by joint hierarchy, NOT source declaration order:
        # an explicitly declared child FK overrides the parent transform only in
        # its own subtree; unaffected siblings remain under their parent.
        children: dict[str, list[str]] = {jid: [] for jid in joint_by}
        for joint in rig.joints:
            parent = joint.parent_canonical_joint_id
            if parent is not None:
                if parent not in joint_by:
                    raise QualificationError("MECHANICS_JOINT_PARENT_UNKNOWN")
                children[parent].append(joint.canonical_joint_id)
        depths: dict[str, int] = {}
        visiting: set[str] = set()

        def depth(jid: str) -> int:
            if jid in depths:
                return depths[jid]
            if jid in visiting:
                raise QualificationError("MECHANICS_JOINT_PARENT_CYCLE")
            visiting.add(jid)
            parent = joint_by[jid].parent_canonical_joint_id
            level = 0 if parent is None else depth(parent) + 1
            visiting.remove(jid)
            depths[jid] = level
            return level

        for jid in joint_by:
            depth(jid)

        def subtree(jid: str) -> tuple[str, ...]:
            if jid not in joint_by:
                raise QualificationError("MECHANICS_CONTROL_TARGET_UNKNOWN")
            result: list[str] = []
            queue = [jid]
            while queue:
                current = queue.pop()
                result.append(current)
                queue.extend(children[current])
            return tuple(result)

        direct_controls = [
            (index, control)
            for index, control in enumerate(rig.controls)
            if control.control_kind in {"GLOBAL", "ROOT", "FK", "SOCKET_CONTROL"}
        ]
        direct_controls.sort(
            key=lambda pair: (
                min((depth(jid) for jid in pair[1].target_canonical_joint_ids), default=10**9),
                pair[0],
            )
        )
        # Control effect is a transform of rest-local coordinates, as defined by
        # the declared control transform hierarchy. Do not infer a new rig.
        for _, control in direct_controls:
            cid = control.canonical_control_id
            world_p, world_r, world_s = cw[cid]
            rest_c = _v3(control.rest_P, "MECHANICS_CONTROL_REST_INVALID")
            reached: set[str] = set()
            for root_id in control.target_canonical_joint_ids:
                for jid in subtree(root_id):
                    if jid in reached:
                        continue
                    reached.add(jid)
                    rel = rest[jid] - rest_c
                    pos[jid] = world_p + world_r @ (rel * world_s)
                    explicit_rot[jid] = world_r
                    explicit_scale[jid] = world_s.copy()

        chain_by = {c.canonical_chain_id: c for c in rig.chains}
    residuals: list[tuple[str, float]] = []
    # Capture the weighted write of each ordered operator before a later
    # operator can invalidate it. Keep dimensionless rotation/scale evidence
    # separate from world-length endpoint residuals.
    committed={}
    for constraint in rig.constraints:
        validate_rig_constraint_operator_v1(
            operator_id=constraint.operator_id,
            input_control_count=len(constraint.input_canonical_control_ids),
            output_joint_count=len(constraint.output_canonical_joint_ids),
            has_chain=constraint.canonical_chain_id is not None,
            parameters=constraint.parameters,
        )
        inputs = [cw[cid] for cid in constraint.input_canonical_control_ids]
        weight = float(constraint.parameters.get("p0", 1.0))
        weight = min(max(weight, 0.0), 1.0)
        op = constraint.operator_id
        if op == "IK":
            chain = chain_by[str(constraint.canonical_chain_id)]
            ids = list(chain.canonical_joint_ids)
            if len(ids) < 2:
                raise QualificationError("MECHANICS_IK_CHAIN_TOO_SHORT")
            target = inputs[0][0]
            max_stretch = max(1.0, float(constraint.parameters.get("p2", 1.0)))
            solved, residual = _fabrik(
                [rest[jid] for jid in ids], [pos[jid] for jid in ids], target,
                max_stretch=max_stretch,
            )
            if len(inputs) > 1:
                pole_weight = float(constraint.parameters.get("p1", 1.0))
                solved = _apply_pole(solved, inputs[1][0], pole_weight)
                residual = float(np.linalg.norm(solved[-1] - target))
            _transport_chain_solution_v1(ids,rest,pos,solved,explicit_rot,explicit_scale,children,weight)
            # Record an achieved endpoint, never the pre-weight FABRIK result.
            residuals.append((constraint.canonical_constraint_id, float(np.linalg.norm(pos[ids[-1]] - target))))
        elif op in {"COPY_TRANSFORM", "FOLLOW"}:
            target_p, target_r, target_s = inputs[0]
            for jid in constraint.output_canonical_joint_ids:
                if jid not in pos:
                    raise QualificationError("MECHANICS_CONSTRAINT_OUTPUT_UNKNOWN")
                alpha = weight if op == "FOLLOW" else 1.0
                pos[jid] = pos[jid] * (1.0 - alpha) + target_p * alpha
                if alpha > 0.0:
                    explicit_rot[jid] = _blend_rotation_basis(
                        explicit_rot.get(jid, np.eye(3, dtype=np.float64)),
                        target_r, alpha,
                    )
                    explicit_scale[jid] = (
                        explicit_scale.get(jid, np.ones(3, dtype=np.float64))
                        * (1.0 - alpha) + target_s * alpha
                    )
            if alpha>0.:
                committed[constraint.canonical_constraint_id]={
                    j:(pos[j].copy(),explicit_rot[j].copy(),explicit_scale[j].copy())
                    for j in constraint.output_canonical_joint_ids}
            residuals.append((constraint.canonical_constraint_id, 0.0))
        elif op == "AIM":
            target_p = inputs[0][0]
            for jid in constraint.output_canonical_joint_ids:
                direction = target_p - pos[jid]
                frame = next((f for f in rig.local_frames if f.canonical_joint_id == jid), None)
                if frame is None:
                    raise QualificationError("MECHANICS_AIM_FRAME_MISSING")
                rest_axis = np.asarray(frame.basis[0], dtype=np.float64)
                if weight > 0.0 and float(np.linalg.norm(direction)) > 1e-10:
                    aimed = _minimal_rotation(rest_axis, direction)
                    explicit_rot[jid] = _blend_rotation_basis(
                        explicit_rot.get(jid, np.eye(3, dtype=np.float64)),
                        aimed, weight,
                    )
            if weight>0.:
                committed[constraint.canonical_constraint_id]={
                    j:(None,explicit_rot[j].copy() if j in explicit_rot else None,None)
                    for j in constraint.output_canonical_joint_ids}
            residuals.append((constraint.canonical_constraint_id, 0.0))
        elif op == "STRETCH":
            chain = chain_by[str(constraint.canonical_chain_id)]
            ids = list(chain.canonical_joint_ids)
            target = inputs[0][0]
            root = pos[ids[0]].copy()
            rest_lengths = [float(np.linalg.norm(rest[ids[i+1]] - rest[ids[i]])) for i in range(len(ids)-1)]
            total = sum(rest_lengths)
            if total <= 1e-10:
                raise QualificationError("MECHANICS_STRETCH_CHAIN_DEGENERATE")
            ratio = float(np.linalg.norm(target - root)) / total
            max_ratio = max(1.0, float(constraint.parameters.get("p1", 1.5)))
            ratio = min(max(ratio, 1.0), max_ratio)
            direction = _normalize(target - root, rest[ids[-1]] - rest[ids[0]])
            # STRETCH weight is an influence on the entire solved chain,
            # not only the extension ratio. Otherwise p0=0 still straightens
            # a bent limb and silently changes the puppet.
            desired = [root]
            cursor = root
            for length in rest_lengths:
                cursor = cursor + direction * length * ratio
                desired.append(cursor.copy())
            _transport_chain_solution_v1(ids,rest,pos,desired,explicit_rot,explicit_scale,children,weight)
            residuals.append((constraint.canonical_constraint_id, float(np.linalg.norm(pos[ids[-1]] - target))))
        else:  # schema validator should make this unreachable.
            raise QualificationError(f"MECHANICS_OPERATOR_UNREACHABLE:{op}")

    # A later constraint can alter an earlier chain. Report achieved residuals
    # from the final assembled pose, not intermediate solver states. These are
    # target-distance measurements; they do not assert global multi-IK feasibility.
    for index, constraint in enumerate(rig.constraints):
        if constraint.operator_id in {"IK", "STRETCH"}:
            chain = chain_by[str(constraint.canonical_chain_id)]
            effector = chain.canonical_joint_ids[-1]
            target = cw[constraint.input_canonical_control_ids[0]][0]
            residuals[index] = (
                constraint.canonical_constraint_id,
                float(np.linalg.norm(pos[effector] - target)),
            )

    # Derive a stable rotation for every deform joint from rest->solved child
    # direction unless a direct/constraint rotation already exists.
    if prepared_articulation is not None:
        children=prepared_articulation.children
    else:
        children = {jid: [] for jid in joint_by}
        for joint in rig.joints:
            if joint.parent_canonical_joint_id is not None:
                children[joint.parent_canonical_joint_id].append(joint.canonical_joint_id)
    solved_rows: list[SolvedJointTransformIRV1] = []
    for joint in rig.joints:
        jid = joint.canonical_joint_id
        rotation = explicit_rot.get(jid)
        if rotation is None and children[jid]:
            child = children[jid][0]
            a = rest[child] - rest[jid]
            b = pos[child] - pos[jid]
            rotation = _minimal_rotation(a, b) if float(np.linalg.norm(b)) > 1e-10 else np.eye(3)
        if rotation is None:
            parent = joint.parent_canonical_joint_id
            rotation = explicit_rot.get(parent, np.eye(3)) if parent is not None else np.eye(3)
        solved_rows.append(SolvedJointTransformIRV1(
            canonical_joint_id=jid,
            rest_P=tuple(map(float, rest[jid])),
            solved_P=tuple(map(float, pos[jid])),
            rotation_basis=tuple(tuple(float(v) for v in row) for row in rotation),
            scale=tuple(float(v) for v in explicit_scale.get(
                jid, np.ones(3, dtype=np.float64)
            )),
        ))
    by={j.canonical_joint_id:j for j in solved_rows}
    frames={f.canonical_joint_id:f for f in rig.local_frames}
    evidence=[]
    for index,c in enumerate(rig.constraints):
        cid=c.canonical_constraint_id
        weight=1. if c.operator_id=="COPY_TRANSFORM" else min(max(float(c.parameters.get("p0",1.)),0.),1.)
        p_error=r_error=s_error=0.;aim_error=None;defined=True
        for jid,(p,R,S) in committed.get(cid,{}).items():
            row=by[jid];actual_R=np.asarray(row.rotation_basis)
            if p is not None:p_error=max(p_error,float(np.linalg.norm(np.asarray(row.solved_P)-p)))
            if R is not None:r_error=max(r_error,float(np.linalg.norm(actual_R-R)))
            if S is not None:s_error=max(s_error,float(np.linalg.norm(np.asarray(row.scale)-S)))
            if c.operator_id=="AIM":
                direction=cw[c.input_canonical_control_ids[0]][0]-np.asarray(row.solved_P)
                axis=actual_R@np.asarray(frames[jid].basis[0])
                if min(np.linalg.norm(direction),np.linalg.norm(axis))<=1e-10:
                    defined=False
                else:
                    rad=math.acos(float(np.clip(np.dot(_normalize(axis),_normalize(direction)),-1.,1.)))
                    aim_error=max(aim_error or 0.,rad)
        if c.operator_id in {"COPY_TRANSFORM","FOLLOW"}:
            residuals[index]=(cid,p_error)
        evidence.append(dict(constraint_id=cid,operator=c.operator_id,weight=weight,
            endpoint_or_position_residual_world=residuals[index][1],
            committed_position_error_world=p_error,committed_rotation_error_frobenius=r_error,
            committed_scale_error=s_error,aim_target_error_rad=aim_error,
            aim_direction_defined=defined if c.operator_id=="AIM" and weight>0. else None))
    return MechanicsPoseIRV1(
        joints=tuple(solved_rows),
        rig_lineage_hash=rig.rig_lineage_hash,
        control_program_hash=rig.control_program_hash,
        constraint_residuals=tuple(residuals),
        metadata={
            "authority": "MECHANICS_CONSTRAINT_EXECUTION",
            "rig_program_mutated": False,
            "learned_inference_performed": False,
            "solver_family": "DIRECT_CONTROL_PLUS_FABRIK_V1",
            "constraint_execution_evidence":evidence,
            "global_constraint_feasibility_certified":False,
        },
    )


def replay_native_affine_surface_v1(*,parents,translation,rotation6d,logscale,
        inverse_bind,output_origin_offset,bind_xyz,skin_rows):
    """Exact full native surface with bounded dense tiles of existing LBS owner.

    skin_rows are explicit ordered (action index, weight) rows. No M*, nearest,
    top-k, normalization, rotation projection or source motion inference.
    """
    import torch
    from models.rss_vnext.native_local_trs_pose_v1 import native_local_trs_skin_matrices_v1
    from models.rss_vnext.animation_ready_mesh import posed_lbs_from_joint_matrices
    j=len(parents);x=np.asarray(bind_xyz,dtype=np.float64);n=len(x)
    if (not 1<=n<=524288 or x.shape!=(n,3) or not np.isfinite(x).all()
            or not 1<=j<=4096 or len(skin_rows)!=n):
        raise QualificationError("MECHANICS_NATIVE_AFFINE_SURFACE_DOMAIN")
    T,R,S,I,O=(torch.as_tensor(np.asarray(a,dtype=np.float64),dtype=torch.float64)
               for a in (translation,rotation6d,logscale,inverse_bind,output_origin_offset))
    if T.shape!=(j,3) or R.shape!=(j,6) or S.shape!=(j,3) or O.shape!=(3,) or not bool(torch.isfinite(O).all()):
        raise QualificationError("MECHANICS_NATIVE_AFFINE_POSE_DOMAIN")
    with torch.no_grad():
        matrices=native_local_trs_skin_matrices_v1(parents,T,R,S,I)
        out=[];tile=min(8192,max(1,1048576//j))
        for start in range(0,n,tile):
            rows=skin_rows[start:start+tile];weight=torch.zeros((len(rows),j),dtype=torch.float64)
            rr=[];cc=[];ww=[]
            for k,row in enumerate(rows):
                seen=set();total=0.
                for a,w in row:
                    if type(a) is not int or not 0<=a<j or a in seen or not math.isfinite(w) or w<0:
                        raise QualificationError("MECHANICS_NATIVE_AFFINE_SKIN_ROW")
                    seen.add(a);total+=w;rr.append(k);cc.append(a);ww.append(w)
                if abs(total-1.)>1e-6:
                    raise QualificationError("MECHANICS_NATIVE_AFFINE_SKIN_SIMPLEX")
            weight[rr,cc]=torch.tensor(ww,dtype=torch.float64)
            vertices=torch.as_tensor(x[start:start+len(rows)],dtype=torch.float64)
            out.append((posed_lbs_from_joint_matrices(vertices[None],weight[None],matrices[None,None])[0,0]+O).numpy())
        xyz=np.concatenate(out,axis=0)
    if not np.isfinite(xyz).all():
        raise QualificationError("MECHANICS_NATIVE_AFFINE_SURFACE_NUMERIC")
    return xyz


def _native_affine_execution_domain_v1(mesh,rig,skin,pose):
    from .canonical_mesh_ir_v1 import canonical_mesh_lineage_hash_v1,validate_canonical_mesh_domain_v1
    from .canonical_skin_ir_v2 import canonical_skin_lineage_hash_v2,validate_canonical_skin_domain_v2
    binding=native_affine_bind_v2(rig)
    if (binding is None or type(pose) is not NativeAffineMechanicsPoseIRV1
            or pose.rig_lineage_hash!=rig.rig_lineage_hash
            or pose.control_program_hash!=rig.control_program_hash
            or rig.mesh_lineage_hash!=mesh.mesh_lineage_hash
            or skin.mesh_lineage_hash!=mesh.mesh_lineage_hash
            or skin.deform_structure_hash!=rig.deform_structure_hash
            or mesh.mesh_lineage_hash!=canonical_mesh_lineage_hash_v1(mesh)
            or skin.skin_lineage_hash!=canonical_skin_lineage_hash_v2(skin)):
        raise QualificationError("MECHANICS_NATIVE_AFFINE_PARENT_DRIFT")
    validate_canonical_mesh_domain_v1(mesh);validate_canonical_skin_domain_v2(skin)
    ids,parents,ib,offset,bind_vertex_ids,bind_xyz=binding
    if type(pose.joint_ids) is not tuple or pose.joint_ids!=ids:
        raise QualificationError("MECHANICS_NATIVE_AFFINE_ACTION_ORDER")
    for field,width in ((pose.translation,3),(pose.rotation6d,6),(pose.logscale,3)):
        if (type(field) is not tuple or len(field)!=len(ids) or
                any(type(row) is not tuple or len(row)!=width or
                    any(type(v) not in (float,int) or not math.isfinite(v) for v in row) for row in field)):
            raise QualificationError("MECHANICS_NATIVE_AFFINE_IMMUTABLE_POSE_DOMAIN")
    by={k:i for i,k in enumerate(ids)}
    vertices=tuple(v.canonical_mesh_vertex_id for v in mesh.vertices)
    if vertices!=bind_vertex_ids:
        raise QualificationError("MECHANICS_NATIVE_AFFINE_BIND_VERTEX_ORDER")
    rows={r.canonical_mesh_vertex_id:r.influences for r in skin.rows}
    if set(rows)!=set(vertices) or any(j not in by for row in rows.values() for j,_ in row):
        raise QualificationError("MECHANICS_NATIVE_AFFINE_SKIN_ADDRESS")
    indexed=tuple(tuple((by[j],float(w)) for j,w in rows[v]) for v in vertices)
    return ids,parents,ib,offset,vertices,indexed,bind_xyz


def _deform_native_affine_mesh_v1(mesh,rig,skin,pose):
    from .hashing import content_sha256
    ids,parents,ib,offset,vertices,indexed,bind_xyz=_native_affine_execution_domain_v1(mesh,rig,skin,pose)
    xyz=replay_native_affine_surface_v1(parents=parents,translation=pose.translation,
        rotation6d=pose.rotation6d,logscale=pose.logscale,inverse_bind=ib,output_origin_offset=offset,
        bind_xyz=bind_xyz,skin_rows=indexed)
    return DeformedMeshIRV1(vertices,tuple(tuple(map(float,row)) for row in xyz),
        mesh.mesh_lineage_hash,skin.skin_lineage_hash,rig.rig_lineage_hash,
        metadata={"deformation_method":"NATIVE_AFFINE_TRS_INDEXED_LBS",
            "native_affine_bind_sha256":content_sha256(rig.metadata[NATIVE_AFFINE_BIND_KEY_V2]),
            "native_affine_pose_sha256":content_sha256(pose.to_dict()),
            "visual_rebind_performed":False,"product_release_admission":False})


def deform_mesh_lbs_v1(
    mesh: CanonicalMeshIR,
    rig: CanonicalRigIRV2,
    skin: CanonicalSkinIRV2,
    pose: MechanicsPoseIRV1 | NativeAffineMechanicsPoseIRV1,
) -> DeformedMeshIRV1:
    if rig.mesh_lineage_hash != mesh.mesh_lineage_hash or skin.mesh_lineage_hash != mesh.mesh_lineage_hash:
        raise QualificationError("MECHANICS_LBS_MESH_LINEAGE_DRIFT")
    if skin.deform_structure_hash != rig.deform_structure_hash:
        raise QualificationError("MECHANICS_LBS_DEFORM_STRUCTURE_DRIFT")
    if pose.rig_lineage_hash != rig.rig_lineage_hash:
        raise QualificationError("MECHANICS_LBS_RIG_LINEAGE_DRIFT")
    if NATIVE_AFFINE_BIND_KEY_V2 in rig.metadata or isinstance(pose,NativeAffineMechanicsPoseIRV1):
        return _deform_native_affine_mesh_v1(mesh,rig,skin,pose)
    joint_pose = {j.canonical_joint_id: j for j in pose.joints}
    rest_joint = {j.canonical_joint_id: _v3(j.P, "MECHANICS_LBS_JOINT_REST_INVALID") for j in rig.joints}
    skin_rows = {r.canonical_mesh_vertex_id: r for r in skin.rows}
    if len(skin_rows) != len(mesh.vertices):
        raise QualificationError("MECHANICS_LBS_SKIN_COVERAGE_DRIFT")
    out: list[Vec3] = []
    ids: list[str] = []
    for vertex in mesh.vertices:
        vid = str(vertex.canonical_mesh_vertex_id)
        row = skin_rows.get(vid)
        if row is None:
            raise QualificationError("MECHANICS_LBS_SKIN_VERTEX_MISSING")
        v = _v3(vertex.P, "MECHANICS_LBS_VERTEX_INVALID")
        result = np.zeros(3, dtype=np.float64)
        total = 0.0
        for jid, weight in row.influences:
            w = float(weight)
            if jid not in joint_pose or jid not in rest_joint:
                raise QualificationError("MECHANICS_LBS_SKIN_JOINT_UNKNOWN")
            jp = joint_pose[jid]
            R = np.asarray(jp.rotation_basis, dtype=np.float64)
            if R.shape != (3, 3) or not np.isfinite(R).all():
                raise QualificationError("MECHANICS_LBS_ROTATION_INVALID")
            scale = _v3(jp.scale, "MECHANICS_LBS_SCALE_INVALID")
            if np.any(scale <= 0.0):
                raise QualificationError("MECHANICS_LBS_SCALE_NONPOSITIVE")
            solved_p = _v3(jp.solved_P, "MECHANICS_LBS_SOLVED_JOINT_INVALID")
            # Pose scale is part of the joint's deformation transform, not
            # merely its endpoint translation. Apply it to local rest offsets
            # before rotation so ROOT/FK nonuniform scale survives LBS.
            transformed = solved_p + R @ ((v - rest_joint[jid]) * scale)
            result += w * transformed
            total += w
        if abs(total - 1.0) > 1e-6 or not np.isfinite(result).all():
            raise QualificationError("MECHANICS_LBS_RESULT_INVALID")
        ids.append(vid)
        out.append(tuple(map(float, result)))
    return DeformedMeshIRV1(
        canonical_mesh_vertex_ids=tuple(ids),
        positions=tuple(out),
        mesh_lineage_hash=mesh.mesh_lineage_hash,
        skin_lineage_hash=skin.skin_lineage_hash,
        rig_lineage_hash=rig.rig_lineage_hash,
        metadata={
            "deformation_method": "LINEAR_BLEND_SKINNING",
            "joint_scale_consumed": True,
            "mechanical_mesh_authority_preserved": True,
            "visual_rebind_performed": False,
        },
    )


__all__ = [
    "ControlTransformIRV1", "DeformedMeshIRV1", "MechanicsPoseIRV1",
    "SolvedJointTransformIRV1", "NativeAffineMechanicsPoseIRV1", "replay_native_affine_surface_v1",
    "deform_mesh_lbs_v1", "solve_control_pose_v1",
    "control_world_transforms_v1", "PreparedArticulationGraphV1", "prepare_articulation_graph_v1",
    "reconstruct_rigid_reference_control_state_v1", "evaluate_rigid_reference_program_v1",
]
