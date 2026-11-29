from __future__ import annotations

"""Explicit canonical surface-particle XPBD, distinct from secondary bone XPBD.

Authority: canonical TESSA mesh + primary MIRA-skinned vertex positions.
An editor/Compiler-qualified *face selection* and pinned vertex IDs choose the
simulation domain. Source segmentation, proximity, and PartVerse labels do NOT
authorize dynamics or reveal physical material parameters.

The solver applies XPBD stretch/shear (triangle edges), opposite-vertex bend,
and triangle-area constraints with per-substep Lagrange multipliers. Plane and static sphere
contacts are explicit world runtime policies. Joint-attached spheres are
explicit canonical-joint contact proxies, interpolated across fixed steps. The solver modifies ONLY
vertex positions of the existing DeformedMeshIRV1 and retains the original
mesh/face addresses and the primary Mechanics pose.

Optional discrete point-triangle and edge-edge self-contact are resolved by
the same canonical surface particles. This is not swept CCD and it does not
resolve face-face coplanar overlaps, tearing, self-contact friction, dihedral calibrated
bending or source material coefficients. Static/dynamic Coulomb corrections
for declared world and joint sphere contacts remain optional runtime policy.
"""

from dataclasses import asdict, dataclass, field, replace
from types import MappingProxyType
import math
from collections import deque
from collections.abc import Mapping as ABCMapping
from typing import Any, Mapping

import numpy as np

from .canonical_mesh_ir_v1 import (
    CanonicalMeshIR, validate_canonical_mesh_domain_v1,
)
from .canonical_rig_ir_v2 import (
    CanonicalRigIRV2, validate_canonical_rig_domain_v2,
)
from .canonical_skin_ir_v2 import (
    CanonicalSkinIRV2, validate_canonical_skin_domain_v2,
)
from .canonical_mechanics_ir_v1 import CanonicalMechanicsIRV1
from .hashing import content_sha256
from .mechanics_control_solver_v1 import DeformedMeshIRV1, MechanicsPoseIRV1
from .mechanics_xpbd_secondary_v1 import (
    XPBDPlaneColliderV1, XPBDSphereColliderV1,
)
from .types import QualificationError
from .mechanics_xpbd_surface_self_contact_v1 import (
    prepare_surface_self_contact_topology_v1, SurfaceSelfContactTopologyV1,
    evaluate_surface_self_contacts_v1,
)
from .mechanics_xpbd_contact_friction_v1 import apply_xpbd_coulomb_friction_v1
from .mechanics_xpbd_surface_swept_guard_v1 import (
    certify_linear_surface_sweep_v1,recover_linear_surface_sweep_v1,
)
from .mechanics_xpbd_body_mesh_contact_v1 import (
    XPBDBodyMeshColliderV1,
    qualify_xpbd_body_mesh_colliders_v1,
    resolve_xpbd_body_mesh_contact_v1,
)

Vec3 = tuple[float, float, float]
Face3 = tuple[str, str, str]


@dataclass(frozen=True)
class DeclaredXPBDSurfaceRequestV1:
    """A selected topological patch; no semantic inference or auto-pinning."""

    selected_faces: tuple[Face3, ...]
    pinned_vertex_ids: tuple[str, ...]
    activation_authority: str = "EXPLICIT_RUNTIME_POLICY"
    max_vertices: int = 4096
    max_faces: int = 8192


@dataclass(frozen=True)
class XPBDSurfaceDomainV1:
    mesh_lineage_hash: str
    rig_lineage_hash: str
    skin_lineage_hash: str
    mechanics_lineage_hash: str
    deform_structure_hash: str
    control_program_hash: str
    selected_faces: tuple[Face3, ...]
    vertex_ids: tuple[str, ...]
    pinned_vertex_ids: tuple[str, ...]
    dynamic_vertex_ids: tuple[str, ...]
    stretch_edges: tuple[tuple[str, str, float], ...]
    bend_edges: tuple[tuple[str, str, float], ...]
    triangle_rest_areas: tuple[float, ...]
    domain_hash: str
    schema_version: str = "RealSaS.XPBD.SurfaceDomain.v1"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class XPBDSurfaceJointSphereColliderV1:
    """Explicit proxy attached to a canonical joint, not inferred cloth truth."""

    collider_id: str
    canonical_joint_id: str
    radius: float
    margin: float = 0.0
    excluded_vertex_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class XPBDSurfacePolicyV1:
    domain_hash: str
    inverse_mass: float = 1.0
    stretch_compliance: float = 0.0
    bend_compliance: float = 1e-4
    area_compliance: float = 1e-6
    follow_compliance: float = 0.015
    gravity_xyz: Vec3 = (0.0, -9.81, 0.0)
    damping_per_second: float = 1.5
    planes: tuple[XPBDPlaneColliderV1, ...] = ()
    spheres: tuple[XPBDSphereColliderV1, ...] = ()
    joint_spheres: tuple[XPBDSurfaceJointSphereColliderV1, ...] = field(default=(), kw_only=True)
    self_collision_thickness: float = field(default=0.0, kw_only=True)
    self_collision_swept_guard: bool = field(default=False, kw_only=True)
    self_collision_swept_recovery: bool = field(default=False, kw_only=True)
    self_collision_swept_recovery_moving_pins: bool = field(default=False, kw_only=True)
    self_collision_swept_recovery_body_mesh: bool = field(default=False, kw_only=True)
    self_collision_compliance: float = field(default=0.0, kw_only=True)
    max_self_collision_pairs: int = field(default=16384, kw_only=True)
    max_self_collision_cells: int = field(default=200000, kw_only=True)
    static_friction: float = field(default=0.0, kw_only=True)
    dynamic_friction: float = field(default=0.0, kw_only=True)
    body_mesh_colliders: tuple[XPBDBodyMeshColliderV1, ...] = field(
        default=(), kw_only=True,
    )
    max_body_mesh_candidates: int = field(default=8192, kw_only=True)
    collision_margin: float = 0.0
    fixed_step_seconds: float = 1.0/120.0
    maximum_dt_seconds: float = 0.25
    maximum_substeps: int = 32
    iterations: int = 20
    max_stretch_relative_error: float = 0.025
    max_area_relative_error: float = 0.08
    max_contact_penetration: float = 1e-4
    schema_version: str = "RealSaS.XPBD.SurfacePolicy.v1"


@dataclass(frozen=True)
class XPBDSurfaceParticleStateV1:
    canonical_mesh_vertex_id: str
    world_P: Vec3
    world_velocity: Vec3


@dataclass(frozen=True)
class XPBDSurfaceStateV1:
    domain_hash: str
    policy_hash: str
    primary_deformation_hash: str
    particles: tuple[XPBDSurfaceParticleStateV1, ...]
    pinned_positions: tuple[tuple[str, Vec3], ...]
    ticks: int
    frames: int
    state_hash: str
    schema_version: str = "RealSaS.XPBD.SurfaceState.v1"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class XPBDSurfaceResultV1:
    deformation: DeformedMeshIRV1
    state: XPBDSurfaceStateV1
    status: str
    max_stretch_relative_error: float
    max_area_relative_error: float
    max_contact_penetration: float
    contact_projections: int
    substeps: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _xyz(value: object, code: str) -> np.ndarray:
    try:
        a=np.asarray(value,dtype=np.float64)
    except (TypeError,ValueError) as exc:
        raise QualificationError(code) from exc
    if a.shape!=(3,) or not np.isfinite(a).all():
        raise QualificationError(code)
    return a


def _scalar(value: object, code: str, *, lo=0., hi=1e5,
            positive=False) -> float:
    try:
        v=float(value)
    except (TypeError,ValueError) as exc:
        raise QualificationError(code) from exc
    if not math.isfinite(v) or v>hi or (v<=lo if positive else v<lo):
        raise QualificationError(code)
    return v


def _triangle_area(a: np.ndarray,b: np.ndarray,c: np.ndarray) -> float:
    return 0.5*float(np.linalg.norm(np.cross(b-a,c-a)))


def prepare_declared_xpbd_surface_domain_v1(
    mesh: CanonicalMeshIR,
    rig: CanonicalRigIRV2,
    skin: CanonicalSkinIRV2,
    mechanics: CanonicalMechanicsIRV1,
    request: DeclaredXPBDSurfaceRequestV1,
) -> XPBDSurfaceDomainV1:
    if (
        mesh.mesh_lineage_hash != rig.mesh_lineage_hash
        or mesh.mesh_lineage_hash != skin.mesh_lineage_hash
        or mesh.mesh_lineage_hash != mechanics.mesh_lineage_hash
        or rig.rig_lineage_hash != mechanics.rig_lineage_hash
        or rig.control_program_hash != mechanics.control_program_hash
        or rig.deform_structure_hash != mechanics.deform_structure_hash
        or rig.deform_structure_hash != skin.deform_structure_hash
        or skin.skin_lineage_hash != mechanics.skin_lineage_hash
    ):
        raise QualificationError("XPBD_SURFACE_PARENT_LINEAGE_DRIFT")
    validate_canonical_mesh_domain_v1(mesh)
    validate_canonical_rig_domain_v2(rig)
    validate_canonical_skin_domain_v2(skin)
    if (
        mesh.metadata.get("authority") != "COMPILER_CANONICAL_MESH"
        or rig.metadata.get("authority") != "COMPILER_CANONICAL_RIG"
        or skin.metadata.get("authority") != "COMPILER_CANONICAL_SKIN"
        or mechanics.metadata.get("authority") != "COMPILER_CANONICAL_MECHANICS"
    ):
        raise QualificationError("XPBD_SURFACE_PARENT_AUTHORITY_UNQUALIFIED")
    if (
        type(request) is not DeclaredXPBDSurfaceRequestV1
        or request.activation_authority != "EXPLICIT_RUNTIME_POLICY"
        or not isinstance(request.selected_faces,tuple)
        or not isinstance(request.pinned_vertex_ids,tuple)
        or not request.selected_faces or not request.pinned_vertex_ids
        or len(request.selected_faces)>8192
        or type(request.max_faces) is not int
        or not 1 <= request.max_faces <= 8192
        or len(request.selected_faces)>request.max_faces
        or type(request.max_vertices) is not int
        or not 3 <= request.max_vertices <= 4096
    ):
        raise QualificationError("XPBD_SURFACE_EXPLICIT_SELECTION_REQUIRED")
    mesh_verts={v.canonical_mesh_vertex_id:v for v in mesh.vertices}
    if len(mesh_verts)!=len(mesh.vertices):
        raise QualificationError("XPBD_SURFACE_MESH_ADDRESS_DUPLICATE")
    faces=set(mesh.faces)
    if len(faces)!=len(mesh.faces):
        raise QualificationError("XPBD_SURFACE_SOURCE_FACE_DUPLICATE")
    selected=request.selected_faces
    if len(set(selected))!=len(selected) or any(
        face not in faces for face in selected
    ):
        raise QualificationError("XPBD_SURFACE_SELECTED_FACE_NOT_SOURCE")
    selected_vertex_ids=set(v for face in selected for v in face)
    if len(selected_vertex_ids)>request.max_vertices:
        raise QualificationError("XPBD_SURFACE_VERTEX_RESOURCE_BOUND")
    pinned=set(request.pinned_vertex_ids)
    if len(pinned)!=len(request.pinned_vertex_ids) or not pinned <= selected_vertex_ids:
        raise QualificationError("XPBD_SURFACE_PINS_NOT_SELECTED_VERTICES")
    dynamic=selected_vertex_ids-pinned
    if not dynamic:
        raise QualificationError("XPBD_SURFACE_NO_DYNAMIC_VERTICES")
    # Prevent hidden seams: every selected vertex touching an unselected
    # triangle is a fixed boundary. Internal selected edges can move freely.
    for face in mesh.faces:
        if face not in set(selected) and any(x in selected_vertex_ids for x in face):
            if any(x in dynamic for x in face):
                raise QualificationError("XPBD_SURFACE_CUT_BOUNDARY_MUST_BE_PINNED")
    components={mesh_verts[v].component_id for v in selected_vertex_ids}
    if len(components)!=1:
        raise QualificationError("XPBD_SURFACE_CROSS_COMPONENT_SELECTION")
    rest={v: _xyz(mesh_verts[v].P,"XPBD_SURFACE_REST_VERTEX_INVALID")
          for v in selected_vertex_ids}
    edge_faces:dict[tuple[str,str],list[str]]={}
    neighbors={v:set() for v in selected_vertex_ids}
    for face in selected:
        a,b,c=face
        if _triangle_area(rest[a],rest[b],rest[c])<=1e-10:
            raise QualificationError("XPBD_SURFACE_DEGENERATE_TRIANGLE")
        for x,y,opp in ((a,b,c),(b,c,a),(c,a,b)):
            edge=tuple(sorted((x,y)))
            edge_faces.setdefault(edge,[]).append(opp)
            neighbors[x].add(y);neighbors[y].add(x)
    if any(len(x)>2 for x in edge_faces.values()):
        raise QualificationError("XPBD_SURFACE_NONMANIFOLD_EDGE")
    mesh_edges={tuple(sorted(e)) for e in mesh.edges}
    if set(edge_faces)-mesh_edges:
        raise QualificationError("XPBD_SURFACE_MISSING_CANONICAL_EDGE")
    # Every connected selected patch must have at least one anchor.
    seen=set(pinned)
    queue=deque(pinned)
    while queue:
        v=queue.popleft()
        for w in neighbors[v]-seen:
            seen.add(w);queue.append(w)
    if seen!=selected_vertex_ids:
        raise QualificationError("XPBD_SURFACE_UNPINNED_COMPONENT")
    skin_ids={row.canonical_mesh_vertex_id for row in skin.rows}
    if skin_ids!={v.canonical_mesh_vertex_id for v in mesh.vertices}:
        raise QualificationError("XPBD_SURFACE_SKIN_VERTEX_COVERAGE_DRIFT")
    stretches=tuple((a,b,float(np.linalg.norm(rest[a]-rest[b])))
                    for a,b in sorted(edge_faces))
    bends=tuple(sorted((
        tuple(sorted(opps))+(float(np.linalg.norm(rest[opps[0]]-rest[opps[1]])),)
        for edge,opps in edge_faces.items() if len(opps)==2
    )))
    areas=tuple(_triangle_area(*(rest[x] for x in f)) for f in selected)
    result=XPBDSurfaceDomainV1(
        mesh_lineage_hash=mesh.mesh_lineage_hash,
        rig_lineage_hash=rig.rig_lineage_hash,
        skin_lineage_hash=skin.skin_lineage_hash,
        mechanics_lineage_hash=mechanics.mechanics_lineage_hash,
        deform_structure_hash=rig.deform_structure_hash,
        control_program_hash=rig.control_program_hash,
        selected_faces=selected,
        vertex_ids=tuple(sorted(selected_vertex_ids)),
        pinned_vertex_ids=tuple(sorted(pinned)),
        dynamic_vertex_ids=tuple(sorted(dynamic)),
        stretch_edges=stretches,
        bend_edges=bends,
        triangle_rest_areas=areas,
        domain_hash="",
        metadata={
            "authority":"EXPLICIT_RUNTIME_POLICY",
            "partverse_label_is_not_motion_truth":True,
            "source_material_parameters_qualified":False,
            "surface_solver_region":"CANONICAL_TESSA_FACE_PATCH",
        },
    )
    return replace(result,domain_hash=content_sha256({
        k:v for k,v in result.to_dict().items() if k!="domain_hash"
    }))


def requalify_declared_xpbd_surface_domain_v1(
    mesh: CanonicalMeshIR, rig: CanonicalRigIRV2,
    skin: CanonicalSkinIRV2, mechanics: CanonicalMechanicsIRV1,
    domain: XPBDSurfaceDomainV1,
) -> None:
    if type(domain) is not XPBDSurfaceDomainV1:
        raise QualificationError("XPBD_SURFACE_DOMAIN_TYPE_INVALID")
    if (
        domain.mesh_lineage_hash != mesh.mesh_lineage_hash
        or domain.rig_lineage_hash != rig.rig_lineage_hash
        or domain.skin_lineage_hash != skin.skin_lineage_hash
        or domain.mechanics_lineage_hash != mechanics.mechanics_lineage_hash
        or domain.deform_structure_hash != rig.deform_structure_hash
        or domain.control_program_hash != rig.control_program_hash
    ):
        raise QualificationError("XPBD_SURFACE_PARENT_LINEAGE_DRIFT")
    expected=prepare_declared_xpbd_surface_domain_v1(
        mesh,rig,skin,mechanics,
        DeclaredXPBDSurfaceRequestV1(
            selected_faces=domain.selected_faces,
            pinned_vertex_ids=domain.pinned_vertex_ids,
        ),
    )
    if expected.to_dict()!=domain.to_dict():
        raise QualificationError("XPBD_SURFACE_DOMAIN_REQUALIFICATION_DRIFT")


def _policy(domain: XPBDSurfaceDomainV1, policy: XPBDSurfacePolicyV1) -> str:
    if (
        domain.schema_version != "RealSaS.XPBD.SurfaceDomain.v1"
        or domain.domain_hash != content_sha256({
            k:v for k,v in domain.to_dict().items() if k!="domain_hash"
        })
        or policy.domain_hash!=domain.domain_hash
        or policy.schema_version != "RealSaS.XPBD.SurfacePolicy.v1"
    ):
        raise QualificationError("XPBD_SURFACE_POLICY_DOMAIN_DRIFT")
    for field_name in ("inverse_mass","stretch_compliance","bend_compliance",
                       "area_compliance","follow_compliance","collision_margin",
                       "damping_per_second"):
        val=getattr(policy,field_name)
        _scalar(val,"XPBD_SURFACE_PARAMETER_INVALID",
                hi=1e4,positive=field_name in ("inverse_mass","follow_compliance"))
    _xyz(policy.gravity_xyz,"XPBD_SURFACE_GRAVITY_INVALID")
    h=_scalar(policy.fixed_step_seconds,"XPBD_SURFACE_STEP_INVALID",
              positive=True,hi=.1)
    _scalar(policy.maximum_dt_seconds,"XPBD_SURFACE_MAX_DT_INVALID",lo=h,hi=.25)
    if (type(policy.iterations) is not int or not 1<=policy.iterations<=64
            or type(policy.maximum_substeps) is not int
            or not 1<=policy.maximum_substeps<=64):
        raise QualificationError("XPBD_SURFACE_ITERATION_RESOURCE_BOUND")
    for key in ("max_stretch_relative_error","max_area_relative_error",
                "max_contact_penetration"):
        _scalar(getattr(policy,key),"XPBD_SURFACE_RESIDUAL_POLICY_INVALID",hi=0.5)
    _scalar(policy.self_collision_thickness,"XPBD_SELF_CONTACT_THICKNESS_INVALID",hi=100.)
    if type(policy.self_collision_swept_guard) is not bool or (policy.self_collision_swept_guard and policy.self_collision_thickness<=0.):
        raise QualificationError("XPBD_SELF_SWEEP_POLICY_INVALID")
    if (type(policy.self_collision_swept_recovery) is not bool
        or (policy.self_collision_swept_recovery and (not policy.self_collision_swept_guard
            or policy.planes or policy.spheres or policy.joint_spheres
            or (policy.body_mesh_colliders and not policy.self_collision_swept_recovery_body_mesh)
            or policy.self_collision_thickness<=policy.max_contact_penetration))):
        raise QualificationError("XPBD_SELF_SWEEP_RECOVERY_POLICY_INVALID")
    if (type(policy.self_collision_swept_recovery_moving_pins) is not bool
        or (policy.self_collision_swept_recovery_moving_pins and not policy.self_collision_swept_recovery)):
        raise QualificationError("XPBD_SELF_SWEEP_MOVING_PIN_POLICY_INVALID")
    if (type(policy.self_collision_swept_recovery_body_mesh) is not bool
        or (policy.self_collision_swept_recovery_body_mesh and
            (not policy.self_collision_swept_recovery or not policy.body_mesh_colliders))):
        raise QualificationError("XPBD_SELF_SWEEP_BODY_RECOVERY_POLICY_INVALID")
    _scalar(policy.self_collision_compliance,"XPBD_SELF_CONTACT_COMPLIANCE_INVALID",hi=10.)
    if (type(policy.max_self_collision_pairs) is not int
            or not 1<=policy.max_self_collision_pairs<=32768
            or type(policy.max_self_collision_cells) is not int
            or not 1<=policy.max_self_collision_cells<=200000):
        raise QualificationError("XPBD_SELF_CONTACT_RESOURCE_POLICY_INVALID")
    if (policy.self_collision_thickness == 0.
            and policy.self_collision_compliance != 0.):
        raise QualificationError("XPBD_SELF_CONTACT_INACTIVE_COMPLIANCE")
    friction_s=_scalar(policy.static_friction,"XPBD_SURFACE_STATIC_FRICTION_INVALID",hi=100.)
    friction_d=_scalar(policy.dynamic_friction,"XPBD_SURFACE_DYNAMIC_FRICTION_INVALID",hi=100.)
    if friction_d>friction_s:
        raise QualificationError("XPBD_SURFACE_COULOMB_FRICTION_ORDER_INVALID")
    if (type(policy.max_body_mesh_candidates) is not int
            or not 1<=policy.max_body_mesh_candidates<=32768):
        raise QualificationError("XPBD_BODY_CONTACT_CANDIDATE_POLICY_INVALID")
    if type(policy.body_mesh_colliders) is not tuple:
        raise QualificationError("XPBD_BODY_COLLIDER_RESOURCE_BOUND")
    seen=set()
    for collider in policy.planes:
        if not collider.collider_id or collider.collider_id in seen:
            raise QualificationError("XPBD_SURFACE_COLLIDER_DUPLICATE")
        seen.add(collider.collider_id)
        _xyz(collider.point,"XPBD_SURFACE_PLANE_POINT_INVALID")
        n=_xyz(collider.normal,"XPBD_SURFACE_PLANE_NORMAL_INVALID")
        if abs(float(np.linalg.norm(n))-1)>1e-6:
            raise QualificationError("XPBD_SURFACE_PLANE_NORMAL_NOT_UNIT")
        _scalar(collider.margin,"XPBD_SURFACE_COLLIDER_MARGIN_INVALID",hi=1000.)
    for collider in policy.spheres:
        if not collider.collider_id or collider.collider_id in seen:
            raise QualificationError("XPBD_SURFACE_COLLIDER_DUPLICATE")
        seen.add(collider.collider_id)
        _xyz(collider.center,"XPBD_SURFACE_SPHERE_CENTER_INVALID")
        _scalar(collider.radius,"XPBD_SURFACE_SPHERE_RADIUS_INVALID",
                positive=True,hi=1000.)
        _scalar(collider.margin,"XPBD_SURFACE_COLLIDER_MARGIN_INVALID",hi=1000.)
    for collider in policy.joint_spheres:
        if (type(collider) is not XPBDSurfaceJointSphereColliderV1
                or not isinstance(collider.collider_id, str)
                or not isinstance(collider.canonical_joint_id, str)
                or not collider.collider_id or not collider.canonical_joint_id
                or collider.collider_id in seen):
            raise QualificationError("XPBD_SURFACE_JOINT_SPHERE_INVALID")
        seen.add(collider.collider_id)
        _scalar(collider.radius,"XPBD_SURFACE_JOINT_SPHERE_RADIUS_INVALID",
                positive=True,hi=1000.)
        _scalar(collider.margin,"XPBD_SURFACE_COLLIDER_MARGIN_INVALID",hi=1000.)
        if (type(collider.excluded_vertex_ids) is not tuple
                or len(set(collider.excluded_vertex_ids))!=len(collider.excluded_vertex_ids)
                or not set(collider.excluded_vertex_ids)<=set(domain.dynamic_vertex_ids)):
            raise QualificationError("XPBD_SURFACE_JOINT_SPHERE_EXCLUSION_INVALID")
    if any(
        type(c) is not XPBDBodyMeshColliderV1
        or not isinstance(c.collider_id,str)
        or c.collider_id in seen
        for c in policy.body_mesh_colliders
    ):
        raise QualificationError("XPBD_BODY_COLLIDER_ID_OVERLAP")
    if len(seen)+len(policy.body_mesh_colliders)>16 or len(domain.dynamic_vertex_ids)>4096:
        raise QualificationError("XPBD_SURFACE_CONTACT_RESOURCE_BOUND")
    # Preserve historical policy/state signatures when the guard is disabled.
    payload=asdict(policy)
    if not policy.self_collision_swept_guard:payload.pop("self_collision_swept_guard")
    if not policy.self_collision_swept_recovery:payload.pop("self_collision_swept_recovery")
    if not policy.self_collision_swept_recovery_moving_pins:payload.pop("self_collision_swept_recovery_moving_pins")
    if not policy.self_collision_swept_recovery_body_mesh:payload.pop("self_collision_swept_recovery_body_mesh")
    return content_sha256(payload)


def resolve_declared_xpbd_surface_joint_positions_v1(
    pose: MechanicsPoseIRV1, policy: XPBDSurfacePolicyV1,
) -> dict[str, Vec3]:
    """Resolve joint collider centers from the authoritative solved pose.

    This is the single bridge used by both live Mechanics and the editor;
    callers cannot substitute a label-derived or source-rest joint location.
    """
    required={row.canonical_joint_id for row in policy.joint_spheres}
    if not required:
        return {}
    if not isinstance(pose, MechanicsPoseIRV1):
        raise QualificationError("XPBD_SURFACE_SOLVED_POSE_REQUIRED")
    by_id={row.canonical_joint_id:row.solved_P for row in pose.joints}
    if len(by_id)!=len(pose.joints) or not required<=set(by_id):
        raise QualificationError(
            "XPBD_SURFACE_COLLIDER_JOINT_NOT_IN_SOLVED_POSE"
        )
    return {
        jid:tuple(map(float,_xyz(
            by_id[jid],"XPBD_SURFACE_KINEMATIC_JOINT_POSITION_INVALID",
        ))) for jid in sorted(required)
    }


def _state_hash(state: XPBDSurfaceStateV1) -> str:
    return content_sha256({
        k:v for k,v in state.to_dict().items() if k!="state_hash"
    })


def xpbd_surface_state_from_dict_v1(payload: Mapping[str, Any]) -> XPBDSurfaceStateV1:
    if not isinstance(payload,Mapping):
        raise QualificationError("XPBD_SURFACE_STATE_WIRE_INVALID")
    try:
        state=XPBDSurfaceStateV1(
            domain_hash=str(payload["domain_hash"]),
            policy_hash=str(payload["policy_hash"]),
            primary_deformation_hash=str(payload["primary_deformation_hash"]),
            particles=tuple(XPBDSurfaceParticleStateV1(
                str(p["canonical_mesh_vertex_id"]),
                tuple(float(x) for x in p["world_P"]),
                tuple(float(x) for x in p["world_velocity"])
            ) for p in payload["particles"]),
            pinned_positions=tuple(
                (str(i),tuple(float(x) for x in xyz))
                for i,xyz in payload["pinned_positions"]),
            ticks=payload["ticks"],frames=payload["frames"],
            state_hash=str(payload["state_hash"]),
            schema_version=str(payload["schema_version"]),
            metadata=dict(payload["metadata"]),
        )
    except (KeyError,ValueError,TypeError,IndexError) as exc:
        raise QualificationError("XPBD_SURFACE_STATE_WIRE_INVALID") from exc
    if (
        state.schema_version!="RealSaS.XPBD.SurfaceState.v1"
        or type(state.ticks) is not int or state.ticks<0
        or type(state.frames) is not int or state.frames<0
    ):
        raise QualificationError("XPBD_SURFACE_STATE_WIRE_INVALID")
    for p in state.particles:
        if not p.canonical_mesh_vertex_id:
            raise QualificationError("XPBD_SURFACE_STATE_PARTICLE_ID_INVALID")
        _xyz(p.world_P,"XPBD_SURFACE_STATE_NONFINITE")
        _xyz(p.world_velocity,"XPBD_SURFACE_STATE_NONFINITE")
    for jid,xyz in state.pinned_positions:
        if not jid: raise QualificationError("XPBD_SURFACE_STATE_PIN_ID_INVALID")
        _xyz(xyz,"XPBD_SURFACE_STATE_NONFINITE")
    if state.state_hash != _state_hash(state):
        raise QualificationError("XPBD_SURFACE_STATE_HASH_DRIFT")
    return state


def _distance_pair(pos: dict[str,np.ndarray], a: str,b: str,
                   rest: float,lam:float,compliance:float,
                   h:float,inv_mass:dict[str,float], *, coefficients=None) -> float:
    d=pos[a]-pos[b]
    length=float(np.linalg.norm(d))
    if length<=1e-12:
        raise QualificationError("XPBD_SURFACE_DISTANCE_COLLAPSED")
    n=d/length
    if coefficients is None:
        wa,wb=inv_mass[a],inv_mass[b]
        alpha=compliance/(h*h)
        denominator=wa+wb+alpha
    else:
        wa,wb,alpha,denominator=coefficients
    if denominator<=1e-18:
        # Two fixed vertices with zero compliance have no movable DOF.
        # If they already satisfy their constraint, it is a no-op;
        # otherwise this frame's authored pins are geometrically incompatible.
        if abs(length-rest)>1e-8:
            raise QualificationError("XPBD_SURFACE_FIXED_CONSTRAINT_CONFLICT")
        return lam
    dl=-(length-rest+alpha*lam)/denominator
    pos[a]=pos[a]+wa*dl*n
    pos[b]=pos[b]-wb*dl*n
    return lam+dl


def _triangle_xpbd(
    pos: dict[str,np.ndarray],face:Face3,rest:float,
    lam:float,compliance:float,h:float,inv_mass:dict[str,float],
) -> float:
    a,b,c=face
    cross=np.cross(pos[b]-pos[a],pos[c]-pos[a])
    length=float(np.linalg.norm(cross))
    if length<=1e-12:
        raise QualificationError("XPBD_SURFACE_AREA_COLLAPSED")
    normal=cross/length
    area=.5*length
    grads=(
        .5*np.cross(pos[b]-pos[c],normal),
        .5*np.cross(pos[c]-pos[a],normal),
        .5*np.cross(pos[a]-pos[b],normal),
    )
    den=sum(inv_mass[j]*float(g@g) for j,g in zip(face,grads))
    alpha=compliance/(h*h)
    if den+alpha<=1e-18:
        if abs(area-rest)>1e-8:
            raise QualificationError("XPBD_SURFACE_FIXED_AREA_CONFLICT")
        return lam
    dl=-(area-rest+alpha*lam)/(den+alpha)
    for jid,g in zip(face,grads):
        pos[jid]=pos[jid]+inv_mass[jid]*dl*g
    return lam+dl


class _IndexedParticlePositions(ABCMapping):
    """One owned contiguous position buffer for an entire step invocation.

    ID-addressed collision reads are snapshots, just like the previous
    replace-on-write dictionary values. No mutable views escape to a caller.
    Indexed constraint kernels use the buffer directly.
    """
    def __init__(self,ids,address,positions):
        self.ids=ids
        self.address=address
        self.buffer=np.asarray([positions[j] for j in ids],dtype=np.float64).copy()

    def __getitem__(self,j):
        return self.buffer[self.address[j]].copy()

    def __setitem__(self,j,value):
        self.buffer[self.address[j]]=value

    def __iter__(self):
        return iter(self.ids)

    def __len__(self):
        return len(self.ids)

    def replace_positions(self,positions):
        if set(positions)!=set(self.ids):
            raise QualificationError("XPBD_SURFACE_RECOVERY_ADDRESS_DRIFT")
        self.buffer[:]=[positions[j] for j in self.ids]


@dataclass(frozen=True,eq=False)
class PreparedXPBDSurfaceV1:
    """Session-local immutable topology/policy tables; no dynamic state cached."""
    domain: XPBDSurfaceDomainV1
    policy: XPBDSurfacePolicyV1
    policy_hash: str
    gravity: np.ndarray
    damping: float
    inverse_mass: Mapping[str,float]
    exclusions: Mapping[str,frozenset[str]]
    self_topology: SurfaceSelfContactTopologyV1 | None
    self_cell_size: float
    stretch_coefficients: tuple
    bend_coefficients: tuple
    follow_alpha: float
    follow_denominators: tuple
    dynamic_mass_column: np.ndarray
    follow_denominator_column: np.ndarray
    indexed_stretch_edges: tuple
    indexed_bend_edges: tuple
    indexed_faces: tuple
    indexed_inverse_mass: tuple
    vertex_address: Mapping[str,int]
    dynamic_indices: np.ndarray
    native_distance: tuple | None = None
    native_area_rows: Any = None
    native_snapshot_rows: Any = None


def prepare_xpbd_surface_v1(domain: XPBDSurfaceDomainV1,
                            policy: XPBDSurfacePolicyV1, *, native_distance_kernel=None) -> PreparedXPBDSurfaceV1:
    signature=_policy(domain,policy)
    pins=frozenset(domain.pinned_vertex_ids)
    dynamic=frozenset(domain.dynamic_vertex_ids)
    if not dynamic or not pins or dynamic&pins or dynamic|pins!=set(domain.vertex_ids):
        raise QualificationError("XPBD_SURFACE_PARTICLE_DOMAIN_INVALID")
    gravity=np.frombuffer(_xyz(policy.gravity_xyz,"XPBD_SURFACE_GRAVITY_INVALID").tobytes(),
        dtype=np.float64)
    topology=None
    cell=0.
    if policy.self_collision_thickness>0.:
        raw=prepare_surface_self_contact_topology_v1(domain.selected_faces,domain.stretch_edges)
        topology=replace(raw,one_ring=MappingProxyType(dict(raw.one_ring)))
        cell=max(2.*policy.self_collision_thickness,
            float(np.median([e[2] for e in domain.stretch_edges])))
    mass={j:0. if j in pins else policy.inverse_mass for j in domain.vertex_ids}
    h=policy.fixed_step_seconds
    def pair_coefficients(edges,compliance):
        alpha=compliance/(h*h)
        return tuple((mass[a],mass[b],alpha,mass[a]+mass[b]+alpha) for a,b,_ in edges)
    follow_alpha=policy.follow_compliance/(h*h)
    address={j:i for i,j in enumerate(domain.vertex_ids)}
    prepared=PreparedXPBDSurfaceV1(domain,policy,signature,gravity,
        math.exp(-policy.damping_per_second*policy.fixed_step_seconds),
        MappingProxyType(mass),
        MappingProxyType({c.collider_id:frozenset(c.excluded_vertex_ids) for c in policy.joint_spheres}),
        topology,cell,pair_coefficients(domain.stretch_edges,policy.stretch_compliance),
        pair_coefficients(domain.bend_edges,policy.bend_compliance),follow_alpha,
        tuple(mass[j]+follow_alpha for j in domain.dynamic_vertex_ids),
        np.frombuffer(np.asarray([mass[j] for j in domain.dynamic_vertex_ids],
            dtype=np.float64).tobytes(),dtype=np.float64).reshape(-1,1),
        np.frombuffer(np.asarray([mass[j]+follow_alpha for j in domain.dynamic_vertex_ids],
            dtype=np.float64).tobytes(),dtype=np.float64).reshape(-1,1),
        tuple((address[a],address[b],rest) for a,b,rest in domain.stretch_edges),
        tuple((address[a],address[b],rest) for a,b,rest in domain.bend_edges),
        tuple(tuple(address[j] for j in face) for face in domain.selected_faces),
        tuple(mass[j] for j in domain.vertex_ids),MappingProxyType(address),
        np.frombuffer(np.asarray([address[j] for j in domain.dynamic_vertex_ids],
            dtype=np.int64).tobytes(),dtype=np.int64))
    if native_distance_kernel is not None:
        from .mechanics_native_distance_kernel_v1 import NativeDistanceKernelV1
        if type(native_distance_kernel) is not NativeDistanceKernelV1:
            raise QualificationError("XPBD_NATIVE_DISTANCE_KERNEL_DOMAIN")
        prepared=replace(prepared,native_distance=(native_distance_kernel,
            native_distance_kernel.prepare_rows(prepared.indexed_stretch_edges,prepared.stretch_coefficients),
            native_distance_kernel.prepare_rows(prepared.indexed_bend_edges,prepared.bend_coefficients)),
            native_area_rows=(native_distance_kernel.prepare_area_rows(prepared.indexed_faces,
                domain.triangle_rest_areas,prepared.indexed_inverse_mass,policy.area_compliance/(h*h))
                if native_distance_kernel.area_enabled else None))
    if native_distance_kernel is not None and native_distance_kernel.snapshot_bvh_enabled and topology is not None:
        prepared=replace(prepared,native_snapshot_rows=native_distance_kernel.prepare_snapshot_topology(domain.vertex_ids,topology))
    return prepared


def step_declared_xpbd_surface_v1(
    mesh: CanonicalMeshIR, primary_deformation: DeformedMeshIRV1,
    domain: XPBDSurfaceDomainV1, policy: XPBDSurfacePolicyV1,
    *, previous_state: XPBDSurfaceStateV1 | None = None,
    dt_seconds: float | None = None,
    joint_world_positions: Mapping[str, Vec3] | None = None,
    prepared: PreparedXPBDSurfaceV1 | None = None,
    _reference_particle_scan: bool = False,
) -> XPBDSurfaceResultV1:
    signature=_policy(domain,policy)
    if prepared is not None and (type(prepared) is not PreparedXPBDSurfaceV1
        or prepared.domain is not domain or prepared.policy is not policy
        or prepared.policy_hash!=signature):
        raise QualificationError("XPBD_SURFACE_PREPARED_DOMAIN_POLICY_DRIFT")
    required_joint_ids={c.canonical_joint_id for c in policy.joint_spheres}
    if (not isinstance(joint_world_positions, Mapping)
            and joint_world_positions is not None):
        raise QualificationError("XPBD_SURFACE_KINEMATIC_JOINT_COVERAGE_DRIFT")
    if set(joint_world_positions or {})!=required_joint_ids:
        raise QualificationError("XPBD_SURFACE_KINEMATIC_JOINT_COVERAGE_DRIFT")
    joint_world={
        jid:_xyz(joint_world_positions[jid],
                 "XPBD_SURFACE_KINEMATIC_JOINT_POSITION_INVALID")
        for jid in sorted(required_joint_ids)
    }
    joint_centers={
        c.collider_id:joint_world[c.canonical_joint_id]
        for c in policy.joint_spheres
    }
    if (
        primary_deformation.mesh_lineage_hash!=domain.mesh_lineage_hash
        or primary_deformation.skin_lineage_hash!=domain.skin_lineage_hash
        or primary_deformation.rig_lineage_hash!=domain.rig_lineage_hash
        or mesh.mesh_lineage_hash!=domain.mesh_lineage_hash
    ):
        raise QualificationError("XPBD_SURFACE_PRIMARY_LINEAGE_DRIFT")
    ids=primary_deformation.canonical_mesh_vertex_ids
    if (len(ids)!=len(mesh.vertices) or len(ids)!=len(set(ids))
            or set(ids)!={v.canonical_mesh_vertex_id for v in mesh.vertices}
            or len(primary_deformation.positions)!=len(ids)):
        raise QualificationError("XPBD_SURFACE_PRIMARY_VERTEX_COVERAGE_DRIFT")
    primary={vid:_xyz(p,"XPBD_SURFACE_PRIMARY_POSITION_INVALID")
             for vid,p in zip(ids,primary_deformation.positions)}
    body_ids=qualify_xpbd_body_mesh_colliders_v1(
        mesh.faces,domain.vertex_ids,policy.body_mesh_colliders,
    )
    current_body={vid:primary[vid].copy() for vid in body_ids}
    primary_hash=content_sha256({
        "mesh":domain.mesh_lineage_hash,
        "skin":domain.skin_lineage_hash,
        "positions":[[vid,tuple(map(float,primary[vid]))] for vid in ids],
    })
    dynamic=domain.dynamic_vertex_ids
    pins=domain.pinned_vertex_ids
    if (not dynamic or not pins or set(dynamic)&set(pins)
            or set(dynamic)|set(pins)!=set(domain.vertex_ids)):
        raise QualificationError("XPBD_SURFACE_PARTICLE_DOMAIN_INVALID")
    pos={jid: primary[jid].copy() for jid in domain.vertex_ids}
    velocity={jid:np.zeros(3,dtype=np.float64) for jid in dynamic}
    if previous_state is None:
        if dt_seconds is not None:
            raise QualificationError("XPBD_SURFACE_INITIALIZE_WITHOUT_DT")
        ticks,frames,steps=0,0,0
        prior_pins={jid:primary[jid] for jid in pins}
        prior_joint_centers={k:v.copy() for k,v in joint_centers.items()}
        prior_body={k:v.copy() for k,v in current_body.items()}
    else:
        if previous_state.state_hash != _state_hash(previous_state):
            raise QualificationError("XPBD_SURFACE_STATE_HASH_DRIFT")
        if (
            previous_state.schema_version!="RealSaS.XPBD.SurfaceState.v1"
            or previous_state.domain_hash!=domain.domain_hash
            or previous_state.policy_hash!=signature
            or type(previous_state.ticks) is not int
            or type(previous_state.frames) is not int
            or previous_state.ticks<0 or previous_state.frames<0
        ):
            raise QualificationError("XPBD_SURFACE_STATE_POLICY_OR_DOMAIN_DRIFT")
        rows={r.canonical_mesh_vertex_id:r for r in previous_state.particles}
        prior_pins={jid:_xyz(p,"XPBD_SURFACE_PRIOR_PIN_INVALID")
                    for jid,p in previous_state.pinned_positions}
        if (len(rows)!=len(previous_state.particles)
                or set(rows)!=set(dynamic)
                or len(prior_pins)!=len(previous_state.pinned_positions)
                or set(prior_pins)!=set(pins)):
            raise QualificationError("XPBD_SURFACE_STATE_COVERAGE_DRIFT")
        for jid in dynamic:
            pos[jid]=_xyz(rows[jid].world_P,"XPBD_SURFACE_PRIOR_POSITION_INVALID")
            velocity[jid]=_xyz(rows[jid].world_velocity,"XPBD_SURFACE_PRIOR_VELOCITY_INVALID")
        old_centers=previous_state.metadata.get(
            "kinematic_joint_sphere_centers", []
        )
        if not isinstance(old_centers,list) or any(
            not isinstance(row,(tuple,list)) or len(row)!=2
            for row in old_centers
        ):
            raise QualificationError("XPBD_SURFACE_PRIOR_KINEMATIC_CENTERS_INVALID")
        try:
            prior_joint_centers={
                cid:_xyz(p,"XPBD_SURFACE_PRIOR_KINEMATIC_CENTER_INVALID")
                for cid,p in old_centers
            }
        except (ValueError,TypeError) as exc:
            raise QualificationError(
                "XPBD_SURFACE_PRIOR_KINEMATIC_CENTERS_INVALID"
            ) from exc
        if (len(prior_joint_centers)!=len(old_centers)
                or set(prior_joint_centers)!=set(joint_centers)):
            raise QualificationError("XPBD_SURFACE_PRIOR_KINEMATIC_CENTERS_DRIFT")
        old_body_rows=previous_state.metadata.get("kinematic_body_mesh_vertices",[])
        if (type(old_body_rows) is not list
                or any(type(row) is not list or len(row)!=2 for row in old_body_rows)):
            raise QualificationError("XPBD_BODY_STATE_VERTEX_WIRE_INVALID")
        try:
            prior_body={
                str(vid):_xyz(world,"XPBD_BODY_STATE_VERTEX_NONFINITE")
                for vid,world in old_body_rows
            }
        except (TypeError,ValueError) as exc:
            raise QualificationError("XPBD_BODY_STATE_VERTEX_WIRE_INVALID") from exc
        if (len(prior_body)!=len(old_body_rows)
                or set(prior_body)!=set(body_ids)):
            raise QualificationError("XPBD_BODY_STATE_VERTEX_COVERAGE_DRIFT")
        if dt_seconds is None:
            if any(not np.array_equal(prior_body[vid],current_body[vid])
                   for vid in body_ids):
                raise QualificationError(
                    "XPBD_BODY_CHANGED_PRIMARY_COLLIDER_REQUIRES_DT"
                )
            if any(not np.array_equal(prior_joint_centers[cid],center)
                   for cid,center in joint_centers.items()):
                raise QualificationError(
                    "XPBD_SURFACE_CHANGED_KINEMATIC_COLLIDER_REQUIRES_DT"
                )
            if primary_hash!=previous_state.primary_deformation_hash:
                raise QualificationError("XPBD_SURFACE_CHANGED_PRIMARY_REQUIRES_DT")
            steps=0
        else:
            dt=_scalar(dt_seconds,"XPBD_SURFACE_DT_INVALID",
                       positive=True,hi=policy.maximum_dt_seconds)
            exact=dt/policy.fixed_step_seconds
            steps=int(round(exact))
            if (not 1<=steps<=policy.maximum_substeps
                    or abs(exact-steps)>1e-7):
                raise QualificationError("XPBD_SURFACE_FIXED_STEP_PARTITION_DRIFT")
        ticks,frames=previous_state.ticks,previous_state.frames

    h=policy.fixed_step_seconds
    if prepared is None:
        gravity=_xyz(policy.gravity_xyz,"XPBD_SURFACE_GRAVITY_INVALID")
        damping=math.exp(-policy.damping_per_second*h)
        mass={jid:(0. if jid in pins else policy.inverse_mass)
              for jid in domain.vertex_ids}
        # The inner XPBD constraint loop may run many times per frame.
        # A tuple search for every particle/collider pair scales quadratically
        # with exclusion-mask size. Reuse immutable O(1) membership instead.
        excluded_by_collider={
            c.collider_id:frozenset(c.excluded_vertex_ids)
            for c in policy.joint_spheres
        }
        self_topology=(
            prepare_surface_self_contact_topology_v1(
                domain.selected_faces,domain.stretch_edges,
            ) if policy.self_collision_thickness>0. else None
        )
        self_cell_size=max(
            2.*policy.self_collision_thickness,
            float(np.median([e[2] for e in domain.stretch_edges])),
        ) if self_topology is not None else 0.
    else:
        gravity=prepared.gravity
        damping=prepared.damping
        mass=prepared.inverse_mass
        excluded_by_collider=prepared.exclusions
        self_topology=prepared.self_topology
        self_cell_size=prepared.self_cell_size
    touch_count=0
    friction_corrections=0
    self_contact_projections=0
    self_contact_max_candidates=0
    body_contact_projections=0
    body_contact_swept_hits=0
    body_contact_max_candidates=0
    body_contact_unresolved_sweeps=0
    body_max_penetration=0.
    # Scratch is local to this step, not shared by staged or concurrent sessions.
    # Reset at each substep; XPBD multiplier lifetime is unchanged.
    if prepared is not None and steps:
        lambda_stretch=np.zeros(len(domain.stretch_edges),dtype=np.float64)
        lambda_bend=np.zeros(len(domain.bend_edges),dtype=np.float64)
        lambda_area=np.zeros(len(domain.selected_faces),dtype=np.float64)
        lambda_follow=np.zeros((len(dynamic),3),dtype=np.float64)
    batch_particles=prepared is not None and not _reference_particle_scan
    if batch_particles and steps:
        pos=_IndexedParticlePositions(domain.vertex_ids,prepared.vertex_address,pos)
        constraint_positions=pos.buffer
        di=prepared.dynamic_indices
        particle_velocity=np.asarray([velocity[j] for j in dynamic],dtype=np.float64)
        particle_primary=np.asarray([primary[j] for j in dynamic],dtype=np.float64)
        particle_before=np.empty_like(particle_velocity)
    native_particle_calls=0
    particle_kernel=(prepared.native_distance[0] if batch_particles and steps
        and prepared.native_distance is not None and prepared.native_distance[0].particles_enabled else None)
    def native_particle_phase(phase):
        nonlocal native_particle_calls
        particle_kernel.particle_phase(phase,constraint_positions,di,particle_before,
            particle_velocity,particle_primary,lambda_follow,prepared.dynamic_mass_column,
            prepared.follow_denominator_column,gravity,h=h,damping=damping,alpha=prepared.follow_alpha)
        native_particle_calls+=1
    native_edge_calls=0
    native_edge_kernel=(prepared.native_distance[0] if batch_particles and steps
        and prepared.native_distance is not None and prepared.native_distance[0].edge_contact_enabled else None)
    def native_edge_query(*args):
        nonlocal native_edge_calls
        result=native_edge_kernel.closest_edges(*args)
        native_edge_calls+=1
        return result
    edge_query_kw={"edge_query":native_edge_query} if native_edge_kernel is not None else {}
    native_triangle_calls=0
    native_triangle_kernel=(prepared.native_distance[0] if batch_particles and steps
        and prepared.native_distance is not None and prepared.native_distance[0].triangle_contact_enabled else None)
    def native_triangle_query(*args):
        nonlocal native_triangle_calls
        result=native_triangle_kernel.closest_triangle(*args)
        native_triangle_calls+=1
        return result
    if native_triangle_kernel is not None:edge_query_kw["triangle_query"]=native_triangle_query
    native_snapshot_calls=0;native_snapshot_visits=0
    if batch_particles and steps and prepared.native_snapshot_rows is not None:
        def snapshot_query(positions,thickness,max_pairs):
            nonlocal native_snapshot_calls,native_snapshot_visits
            vt,ee,visits=prepared.native_distance[0].snapshot_pairs(positions,
                prepared.native_snapshot_rows,thickness=thickness,max_pairs=max_pairs)
            native_snapshot_calls+=1;native_snapshot_visits+=visits
            return vt,ee
        edge_query_kw["candidate_query"]=snapshot_query
    native_distance_calls=0
    native_area_calls=0
    swept_candidates=0
    swept_interval_visits=0
    swept_broadphase_visits=0
    recovery_attempts=0
    recovery_min_fraction=1.
    recovery_moving_pin_substeps=0
    recovery_body_endpoint_checks=0
    # The first sweep must begin at the previous committed pin positions,
    # not at primary's new frame endpoints used during initial allocation.
    if policy.self_collision_swept_guard and steps:
        for jid in pins:pos[jid]=prior_pins[jid].copy()
    for sub in range(steps):
        sweep_start={j:p.copy() for j,p in pos.items()} if policy.self_collision_swept_guard else None
        fraction=(sub+1)/steps
        for jid in pins:
            pos[jid]=prior_pins[jid]+fraction*(primary[jid]-prior_pins[jid])
        substep_joint_centers={
            cid:prior_joint_centers[cid]+fraction*(
                joint_centers[cid]-prior_joint_centers[cid])
            for cid in joint_centers
        }
        joint_step_displacements={
            cid:(joint_centers[cid]-prior_joint_centers[cid])/steps
            for cid in joint_centers
        }
        body_start={
            vid:prior_body[vid]+(sub/steps)*(current_body[vid]-prior_body[vid])
            for vid in body_ids
        }
        body_end={
            vid:prior_body[vid]+fraction*(current_body[vid]-prior_body[vid])
            for vid in body_ids
        }
        before={jid:pos[jid].copy() for jid in dynamic}
        if batch_particles:
            if particle_kernel is not None:
                native_particle_phase(0)
            else:
                particle_before[:]=constraint_positions[di]
                constraint_positions[di]=particle_before+h*damping*particle_velocity+h*h*gravity
        else:
            for jid in dynamic:
                pos[jid]=pos[jid]+h*damping*velocity[jid]+h*h*gravity
        if prepared is None:
            lambda_stretch=np.zeros(len(domain.stretch_edges),dtype=np.float64)
            lambda_bend=np.zeros(len(domain.bend_edges),dtype=np.float64)
            lambda_area=np.zeros(len(domain.selected_faces),dtype=np.float64)
            lambda_follow=np.zeros((len(dynamic),3),dtype=np.float64)
        else:
            for scratch in (lambda_stretch,lambda_bend,lambda_area,lambda_follow):scratch.fill(0.)
        contact_normal_budget:dict[tuple[str,str],float]={}
        lambda_self:dict[tuple, float]={}
        for _ in range(policy.iterations):
            if batch_particles:
                if prepared.native_distance is not None:
                    kernel,stretch_rows,bend_rows=prepared.native_distance
                    kernel.sweep(constraint_positions,lambda_stretch,stretch_rows)
                    kernel.sweep(constraint_positions,lambda_bend,bend_rows)
                    native_distance_calls+=2
                else:
                    for index,(a,b,rest) in enumerate(prepared.indexed_stretch_edges):
                        lambda_stretch[index]=_distance_pair(constraint_positions,a,b,rest,
                            lambda_stretch[index],policy.stretch_compliance,h,prepared.indexed_inverse_mass,
                            coefficients=prepared.stretch_coefficients[index])
                    for index,(a,b,rest) in enumerate(prepared.indexed_bend_edges):
                        lambda_bend[index]=_distance_pair(constraint_positions,a,b,rest,
                            lambda_bend[index],policy.bend_compliance,h,prepared.indexed_inverse_mass,
                            coefficients=prepared.bend_coefficients[index])
                if prepared.native_area_rows is not None:
                    prepared.native_distance[0].area_sweep(constraint_positions,lambda_area,prepared.native_area_rows)
                    native_area_calls+=1
                else:
                    for index,face in enumerate(prepared.indexed_faces):
                        lambda_area[index]=_triangle_xpbd(constraint_positions,face,
                            domain.triangle_rest_areas[index],lambda_area[index],policy.area_compliance,h,
                            prepared.indexed_inverse_mass)
            else:
                for index,(a,b,rest) in enumerate(domain.stretch_edges):
                    lambda_stretch[index]=_distance_pair(
                        pos,a,b,rest,lambda_stretch[index],
                        policy.stretch_compliance,h,mass,
                        coefficients=prepared.stretch_coefficients[index] if prepared is not None else None,
                    )
                for index,(a,b,rest) in enumerate(domain.bend_edges):
                    lambda_bend[index]=_distance_pair(
                        pos,a,b,rest,lambda_bend[index],
                        policy.bend_compliance,h,mass,
                        coefficients=prepared.bend_coefficients[index] if prepared is not None else None,
                    )
                for index,face in enumerate(domain.selected_faces):
                    lambda_area[index]=_triangle_xpbd(
                        pos,face,domain.triangle_rest_areas[index],
                        lambda_area[index],policy.area_compliance,h,mass,
                    )
            alpha=policy.follow_compliance/(h*h) if prepared is None else prepared.follow_alpha
            if batch_particles:
                if particle_kernel is not None:
                    native_particle_phase(1)
                else:
                    particle_positions=constraint_positions[di]
                    dl=-(particle_positions-particle_primary+alpha*lambda_follow)/prepared.follow_denominator_column
                    constraint_positions[di]=particle_positions+prepared.dynamic_mass_column*dl
                    lambda_follow+=dl
            else:
                for i,jid in enumerate(dynamic):
                    w=mass[jid]
                    denominator=w+alpha if prepared is None else prepared.follow_denominators[i]
                    dl=-(pos[jid]-primary[jid]+alpha*lambda_follow[i])/denominator
                    pos[jid]=pos[jid]+w*dl
                    lambda_follow[i]+=dl
            # Explicit world contacts are hard unilateral constraints. Since
            # contact is last, *final* residuals still decide acceptance.
            for jid in dynamic:
                for collider in policy.planes:
                    n=np.asarray(collider.normal,dtype=np.float64)
                    C=float(np.dot(pos[jid]-collider.point,n)
                            -collider.margin-policy.collision_margin)
                    if C<0.:
                        depth=-C
                        pos[jid]=pos[jid]+depth*n
                        touch_count+=1
                        if policy.static_friction>0.:
                            key=(jid,collider.collider_id)
                            contact_normal_budget[key]=contact_normal_budget.get(key,0.)+depth
                            pos[jid],friction_applied=apply_xpbd_coulomb_friction_v1(
                                pos[jid],before[jid],n,contact_normal_budget[key],
                                static_friction=policy.static_friction,
                                dynamic_friction=policy.dynamic_friction,
                            )
                            friction_corrections+=int(friction_applied)
                for collider in policy.spheres:
                    diff=pos[jid]-collider.center
                    length=float(np.linalg.norm(diff))
                    radius=collider.radius+collider.margin+policy.collision_margin
                    if length<radius:
                        n=diff/length if length>1e-12 else np.array((1.,0.,0.))
                        depth=radius-length
                        pos[jid]=pos[jid]+depth*n
                        touch_count+=1
                        if policy.static_friction>0.:
                            key=(jid,collider.collider_id)
                            contact_normal_budget[key]=contact_normal_budget.get(key,0.)+depth
                            pos[jid],friction_applied=apply_xpbd_coulomb_friction_v1(
                                pos[jid],before[jid],n,contact_normal_budget[key],
                                static_friction=policy.static_friction,
                                dynamic_friction=policy.dynamic_friction,
                            )
                            friction_corrections+=int(friction_applied)
                for collider in policy.joint_spheres:
                    if jid in excluded_by_collider[collider.collider_id]:
                        continue
                    diff=pos[jid]-substep_joint_centers[collider.collider_id]
                    length=float(np.linalg.norm(diff))
                    radius=collider.radius+collider.margin+policy.collision_margin
                    if length<radius:
                        n=diff/length if length>1e-12 else np.array((1.,0.,0.))
                        depth=radius-length
                        pos[jid]=pos[jid]+depth*n
                        touch_count+=1
                        if policy.static_friction>0.:
                            key=(jid,collider.collider_id)
                            contact_normal_budget[key]=contact_normal_budget.get(key,0.)+depth
                            pos[jid],friction_applied=apply_xpbd_coulomb_friction_v1(
                                pos[jid],before[jid],n,contact_normal_budget[key],
                                static_friction=policy.static_friction,
                                dynamic_friction=policy.dynamic_friction,
                                collider_step_displacement=joint_step_displacements[
                                    collider.collider_id
                                ],
                            )
                            friction_corrections+=int(friction_applied)
            if self_topology is not None:
                self_result=evaluate_surface_self_contacts_v1(
                    pos,mass,self_topology,
                    thickness=policy.self_collision_thickness,
                    cell_size=self_cell_size,
                    compliance=policy.self_collision_compliance,
                    step_seconds=h,
                    max_pairs=policy.max_self_collision_pairs,
                    max_cells=policy.max_self_collision_cells,
                    lambdas=lambda_self,project=True,**edge_query_kw,
                )
                self_contact_projections+=self_result.projections
                self_contact_max_candidates=max(
                    self_contact_max_candidates,self_result.candidate_pairs,
                )
            if policy.body_mesh_colliders:
                body_result=resolve_xpbd_body_mesh_contact_v1(
                    pos,before,body_start,body_end,dynamic,
                    policy.body_mesh_colliders,
                    max_candidates=policy.max_body_mesh_candidates,
                    project=True,
                )
                body_contact_projections+=body_result.projections
                body_contact_swept_hits+=body_result.swept_hits
                body_contact_max_candidates=max(
                    body_contact_max_candidates,body_result.candidates,
                )
        if sweep_start is not None:
            if policy.self_collision_swept_recovery:
                # Recovery preserves prescribed pin and body endpoints.
                # Requalify stretch, area and discrete contact
                # after EVERY candidate displacement change, before velocity.
                def endpoint_ok(candidate):
                    nonlocal recovery_body_endpoint_checks
                    stretch=max((abs(float(np.linalg.norm(candidate[a]-candidate[b]))-rest)/rest
                        for a,b,rest in domain.stretch_edges),default=0.)
                    area=max((abs(_triangle_area(*(candidate[v] for v in f))-A)/A
                        for f,A in zip(domain.selected_faces,domain.triangle_rest_areas)),default=0.)
                    if (stretch>policy.max_stretch_relative_error or area>policy.max_area_relative_error):
                        return False
                    diagnostic=evaluate_surface_self_contacts_v1(candidate,mass,self_topology,
                        thickness=policy.self_collision_thickness,cell_size=self_cell_size,
                        max_pairs=policy.max_self_collision_pairs,max_cells=policy.max_self_collision_cells,
                        project=False,**edge_query_kw)
                    if diagnostic.maximum_penetration>policy.max_contact_penetration:
                        return False
                    if policy.self_collision_swept_recovery_body_mesh:
                        recovery_body_endpoint_checks+=1
                        # Read-only CCD on the entire revised trajectory.
                        # Check pins too; they are never moved by recovery.
                        result=resolve_xpbd_body_mesh_contact_v1(
                            candidate,sweep_start,body_start,body_end,tuple(domain.vertex_ids),
                            policy.body_mesh_colliders,max_candidates=policy.max_body_mesh_candidates,
                            project=False)
                        if result.unresolved_sweeps or result.max_penetration>policy.max_contact_penetration:
                            return False
                    return True
                recovered,recovery=recover_linear_surface_sweep_v1(sweep_start,pos,self_topology,
                    dynamic_ids=dynamic,clearance=policy.self_collision_thickness-policy.max_contact_penetration,
                    max_pairs=policy.max_self_collision_pairs,accept_endpoint=endpoint_ok,
                    allow_moving_pins=policy.self_collision_swept_recovery_moving_pins)
                if batch_particles:pos.replace_positions(recovered)
                else:pos=recovered
                recovery_moving_pin_substeps+=int(recovery.moving_pins)
                sweep=recovery.certificate
                recovery_attempts+=recovery.rejected_attempts
                recovery_min_fraction=min(recovery_min_fraction,recovery.accepted_fraction)
            else:
                sweep=certify_linear_surface_sweep_v1(sweep_start,pos,self_topology,
                    max_pairs=policy.max_self_collision_pairs)
            swept_candidates+=sweep.candidate_pairs
            swept_interval_visits+=sweep.interval_visits
            swept_broadphase_visits+=sweep.broadphase_visits
        if policy.body_mesh_colliders:
            # Anchored cloth roots cannot be moved by XPBD. If an authored
            # body surface intersects a pin, fail the contact court unless
            # that exact canonical vertex was explicitly excluded.
            pin_start={
                vid:prior_pins[vid]+(sub/steps)*(primary[vid]-prior_pins[vid])
                for vid in pins
            }
            pinned_final=resolve_xpbd_body_mesh_contact_v1(
                pos,pin_start,body_start,body_end,pins,
                policy.body_mesh_colliders,
                max_candidates=policy.max_body_mesh_candidates,
                project=False,
            )
            body_max_penetration=max(
                body_max_penetration,pinned_final.max_penetration,
            )
            body_contact_unresolved_sweeps+=pinned_final.unresolved_sweeps
            # Admission must check the *final* solved substep, not an
            # intermediate contact projection subsequently undone by stretch.
            body_final=resolve_xpbd_body_mesh_contact_v1(
                pos,before,body_start,body_end,dynamic,
                policy.body_mesh_colliders,
                max_candidates=policy.max_body_mesh_candidates,
                project=False,
            )
            body_max_penetration=max(
                body_max_penetration,body_final.max_penetration,
            )
            body_contact_unresolved_sweeps+=body_final.unresolved_sweeps
        if batch_particles:
            if particle_kernel is not None:
                native_particle_phase(2)
            else:
                particle_positions=constraint_positions[di]
                particle_velocity[:]=(particle_positions-particle_before)/h
                if not np.isfinite(particle_positions).all() or not np.isfinite(particle_velocity).all():
                    raise QualificationError("XPBD_SURFACE_NONFINITE_STEP")
            for i,jid in enumerate(dynamic):velocity[jid]=particle_velocity[i].copy()
        else:
            for jid in dynamic:
                velocity[jid]=(pos[jid]-before[jid])/h
                if (not np.isfinite(pos[jid]).all()
                        or not np.isfinite(velocity[jid]).all()):
                    raise QualificationError("XPBD_SURFACE_NONFINITE_STEP")
        ticks+=1

    max_stretch=max((
        abs(float(np.linalg.norm(pos[a]-pos[b]))-rest)/rest
        for a,b,rest in domain.stretch_edges
    ),default=0.)
    max_area=max((
        abs(_triangle_area(*(pos[v] for v in f))-A)/A
        for f,A in zip(domain.selected_faces,domain.triangle_rest_areas)
    ),default=0.)
    max_penetration=0.
    for jid in dynamic:
        for collider in policy.planes:
            max_penetration=max(max_penetration,max(0.,
                collider.margin+policy.collision_margin
                -float(np.dot(pos[jid]-collider.point,collider.normal))))
        for collider in policy.spheres:
            max_penetration=max(max_penetration,max(0.,
                collider.radius+collider.margin+policy.collision_margin
                -float(np.linalg.norm(pos[jid]-collider.center))))
        for collider in policy.joint_spheres:
            if jid in excluded_by_collider[collider.collider_id]:
                continue
            max_penetration=max(max_penetration,max(0.,
                collider.radius+collider.margin+policy.collision_margin
                -float(np.linalg.norm(pos[jid]-joint_centers[collider.collider_id]))))
    self_max_penetration=0.
    if self_topology is not None and steps>0:
        self_diagnostic=evaluate_surface_self_contacts_v1(
            pos,mass,self_topology,
            thickness=policy.self_collision_thickness,
            cell_size=self_cell_size,
            max_pairs=policy.max_self_collision_pairs,
            max_cells=policy.max_self_collision_cells,
            project=False,**edge_query_kw,
        )
        self_max_penetration=self_diagnostic.maximum_penetration
        self_contact_max_candidates=max(
            self_contact_max_candidates,self_diagnostic.candidate_pairs,
        )
    if policy.body_mesh_colliders and steps==0:
        # Admission/snapshot is not a simulation step. Still reject already
        # impossible pinned-root contact; no silent solver ownership change.
        pinned_check=resolve_xpbd_body_mesh_contact_v1(
            pos,{vid:pos[vid] for vid in pins},
            current_body,current_body,pins,
            policy.body_mesh_colliders,
            max_candidates=policy.max_body_mesh_candidates,
            project=False,check_sweeps=False,
        )
        if pinned_check.max_penetration>policy.max_contact_penetration:
            raise QualificationError("XPBD_BODY_PINNED_CONTACT_UNSATISFIABLE")
    state=XPBDSurfaceStateV1(
        domain_hash=domain.domain_hash,
        policy_hash=signature,
        primary_deformation_hash=primary_hash,
        particles=tuple(XPBDSurfaceParticleStateV1(
            jid,tuple(map(float,pos[jid])),tuple(map(float,velocity[jid]))
        ) for jid in dynamic),
        pinned_positions=tuple((jid,tuple(map(float,primary[jid]))) for jid in pins),
        ticks=ticks,frames=frames+int(steps>0),
        state_hash="",
        metadata={
            "authority":"EXPLICIT_XPBD_SURFACE_RUNTIME_STATE",
            "source_material_parameters_qualified":False,
            "training_authorized":False,
            "kinematic_joint_sphere_centers":[
                [cid,list(map(float,joint_centers[cid]))]
                for cid in sorted(joint_centers)
            ],
            **({
                "kinematic_body_mesh_vertices":[
                    [vid,list(map(float,current_body[vid]))] for vid in body_ids
                ]
            } if body_ids else {}),
        },
    )
    state=replace(state,state_hash=_state_hash(state))
    new_positions=tuple(
        tuple(map(float,pos[jid])) if jid in pos
        else tuple(map(float,primary[jid]))
        for jid in ids
    )
    deformation=replace(
        primary_deformation,
        positions=new_positions,
        metadata={
            **primary_deformation.metadata,
            "secondary_surface":"XPBD_CANONICAL_VERTEX_DEFORMATION_V1",
            "xpbd_surface_domain_hash":domain.domain_hash,
            "canonical_face_topology_unchanged":True,
            "source_material_parameters_qualified":False,
        },
    )
    status=("INITIALIZED_XPBD_SURFACE_UNSIMULATED" if previous_state is None
            else "SNAPSHOT_XPBD_SURFACE_NO_STEP" if steps==0
            else "PASS_XPBD_SURFACE_RUNTIME" if (
                max_stretch<=policy.max_stretch_relative_error
                and max_area<=policy.max_area_relative_error
                and max_penetration<=policy.max_contact_penetration
                and self_max_penetration<=policy.max_contact_penetration
                and body_max_penetration<=policy.max_contact_penetration
                and body_contact_unresolved_sweeps==0)
            else "FAIL_XPBD_SURFACE_CONSTRAINT_RESIDUAL")
    return XPBDSurfaceResultV1(
        deformation=deformation,state=state,status=status,
        max_stretch_relative_error=max_stretch,
        max_area_relative_error=max_area,
        max_contact_penetration=max_penetration,
        contact_projections=touch_count,substeps=steps,
        metadata={
            "solver_family":"XPBD_COMPLIANT_SURFACE_PARTICLES",
            "source_physics_truth_claimed":False,
            "same_canonical_mesh_and_face_addresses":True,
            "surface_self_triangle_collision_qualified":False,
            "discrete_vertex_triangle_edge_edge_contact_residual_qualified":bool(
                self_topology is not None and steps>0
                and status=="PASS_XPBD_SURFACE_RUNTIME"
            ),
            "self_collision_discrete_only":not policy.self_collision_swept_guard,
            **({"native_distance_kernel_sha256":prepared.native_distance[0].library_sha256,
                "native_distance_sweep_calls":native_distance_calls,
                "native_distance_bitwise_parity_claimed":False}
                if native_distance_calls else {}),
            **({"native_area_sweep_calls":native_area_calls,"native_area_bitwise_parity_claimed":False}
                if native_area_calls else {}),
            **({"native_particle_phase_calls":native_particle_calls,"native_particle_bitwise_parity_claimed":False}
                if native_particle_calls else {}),
            **({"native_edge_closest_calls":native_edge_calls} if native_edge_calls else {}),
            **({"native_triangle_closest_calls":native_triangle_calls} if native_triangle_calls else {}),
            **({"native_snapshot_bvh_calls":native_snapshot_calls,"native_snapshot_bvh_total_visits":native_snapshot_visits,
                "self_contact_candidate_policy":"SNAPSHOT_AABB_BVH_V1","grid_cell_limit_applies":False,
                "grid_projection_parity_claimed":False} if native_snapshot_calls else {}),
            **({"self_contact_linear_substep_sweep_guard_passed":steps>0,
                "self_contact_sweep_candidate_pairs":swept_candidates,
                "self_contact_sweep_interval_visits":swept_interval_visits,
                "self_contact_sweep_broadphase_visits":swept_broadphase_visits,
                "self_contact_continuous_projection_performed":False,
                "self_contact_internal_iteration_trajectory_certified":False}
                if policy.self_collision_swept_guard else {}),
            **({"self_contact_swept_recovery_enabled":True,
                "self_contact_swept_recovery_rejected_attempts":recovery_attempts,
                "self_contact_swept_recovery_minimum_fraction":recovery_min_fraction,
                "self_contact_linear_clearance_lower_bound":policy.self_collision_thickness-policy.max_contact_penetration,
                "self_contact_impulse_recovery_performed":False,
                "self_contact_moving_pin_recovery_enabled":policy.self_collision_swept_recovery_moving_pins,
                "self_contact_moving_pin_substeps":recovery_moving_pin_substeps,
                "self_contact_body_mesh_recovery_enabled":policy.self_collision_swept_recovery_body_mesh,
                "self_contact_body_endpoint_checks":recovery_body_endpoint_checks}
                if policy.self_collision_swept_recovery else {}),
            "self_contact_vertex_triangle_and_edge_edge_enabled":bool(self_topology),
            "self_contact_projections":self_contact_projections,
            "self_contact_max_candidate_pairs":self_contact_max_candidates,
            "self_contact_max_penetration":self_max_penetration,
            "body_mesh_contact_enabled":bool(policy.body_mesh_colliders),
            "body_mesh_contact_projections":body_contact_projections,
            "body_mesh_swept_vertex_triangle_hits":body_contact_swept_hits,
            "body_mesh_contact_max_candidate_pairs":body_contact_max_candidates,
            "body_mesh_contact_max_penetration":body_max_penetration,
            "body_mesh_unresolved_sweeps":body_contact_unresolved_sweeps,
            "body_mesh_point_triangle_linear_ccd_qualified":bool(
                policy.body_mesh_colliders and steps>0
                and all(c.swept_vertex_triangle_ccd for c in policy.body_mesh_colliders)
                and status=="PASS_XPBD_SURFACE_RUNTIME"
            ),
            "body_mesh_edge_edge_ccd_qualified":False,
            "explicit_joint_sphere_contact_enabled":bool(policy.joint_spheres),
            "friction_qualified":False,
            "declared_rigid_contact_coulomb_friction_qualified":bool(
                policy.static_friction>0. and steps>0
                and status=="PASS_XPBD_SURFACE_RUNTIME"
            ),
            "friction_contact_corrections":friction_corrections,
            "self_contact_friction_qualified":False,
            "dihedral_material_bending_qualified":False,
        },
    )
