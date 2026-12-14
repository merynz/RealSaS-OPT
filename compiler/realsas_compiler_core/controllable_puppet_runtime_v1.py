from __future__ import annotations

"""Consumer-first, 8-direction, 3D-mechanics controllable-puppet session.

Independent runtime design informed by (but does not copy) Spine 4.3's
bone/constraint update, slot/attachment state, clipping and hit-test separation.

This is a *geometry + interaction command consumer*. It does NOT render RGB
pixels, estimate a rig, invent attachment affinity, simulate secondary motion,
infer cloth physics policies or create source appearance. Absent capability evidence
raises QualificationError instead of quietly producing a convincing mock.
"""

from dataclasses import dataclass, field, replace
import math
from typing import Callable, Mapping

import numpy as np

from .mechanics_control_solver_v1 import (
    ControlTransformIRV1,
    DeformedMeshIRV1,
    MechanicsPoseIRV1, NativeAffineMechanicsPoseIRV1,
    deform_mesh_lbs_v1,
    solve_control_pose_v1, prepare_articulation_graph_v1,
    control_world_transforms_v1,
)
from .canonical_mesh_ir_v1 import CanonicalMeshIR, validate_canonical_mesh_domain_v1
from .playback_full_surface_v3 import (
    CameraProjectionV3,
    project_points_xyz_v3,
    qualify_camera_v3,
)
from .playback_runtime_v3 import (
    RuntimeV3FrameComposition,
    RuntimeV3Mesh,
    RuntimeV3PlaybackContract,
    RuntimeV3Vertex,
    validate_frame_composition_v3,
    validate_playback_runtime_v3_contract,
)
from .canonical_rig_ir_v2 import CanonicalRigIRV2, validate_canonical_rig_domain_v2, NATIVE_AFFINE_BIND_KEY_V2
from .canonical_skin_ir_v2 import CanonicalSkinIRV2, validate_canonical_skin_domain_v2
from .canonical_mechanics_ir_v1 import CanonicalMechanicsIRV1
from .mechanics_xpbd_domain_v1 import (
    XPBDSecondaryDomainV1, requalify_declared_xpbd_secondary_domain_v1,
)
from .mechanics_xpbd_secondary_v1 import (
    XPBDSecondaryPolicyV1, XPBDSecondaryStateV1,
    step_declared_xpbd_secondary_v1, xpbd_state_from_dict_v1,
)
from .mechanics_xpbd_surface_v1 import (
    XPBDSurfaceDomainV1, XPBDSurfacePolicyV1, XPBDSurfaceStateV1,
    requalify_declared_xpbd_surface_domain_v1,
    step_declared_xpbd_surface_v1, xpbd_surface_state_from_dict_v1,
    PreparedXPBDSurfaceV1, prepare_xpbd_surface_v1,
    resolve_declared_xpbd_surface_joint_positions_v1,
)
from .mechanics_live_runtime_v1 import (
    _strict_lineage, evaluate_mechanics_intervention_frame_v1,
)
from .types import QualificationError
from .graphics_runtime_v1 import (
    RuntimeGraphicsV1, validate_runtime_graphics_v1,
)
from .pose_depth_visibility_v1 import (
    PoseDepthPixelEvidenceV1, inspect_pose_depth_pixel_v1,
)
from .pose_depth_raster_v1 import (
    PoseDepthRasterV1, rasterize_pose_depth_v1,
)
from .mechanics_attachment_socket_runtime_v1 import (
    solve_attachment_socket_world_v1,
)


VIEW_IDS_V1 = tuple(f"V{i}" for i in range(8))
AlphaSampleV1 = Callable[[str, str, float, float], float]


@dataclass(frozen=True)
class RuntimeSelectionBindingV1:
    """Persistent source-qualified address, independent of current view."""
    attachment_id: str
    canonical_component_id: str
    source_support_evidence_id: str
    control_id: str | None = None
    selectable: bool = True


@dataclass(frozen=True)
class ControllablePuppetBundleV1:
    mesh: CanonicalMeshIR
    rig: CanonicalRigIRV2
    skin: CanonicalSkinIRV2
    playback: RuntimeV3PlaybackContract
    cameras_by_view: Mapping[str, Mapping]
    vertex_ids_by_attachment: Mapping[str, tuple[str, ...]]
    selection_bindings: tuple[RuntimeSelectionBindingV1, ...]
    product_revision_id: str
    product_qualification_receipt: str
    schema_version: str = "RealSaS.ControllablePuppetBundle.v1"
    graphics: RuntimeGraphicsV1 | None = None
    mechanics: CanonicalMechanicsIRV1 | None = None

    def validate(self) -> dict[str, CameraProjectionV3]:
        """Reject unaddressed topology and unqualified consumer input."""
        if self.schema_version != "RealSaS.ControllablePuppetBundle.v1":
            raise QualificationError("PUPPET_RUNTIME_SCHEMA_DRIFT")
        if not self.product_revision_id or not self.product_qualification_receipt:
            raise QualificationError("PUPPET_RUNTIME_PRODUCT_RECEIPT_REQUIRED")
        if self.rig.mesh_lineage_hash != self.mesh.mesh_lineage_hash:
            raise QualificationError("PUPPET_RUNTIME_RIG_MESH_LINEAGE_DRIFT")
        if self.skin.mesh_lineage_hash != self.mesh.mesh_lineage_hash:
            raise QualificationError("PUPPET_RUNTIME_SKIN_MESH_LINEAGE_DRIFT")
        if self.skin.deform_structure_hash != self.rig.deform_structure_hash:
            raise QualificationError("PUPPET_RUNTIME_SKIN_RIG_LINEAGE_DRIFT")
        # Sessions may receive already-instantiated IRs, bypassing the CAS
        # deserializers. Re-apply the same structural courts at the interaction
        # boundary instead of treating a matching hash as semantic proof.
        validate_canonical_mesh_domain_v1(self.mesh)
        validate_canonical_rig_domain_v2(self.rig)
        validate_canonical_skin_domain_v2(self.skin)
        if self.mechanics is not None:
            _strict_lineage(self.mesh, self.rig, self.skin, self.mechanics)
        if self.graphics is not None:
            validate_runtime_graphics_v1(
                self.graphics,
                canonical_mesh_hash=self.mesh.mesh_lineage_hash,
                face_count=len(self.mesh.faces),
            )
            mechanical_domains = {
                j.canonical_joint_id for j in self.rig.joints
            } | {c.canonical_control_id for c in self.rig.controls}
            if any(
                a["parent_mechanical_domain_id"] not in mechanical_domains
                for a in self.graphics.attachments
            ):
                raise QualificationError("PUPPET_RUNTIME_GRAPHICS_MECHANICAL_PARENT_UNBOUND")
        validate_playback_runtime_v3_contract(
            self.playback, required_view_ids=VIEW_IDS_V1,
        )
        if set(self.cameras_by_view) != set(VIEW_IDS_V1):
            raise QualificationError("PUPPET_RUNTIME_EIGHT_CAMERAS_REQUIRED")
        cameras = {
            view_id: qualify_camera_v3(
                self.cameras_by_view[view_id],
                view_id=view_id,
                view_index=index,
            )
            for index, view_id in enumerate(VIEW_IDS_V1)
        }

        canonical_ids = tuple(v.canonical_mesh_vertex_id for v in self.mesh.vertices)
        all_vertex_ids = set(canonical_ids)
        if not all_vertex_ids or len(all_vertex_ids) != len(canonical_ids):
            raise QualificationError("PUPPET_RUNTIME_CANONICAL_VERTEX_IDS")
        canonical_faces = {
            frozenset(face) for face in self.mesh.faces
        }
        required_attachments = {mesh.attachment_id for mesh in self.playback.meshes}
        if set(self.vertex_ids_by_attachment) != required_attachments:
            raise QualificationError("PUPPET_RUNTIME_ATTACHMENT_VERTEX_ADDRESS_COVERAGE")
        selection = {b.attachment_id: b for b in self.selection_bindings}
        if len(selection) != len(self.selection_bindings) or set(selection) != required_attachments:
            raise QualificationError("PUPPET_RUNTIME_SELECTION_BINDING_COVERAGE")
        controls = {c.canonical_control_id for c in self.rig.controls}
        for bound in selection.values():
            if not bound.canonical_component_id or not bound.source_support_evidence_id:
                raise QualificationError("PUPPET_RUNTIME_SELECTION_SOURCE_BINDING_REQUIRED")
            if bound.control_id is not None and bound.control_id not in controls:
                raise QualificationError("PUPPET_RUNTIME_PICK_CONTROL_UNBOUND")

        # A view variant can use a subset of the canonical mesh but cannot
        # invent another mesh or reorder its vertex addressing without proof.
        for variant in self.playback.meshes:
            ids = self.vertex_ids_by_attachment[variant.attachment_id]
            if not ids or len(ids) != len(variant.vertices):
                raise QualificationError("PUPPET_RUNTIME_VIEW_VERTEX_ADDRESS_MISMATCH")
            if len(set(ids)) != len(ids) or not set(ids).issubset(all_vertex_ids):
                raise QualificationError("PUPPET_RUNTIME_VIEW_VERTEX_ID_UNKNOWN")
            for tri in variant.triangles:
                face = frozenset(ids[i] for i in tri)
                if face not in canonical_faces:
                    raise QualificationError("PUPPET_RUNTIME_VIEW_FACE_TOPOLOGY_DRIFT")
        return cameras


@dataclass(frozen=True)
class PuppetGraphicsProjectionV1:
    """Pose-evaluated Graphics fragment addresses and triangle geometry.

    This is real reprojected canonical 3D geometry, not an RGB render.
    Presentation order/visibility remain *candidates* where the compiled
    view has evidence. Missing views remain unknown, never invisible.
    """
    graphics_hash: str
    view_id: str
    face_fragment_ids: tuple[str, ...]
    projected_faces: tuple[tuple[tuple[float, float, float], ...], ...]
    candidate_visible_fragment_ids: tuple[str, ...] | None
    candidate_presentation_order: tuple[str, ...] | None
    source_visibility_qualified: bool = False
    pose_conditioned_order_proven: bool = False


@dataclass(frozen=True)
class PuppetRuntimeFrameV1:
    """Projected draw-command geometry, NOT a rendered pixel/CAA image."""
    view_id: str
    meshes: tuple[RuntimeV3Mesh, ...]
    composition: RuntimeV3FrameComposition
    pose: MechanicsPoseIRV1 | NativeAffineMechanicsPoseIRV1
    deformed: DeformedMeshIRV1
    product_revision_id: str
    authority: str = "QUALIFIED_SOURCE_GEOMETRY_INTERACTION_CONSUMER"
    graphics_projection: PuppetGraphicsProjectionV1 | None = None
    # These are exact AXIS anchor poses on the same Mechanics frame. They are
    # editor handles, not new contacts, held-prop geometry or source truth.
    socket_world_positions: Mapping[str, tuple[float, float, float]] = field(default_factory=dict)
    socket_view_positions: Mapping[str, tuple[float, float, float]] = field(default_factory=dict)
    socket_source_contact_qualified: bool = False
    xpbd_secondary_state: XPBDSecondaryStateV1 | None = None
    xpbd_surface_state: XPBDSurfaceStateV1 | None = None
    rigid_socket_residuals: Mapping[str,float] = field(default_factory=dict)
    articulated_root_residuals: Mapping[str,float] = field(default_factory=dict)
    candidate_pin_residuals: Mapping[str,float] = field(default_factory=dict)
    native_affine_goal_receipt: Mapping | None = None


@dataclass(frozen=True)
class PuppetPickV1:
    view_id: str
    attachment_id: str
    canonical_component_id: str
    source_support_evidence_id: str
    canonical_face_vertex_ids: tuple[str, str, str]
    barycentric: tuple[float, float, float]
    depth: float
    control_id: str | None


def _barycentric_2d(
    x: float, y: float, a: RuntimeV3Vertex, b: RuntimeV3Vertex, c: RuntimeV3Vertex,
) -> tuple[float, float, float] | None:
    denom = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y)
    if abs(denom) <= 1e-12:
        return None
    w0 = ((b.y - c.y) * (x - c.x) + (c.x - b.x) * (y - c.y)) / denom
    w1 = ((c.y - a.y) * (x - c.x) + (a.x - c.x) * (y - c.y)) / denom
    w2 = 1.0 - w0 - w1
    if min(w0, w1, w2) < -1e-8:
        return None
    return w0, w1, w2


class ControllablePuppetSessionV1:
    """Mutable controls and selection; frozen mesh/rig/skin/source addresses."""

    def __init__(self, bundle: ControllablePuppetBundleV1, *, native_distance_kernel=None) -> None:
        # Trusted host injection only. Product data never chooses or loads
        # executable code; default sessions retain the Python reference path.
        if native_distance_kernel is not None:
            from .mechanics_native_distance_kernel_v1 import NativeDistanceKernelV1
            if type(native_distance_kernel) is not NativeDistanceKernelV1:
                raise QualificationError("PUPPET_NATIVE_SURFACE_KERNEL_DOMAIN")
        self._native_surface_kernel=native_distance_kernel
        self.bundle = bundle
        self.cameras = bundle.validate()
        # Session geometry is immutable; prepare incidence once, not a
        # full quotient face scan in each interactive frame.
        from types import MappingProxyType
        from .canonical_material_incidence_v1 import canonical_material_representatives_v1
        relation=canonical_material_representatives_v1(bundle.mesh)
        self._material_incidence_relation=None if relation is None else MappingProxyType(relation)
        self.view_index = 0
        self.control_states: dict[str, ControlTransformIRV1] = {}
        self.active_attachments = {
            slot.slot_id: slot.default_attachment_id
            for slot in bundle.playback.slots
        }
        self.selected: PuppetPickV1 | None = None
        self._controls = {c.canonical_control_id: c for c in bundle.rig.controls}
        self._prepared_articulation = (None if NATIVE_AFFINE_BIND_KEY_V2 in bundle.rig.metadata
            else prepare_articulation_graph_v1(bundle.rig))
        self._binding = {x.attachment_id: x for x in bundle.selection_bindings}
        self._mechanics_solver_mode = "FABRIK_V1"
        self._pinned_contact_control_ids: tuple[str, ...] = ()
        self._pinned_world_targets: Mapping[str, tuple[float, float, float]] | None = None
        self._xpbd_domain: XPBDSecondaryDomainV1 | None = None
        self._xpbd_policy: XPBDSecondaryPolicyV1 | None = None
        self._xpbd_state: XPBDSecondaryStateV1 | None = None
        self._xpbd_surface_domain: XPBDSurfaceDomainV1 | None = None
        self._xpbd_surface_policy: XPBDSurfacePolicyV1 | None = None
        self._xpbd_surface_state: XPBDSurfaceStateV1 | None = None
        self._prepared_xpbd_surface: PreparedXPBDSurfaceV1 | None = None
        self._source_pin_activation=None
        self._candidate_pin_activation=None
        self._rigid_socket_activations={}
        self._articulated_root_activations={}
        self._attachment_program=None
        self._native_primary_pose=None
        self._native_goal_program=None
        self._native_goal_program_pin=None
        self._native_goal_state_index=None

    def _attachment_protected_vertices(self,prepared=None):
        rigid=list(self._rigid_socket_activations.values())
        articulated=list(self._articulated_root_activations.values())
        if prepared is not None:
            if prepared.mode=="RIGID_SOCKET":
                rigid.append(prepared)
            elif prepared.mode=="ARTICULATED_ROOT":
                articulated.append(prepared)
            else:
                raise QualificationError("PUPPET_ATTACHMENT_MODE_INVALID")
        protected={v for p in rigid for v in p.checked_vertex_ids}
        for p in articulated:
            protected.update(p.held_vertex_ids)
            protected.update(self.bundle.mesh.faces[p.declaration.holder_face_index])
        if self._candidate_pin_activation is not None:
            p=self._candidate_pin_activation
            protected.update(p.domain.pinned_vertex_ids)
            protected.update(self.bundle.mesh.faces[p.holder_face_index])
        return protected

    def _check_attachment_physics_overlap(self,*,prepared=None,surface=None,secondary=None):
        protected=self._attachment_protected_vertices(prepared)
        if surface is not None and protected.intersection(surface.dynamic_vertex_ids):
            raise QualificationError("PUPPET_ATTACHMENT_SURFACE_DOUBLE_OWNERSHIP")
        if secondary is not None and protected.intersection(
            v for region in secondary.regions for v in region.skinned_vertex_ids
        ):
            raise QualificationError("PUPPET_ATTACHMENT_SECONDARY_DOUBLE_OWNERSHIP")

    def _validate_attachment_activation_edge(self,declaration):
        edges=[p.declaration for p in (*self._rigid_socket_activations.values(),
                                      *self._articulated_root_activations.values())]
        if self._candidate_pin_activation is not None:
            edges.append(self._candidate_pin_activation.declaration)
        if any(x.attachment_id==declaration.attachment_id or
               x.held_component_id==declaration.held_component_id for x in edges):
            raise QualificationError("PUPPET_ATTACHMENT_MULTIPLE_HOLDERS_OR_ID")
        if (self._source_pin_activation is not None and
            self._source_pin_activation.canonical_component_id==declaration.held_component_id):
            raise QualificationError("PUPPET_ATTACHMENT_MODE_DOUBLE_OWNERSHIP")
        graph={x.held_component_id:x.holder_component_id for x in (*edges,declaration)}
        for start in graph:
            seen=set()
            while start in graph:
                if start in seen:
                    raise QualificationError("PUPPET_ATTACHMENT_CYCLE")
                seen.add(start);start=graph[start]

    def enable_source_qualified_articulated_root(self,*,declaration,
            trusted_contact_registry:Mapping,host_probe,auxiliary_probe):
        from .mechanics_articulated_root_authority_v1 import prepare_articulated_root_v1
        if self.bundle.mechanics is None:
            raise QualificationError("PUPPET_ARTICULATED_ROOT_MECHANICS_REQUIRED")
        prepared=prepare_articulated_root_v1(
            self.bundle.mesh,self.bundle.rig,self.bundle.skin,self.bundle.mechanics,
            declaration=declaration,trusted_contact_registry=trusted_contact_registry,
            host_probe=host_probe,auxiliary_probe=auxiliary_probe)
        return self._activate_prepared_articulated_root_v1(prepared)

    def enable_candidate_articulated_root(self,*,declaration,rig_receipt,skin_receipt,
            host_probe,auxiliary_probe):
        from .mechanics_articulated_root_authority_v1 import prepare_candidate_articulated_root_v1
        if self.bundle.mechanics is None:
            raise QualificationError("PUPPET_ARTICULATED_ROOT_MECHANICS_REQUIRED")
        prepared=prepare_candidate_articulated_root_v1(
            self.bundle.mesh,self.bundle.rig,self.bundle.skin,self.bundle.mechanics,
            declaration=declaration,rig_receipt=rig_receipt,skin_receipt=skin_receipt,
            host_probe=host_probe,auxiliary_probe=auxiliary_probe)
        return self._activate_prepared_articulated_root_v1(prepared)

    def _activate_prepared_articulated_root_v1(self,prepared):
        declaration=prepared.declaration
        self._validate_attachment_activation_edge(declaration)
        self._check_attachment_physics_overlap(prepared=prepared,
            surface=self._xpbd_surface_domain,secondary=self._xpbd_domain)
        # Recheck the CURRENT solved pose on a shallow session fork; frame()
        # only commits immutable temporal states to that fork on success.
        from copy import copy
        staged=copy(self)
        staged._articulated_root_activations={**self._articulated_root_activations,
                                     declaration.attachment_id:prepared}
        staged.frame()
        self._articulated_root_activations[declaration.attachment_id]=prepared
        self._attachment_program=None
        return prepared

    def disable_source_qualified_articulated_root(self,attachment_id:str):
        if attachment_id not in self._articulated_root_activations:
            raise QualificationError("PUPPET_ARTICULATED_ROOT_NOT_ACTIVE")
        del self._articulated_root_activations[attachment_id]
        self._attachment_program=None

    def enable_source_qualified_rigid_socket(self,*,declaration,trusted_contact_registry:Mapping):
        """Explicit runtime activation; never repair or overwrite MIRA skin."""
        from .mechanics_rigid_socket_authority_v1 import prepare_rigid_socket_v1
        if self.bundle.mechanics is None:
            raise QualificationError("PUPPET_RIGID_SOCKET_MECHANICS_REQUIRED")
        prepared=prepare_rigid_socket_v1(
            self.bundle.mesh,self.bundle.rig,self.bundle.skin,self.bundle.mechanics,
            declaration=declaration,trusted_contact_registry=trusted_contact_registry)
        return self._activate_prepared_rigid_socket_v1(prepared)

    def enable_candidate_rigid_socket(self,*,declaration,rig_receipt,skin_receipt):
        """Explicit editor/compiler choice; never claims source contact."""
        from .mechanics_rigid_socket_authority_v1 import prepare_candidate_rigid_socket_v1
        if self.bundle.mechanics is None:
            raise QualificationError("PUPPET_RIGID_SOCKET_MECHANICS_REQUIRED")
        prepared=prepare_candidate_rigid_socket_v1(
            self.bundle.mesh,self.bundle.rig,self.bundle.skin,self.bundle.mechanics,
            declaration=declaration,rig_receipt=rig_receipt,skin_receipt=skin_receipt)
        return self._activate_prepared_rigid_socket_v1(prepared)

    def _activate_prepared_rigid_socket_v1(self,prepared):
        declaration=prepared.declaration
        self._validate_attachment_activation_edge(declaration)
        self._check_attachment_physics_overlap(prepared=prepared,
            surface=self._xpbd_surface_domain,secondary=self._xpbd_domain)
        # Recheck the CURRENT solved pose before committing activation.
        from copy import copy
        staged=copy(self)
        staged._rigid_socket_activations={**self._rigid_socket_activations,
                                     declaration.attachment_id:prepared}
        staged.frame()
        self._rigid_socket_activations[declaration.attachment_id]=prepared
        self._attachment_program=None
        return prepared

    def disable_source_qualified_rigid_socket(self,attachment_id:str):
        if attachment_id not in self._rigid_socket_activations:
            raise QualificationError("PUPPET_RIGID_SOCKET_NOT_ACTIVE")
        del self._rigid_socket_activations[attachment_id]
        self._attachment_program=None

    @property
    def source_pin_activation(self):
        """Current source-qualified activation, distinct from generic XPBD."""
        return self._source_pin_activation

    def enable_source_qualified_open_surface(
        self, *, program, trusted_native_pin_registry: Mapping,
        trusted_compiler_transport_registry: Mapping,
        policy: XPBDSurfacePolicyV1,
    ):
        """Explicitly activate a verified native pin program on this bundle.

        Re-run the source and transport courts here rather than accepting a
        caller-constructed activation object. Generic XPBD remains a separate
        artist-declared route, with no source authority. Policy parameters
        are explicitly supplied by the caller, not inferred from pin truth.
        """
        from .mechanics_source_qualified_surface_pin_v1 import (
            prepare_source_qualified_open_surface_xpbd_v1,
        )
        if self.bundle.mechanics is None:
            raise QualificationError("PUPPET_XPBD_SURFACE_MECHANICS_REQUIRED")
        activation=prepare_source_qualified_open_surface_xpbd_v1(
            mesh=self.bundle.mesh,rig=self.bundle.rig,skin=self.bundle.skin,
            mechanics=self.bundle.mechanics,program=program,
            trusted_native_pin_registry=trusted_native_pin_registry,
            trusted_compiler_transport_registry=trusted_compiler_transport_registry,
        )
        if any(p.declaration.held_component_id==activation.canonical_component_id
               for p in (*self._rigid_socket_activations.values(),
                         *self._articulated_root_activations.values())):
            raise QualificationError("PUPPET_ATTACHMENT_MODE_DOUBLE_OWNERSHIP")
        if not isinstance(policy,XPBDSurfacePolicyV1) or policy.domain_hash!=activation.domain.domain_hash:
            raise QualificationError("PUPPET_SOURCE_PIN_POLICY_DOMAIN_DRIFT")
        # Existing runtime requalifies the domain, enforces disjoint
        # physics ownership and runs initialization before changing state.
        self.enable_declared_xpbd_surface(activation.domain,policy)
        self._source_pin_activation=activation
        self._attachment_program=None
        return activation

    @property
    def candidate_pin_activation(self):
        return self._candidate_pin_activation

    def enable_candidate_open_surface(self,*,declaration,rig_receipt,skin_receipt,host_probe,policy):
        from .mechanics_candidate_open_pin_v1 import prepare_candidate_open_pin_v1
        if self.bundle.mechanics is None or self._xpbd_surface_domain is not None:
            raise QualificationError("PUPPET_CANDIDATE_PIN_CLEAN_SURFACE_REQUIRED")
        prepared=prepare_candidate_open_pin_v1(self.bundle.mesh,self.bundle.rig,self.bundle.skin,
            self.bundle.mechanics,declaration=declaration,rig_receipt=rig_receipt,
            skin_receipt=skin_receipt,host_probe=host_probe)
        self._validate_attachment_activation_edge(declaration)
        if not isinstance(policy,XPBDSurfacePolicyV1) or policy.domain_hash!=prepared.domain.domain_hash:
            raise QualificationError("PUPPET_CANDIDATE_PIN_POLICY_DOMAIN")
        from copy import copy
        stage=copy(self)
        stage.enable_declared_xpbd_surface(prepared.domain,policy)
        stage._candidate_pin_activation=prepared
        stage._check_attachment_physics_overlap(secondary=stage._xpbd_domain)
        stage.frame()
        self._xpbd_surface_domain=stage._xpbd_surface_domain
        self._xpbd_surface_policy=stage._xpbd_surface_policy
        self._xpbd_surface_state=stage._xpbd_surface_state
        self._prepared_xpbd_surface=stage._prepared_xpbd_surface
        self._candidate_pin_activation=prepared
        self._attachment_program=None
        return prepared

    def enable_declared_xpbd_surface(
        self, domain: XPBDSurfaceDomainV1, policy: XPBDSurfacePolicyV1,
    ) -> None:
        if self.bundle.mechanics is None:
            raise QualificationError("PUPPET_XPBD_SURFACE_MECHANICS_REQUIRED")
        requalify_declared_xpbd_surface_domain_v1(
            self.bundle.mesh,self.bundle.rig,self.bundle.skin,
            self.bundle.mechanics,domain,
        )
        self._check_attachment_physics_overlap(surface=domain)
        if self._xpbd_domain is not None:
            active_joint_vertices={
                vid for region in self._xpbd_domain.regions
                for vid in region.skinned_vertex_ids
            }
            if set(domain.dynamic_vertex_ids) & active_joint_vertices:
                raise QualificationError("PUPPET_XPBD_SURFACE_DOUBLE_OWNERSHIP")
        primary,base=self._solve_primary_v1()
        if self._xpbd_policy is not None:
            if self._xpbd_domain is None:
                raise QualificationError("PUPPET_XPBD_DOMAIN_REQUIRED")
            snapshot=step_declared_xpbd_secondary_v1(
                self.bundle.rig,primary,self._xpbd_domain,self._xpbd_policy,
                previous_state=self._xpbd_state)
            if snapshot.status not in ("INITIALIZED_XPBD_UNSIMULATED","SNAPSHOT_XPBD_NO_STEP"):
                raise QualificationError("PUPPET_XPBD_SURFACE_JOINT_SNAPSHOT_INVALID")
            primary=snapshot.pose
            base=deform_mesh_lbs_v1(
                self.bundle.mesh,self.bundle.rig,self.bundle.skin,primary)
        prepared_surface=(prepare_xpbd_surface_v1(domain,policy)
            if self._native_surface_kernel is None else
            prepare_xpbd_surface_v1(domain,policy,native_distance_kernel=self._native_surface_kernel))
        initial=step_declared_xpbd_surface_v1(
            self.bundle.mesh,base,domain,policy,prepared=prepared_surface,
            joint_world_positions=resolve_declared_xpbd_surface_joint_positions_v1(
                primary,policy,
            ),
        )
        if initial.status!="INITIALIZED_XPBD_SURFACE_UNSIMULATED":
            raise QualificationError("PUPPET_XPBD_SURFACE_ADMISSION_FAILED")
        self._xpbd_surface_domain=domain
        self._xpbd_surface_policy=policy
        self._prepared_xpbd_surface=prepared_surface
        self._xpbd_surface_state=None
        self._source_pin_activation=None
        self._candidate_pin_activation=None
        self._attachment_program=None

    def disable_declared_xpbd_surface(self) -> None:
        self._xpbd_surface_domain=None
        self._xpbd_surface_policy=None
        self._prepared_xpbd_surface=None
        self._xpbd_surface_state=None
        self._source_pin_activation=None
        self._candidate_pin_activation=None
        self._attachment_program=None

    def reset_declared_xpbd_surface(self) -> None:
        self._xpbd_surface_state=None

    def export_xpbd_surface_runtime_state(self) -> dict:
        if self._xpbd_surface_state is None:
            raise QualificationError("PUPPET_XPBD_SURFACE_STATE_NOT_INITIALIZED")
        return self._xpbd_surface_state.to_dict()

    def restore_xpbd_surface_runtime_state(self, payload: Mapping) -> None:
        if self._xpbd_surface_domain is None or self._xpbd_surface_policy is None:
            raise QualificationError("PUPPET_XPBD_SURFACE_POLICY_REQUIRED_FOR_RESTORE")
        decoded=xpbd_surface_state_from_dict_v1(payload)
        pose,_=self._solve_primary_v1()
        if self._xpbd_policy is not None:
            if self._xpbd_domain is None or self._xpbd_state is None:
                raise QualificationError("PUPPET_XPBD_SURFACE_JOINT_STATE_REQUIRED")
            joint_snapshot=step_declared_xpbd_secondary_v1(
                self.bundle.rig,pose,self._xpbd_domain,self._xpbd_policy,
                previous_state=self._xpbd_state,
            )
            if joint_snapshot.status!="SNAPSHOT_XPBD_NO_STEP":
                raise QualificationError("PUPPET_XPBD_SURFACE_JOINT_SNAPSHOT_INVALID")
            pose=joint_snapshot.pose
        primary=deform_mesh_lbs_v1(
            self.bundle.mesh,self.bundle.rig,self.bundle.skin,pose,
        )
        snapshot=step_declared_xpbd_surface_v1(
            self.bundle.mesh,primary,self._xpbd_surface_domain,
            self._xpbd_surface_policy,previous_state=decoded,
            prepared=self._prepared_xpbd_surface,
            joint_world_positions=resolve_declared_xpbd_surface_joint_positions_v1(
                pose,self._xpbd_surface_policy,
            ),
        )
        if snapshot.status!="SNAPSHOT_XPBD_SURFACE_NO_STEP":
            raise QualificationError("PUPPET_XPBD_SURFACE_RESTORE_UNQUALIFIED")
        if snapshot.state!=decoded:
            raise QualificationError("PUPPET_XPBD_SURFACE_RESTORE_REPLAY_DRIFT")
        # A restored state must also survive the actual attachment and
        # graphics courts, before the live session is modified.
        from copy import copy
        staged=copy(self)
        staged._xpbd_surface_state=decoded
        staged.frame()
        self._xpbd_surface_state=decoded

    def enable_declared_xpbd_secondary(
        self,
        domain: XPBDSecondaryDomainV1,
        policy: XPBDSecondaryPolicyV1,
    ) -> None:
        """Enable only compiler-qualified, explicitly selected XPBD regions.

        The simulation is initialized on the first frame and thereafter
        advances ONLY when the caller provides dt_seconds. View changes,
        selection, Graphics depth queries and repeated frame() are snapshots.
        """
        if self.bundle.mechanics is None:
            raise QualificationError("PUPPET_XPBD_MECHANICS_PARENT_REQUIRED")
        if (
            domain.mesh_lineage_hash != self.bundle.mesh.mesh_lineage_hash
            or domain.rig_lineage_hash != self.bundle.rig.rig_lineage_hash
            or domain.skin_lineage_hash != self.bundle.skin.skin_lineage_hash
            or domain.mechanics_lineage_hash != self.bundle.mechanics.mechanics_lineage_hash
            or policy.domain_hash != domain.domain_hash
        ):
            raise QualificationError("PUPPET_XPBD_DOMAIN_LINEAGE_DRIFT")
        # Rebuild the surface/chain ownership proof from the current exact
        # canonical parents. Rehashed but altered domains are never accepted.
        requalify_declared_xpbd_secondary_domain_v1(
            self.bundle.mesh, self.bundle.rig, self.bundle.skin,
            self.bundle.mechanics, domain,
        )
        self._check_attachment_physics_overlap(secondary=domain)
        if self._xpbd_surface_domain is not None:
            selected_joint_vertices={
                vid for region in domain.regions
                for vid in region.skinned_vertex_ids
            }
            if set(self._xpbd_surface_domain.dynamic_vertex_ids) & selected_joint_vertices:
                raise QualificationError("PUPPET_XPBD_SURFACE_DOUBLE_OWNERSHIP")
        # Do not change selected policy/state unless initial admission passed.
        primary,_=self._solve_primary_v1()
        checked = step_declared_xpbd_secondary_v1(
            self.bundle.rig, primary, domain, policy,
        )
        if checked.status != "INITIALIZED_XPBD_UNSIMULATED":
            raise QualificationError("PUPPET_XPBD_INITIAL_ADMISSION_FAILED")
        self._xpbd_domain = domain
        self._xpbd_policy = policy
        self._xpbd_state = None

    def disable_declared_xpbd_secondary(self) -> None:
        self._xpbd_domain = None
        self._xpbd_policy = None
        self._xpbd_state = None

    def reset_declared_xpbd_secondary(self) -> None:
        self._xpbd_state = None

    def export_xpbd_runtime_state(self) -> dict:
        if self._xpbd_state is None:
            raise QualificationError("PUPPET_XPBD_STATE_NOT_INITIALIZED")
        return self._xpbd_state.to_dict()

    def restore_xpbd_runtime_state(self, payload: Mapping) -> None:
        if self._xpbd_domain is None or self._xpbd_policy is None:
            raise QualificationError("PUPPET_XPBD_POLICY_REQUIRED_FOR_RESTORE")
        state=xpbd_state_from_dict_v1(payload)
        # A read-only replay of the CURRENT primary pose is the admission
        # gate. Restoring after changing controls, rig/skin or runtime policy
        # is forbidden; no heuristic velocity/spring state is invented.
        primary,_=self._solve_primary_v1()
        snapshot=step_declared_xpbd_secondary_v1(
            self.bundle.rig, primary, self._xpbd_domain, self._xpbd_policy,
            previous_state=state,
        )
        if snapshot.status != "SNAPSHOT_XPBD_NO_STEP":
            raise QualificationError("PUPPET_XPBD_RESTORE_NOT_A_SNAPSHOT")
        if snapshot.state!=state:
            raise QualificationError("PUPPET_XPBD_RESTORE_REPLAY_DRIFT")
        from copy import copy
        staged=copy(self)
        staged._xpbd_state=state
        staged.frame()
        self._xpbd_state=state

    def enable_declared_multi_goal(
        self,
        *,
        pinned_contact_control_ids: tuple[str, ...] = (),
        pinned_world_targets: Mapping[str, tuple[float, float, float]] | None = None,
    ) -> None:
        """Opt into executable multi-goal/pinned-contact runtime, no new truth.

        Requires a typed CanonicalMechanics artifact. A pin is an explicit
        runtime goal, NOT source-observed contact. Missing/invalid constraints
        must fail closed; the old FABRIK path is never silently substituted.
        """
        if self.bundle.mechanics is None:
            raise QualificationError("PUPPET_RUNTIME_MULTI_GOAL_MECHANICS_PARENT_REQUIRED")
        # The research multi-goal solver currently accepts single-input IK
        # effectors; a two-input FABRIK pole is NOT silently discarded.
        # Keep the original FABRIK session active for such rigs.
        if any(
            c.operator_id != "IK"
            or len(c.input_canonical_control_ids) != 1
            or self._controls[c.input_canonical_control_ids[0]].control_kind != "IK_EFFECTOR"
            for c in self.bundle.rig.constraints
        ):
            raise QualificationError("PUPPET_RUNTIME_MULTI_GOAL_POLE_OR_OPERATOR_UNSUPPORTED")
        pins = pinned_contact_control_ids
        if (type(pins) is not tuple or len(pins) > 32
                or len(set(pins)) != len(pins)
                or any(p not in self._controls for p in pins)):
            raise QualificationError("PUPPET_RUNTIME_MULTI_GOAL_PINS_INVALID")
        supplied = None
        if pinned_world_targets is not None:
            if (not isinstance(pinned_world_targets, Mapping)
                    or set(pinned_world_targets) != set(pins)):
                raise QualificationError("PUPPET_RUNTIME_MULTI_GOAL_PIN_TARGET_DOMAIN")
            supplied = {}
            for control_id, xyz in pinned_world_targets.items():
                if (len(xyz) != 3
                        or not all(math.isfinite(float(v)) for v in xyz)):
                    raise QualificationError("PUPPET_RUNTIME_MULTI_GOAL_PIN_TARGET_INVALID")
                supplied[control_id] = tuple(map(float, xyz))
        self._mechanics_solver_mode = "DECLARED_MULTI_GOAL_V1"
        self._pinned_contact_control_ids = pins
        self._pinned_world_targets = supplied

    def disable_declared_multi_goal(self) -> None:
        self._mechanics_solver_mode = "FABRIK_V1"
        self._pinned_contact_control_ids = ()
        self._pinned_world_targets = None

    @property
    def view_id(self) -> str:
        return VIEW_IDS_V1[self.view_index]

    def set_view_index(self, index: int) -> None:
        if type(index) is not int or not 0 <= index < 8:
            raise QualificationError("PUPPET_RUNTIME_VIEW_INDEX_OUT_OF_RANGE")
        self.view_index = index

    def set_control(self, transform: ControlTransformIRV1) -> None:
        if NATIVE_AFFINE_BIND_KEY_V2 in self.bundle.rig.metadata:
            raise QualificationError("PUPPET_NATIVE_AFFINE_LEGACY_CONTROL_HOLD")
        if transform.canonical_control_id not in self._controls:
            raise QualificationError("PUPPET_RUNTIME_CONTROL_UNKNOWN")
        vals = tuple(transform.translation) + tuple(transform.rotation_quat_wxyz) + tuple(transform.scale)
        if not all(math.isfinite(float(v)) for v in vals):
            raise QualificationError("PUPPET_RUNTIME_CONTROL_NONFINITE")
        self.control_states[transform.canonical_control_id] = transform

    def drag_world(self, control_id: str, world_xyz: tuple[float, float, float]) -> None:
        if NATIVE_AFFINE_BIND_KEY_V2 in self.bundle.rig.metadata:
            raise QualificationError("PUPPET_NATIVE_AFFINE_LEGACY_CONTROL_HOLD")
        if control_id not in self._controls:
            raise QualificationError("PUPPET_RUNTIME_CONTROL_UNKNOWN")
        if len(world_xyz) != 3 or not all(math.isfinite(float(v)) for v in world_xyz):
            raise QualificationError("PUPPET_RUNTIME_DRAG_WORLD_INVALID")
        c = self._controls[control_id]
        target = np.asarray(world_xyz, dtype=np.float64)
        # Invert exactly the parent-space equation used by Mechanics:
        # world = parent_world + parent_R @ ((rest+delta-parent_rest) * parent_S).
        # This is a known affine inverse, NOT a guessed hidden 3D target.
        world = control_world_transforms_v1(
            self.bundle.rig, tuple(self.control_states.values()),
        )
        parent = c.parent_canonical_control_id
        if parent is None:
            local_position = target
        else:
            parent_position, parent_rotation, parent_scale = world[parent]
            if np.any(parent_scale <= 1e-12):
                raise QualificationError("PUPPET_RUNTIME_PARENT_SCALE_SINGULAR")
            parent_rest = np.asarray(self._controls[parent].rest_P, dtype=np.float64)
            local_position = parent_rest + (
                parent_rotation.T @ (target - parent_position)
            ) / parent_scale
        delta = local_position - np.asarray(c.rest_P, dtype=np.float64)
        if not np.isfinite(delta).all():
            raise QualificationError("PUPPET_RUNTIME_DRAG_PARENT_INVERSE_NONFINITE")
        # Drag changes the local translation channel only. The artist's rotation
        # and scale are not discarded by a subsequent mouse gesture.
        old = self.control_states.get(control_id, ControlTransformIRV1(control_id))
        self.set_control(replace(old, translation=tuple(float(v) for v in delta)))

    def drag_screen(self, control_id: str, x: float, y: float) -> None:
        """Mouse drag in orthographic camera plane, preserving handle depth.

        This DOES NOT infer a hidden 3D target from one 2D cursor: depth is a
        deliberate 'preserve current control depth' interaction policy.
        """
        if control_id not in self._controls:
            raise QualificationError("PUPPET_RUNTIME_CONTROL_UNKNOWN")
        if NATIVE_AFFINE_BIND_KEY_V2 in self.bundle.rig.metadata:
            raise QualificationError("PUPPET_NATIVE_AFFINE_LEGACY_CONTROL_HOLD")
        if not math.isfinite(x) or not math.isfinite(y):
            raise QualificationError("PUPPET_RUNTIME_SCREEN_CURSOR_NONFINITE")
        cam = self.cameras[self.view_id]
        reference = control_world_transforms_v1(
            self.bundle.rig, tuple(self.control_states.values()),
        )[control_id][0]
        origin = np.asarray(cam.origin)
        right = np.asarray(cam.right)
        up = np.asarray(cam.screen_up)
        forward = np.asarray(cam.forward)
        d = float(np.dot(reference - origin, forward))
        gx = (2.0 * float(x) / cam.resolution - 1) * cam.half_extent
        gy = (1.0 - 2.0 * float(y) / cam.resolution) * cam.half_extent
        target = origin + right * gx + up * gy + forward * d
        self.drag_world(control_id, tuple(float(v) for v in target))

    def set_attachment(self, slot_id: str, attachment_id: str | None) -> None:
        slot_ids = {s.slot_id for s in self.bundle.playback.slots}
        if slot_id not in slot_ids:
            raise QualificationError("PUPPET_RUNTIME_SLOT_UNKNOWN")
        if attachment_id is not None:
            variants = [
                m for m in self.bundle.playback.meshes
                if m.attachment_id == attachment_id and m.slot_id == slot_id
            ]
            if {m.view_id for m in variants} != set(VIEW_IDS_V1):
                raise QualificationError("PUPPET_RUNTIME_ATTACHMENT_NOT_BOUND_IN_ALL_VIEWS")
        self.active_attachments[slot_id] = attachment_id

    def _solve_primary_v1(self):
        """One selected primary solver for frames, admission and restore."""
        if NATIVE_AFFINE_BIND_KEY_V2 in self.bundle.rig.metadata:
            raise QualificationError("PUPPET_NATIVE_AFFINE_EXPLICIT_POSE_REQUIRED")
        if self._mechanics_solver_mode == "DECLARED_MULTI_GOAL_V1":
            if self.bundle.mechanics is None:
                raise QualificationError("PUPPET_RUNTIME_MULTI_GOAL_MECHANICS_PARENT_REQUIRED")
            executed = evaluate_mechanics_intervention_frame_v1(
                self.bundle.mesh, self.bundle.rig, self.bundle.skin,
                self.bundle.mechanics,
                overrides=tuple(self.control_states.values()),
                solver_mode="DECLARED_MULTI_GOAL_V1",
                pinned_contact_control_ids=self._pinned_contact_control_ids,
                pinned_world_targets=self._pinned_world_targets,
                multi_goal_jacobian_mode="ANALYTIC_RESEARCH_V1",
                max_allowed_constraint_residual=1e-3,
            )
            if executed.status != "PASS_MECHANICS_BEHAVIORAL_COURT":
                raise QualificationError(
                    "PUPPET_RUNTIME_MULTI_GOAL_UNQUALIFIED:"
                    + ",".join(executed.failures)
                )
            pose, deform = executed.pose, executed.deformation
        else:
            pose = solve_control_pose_v1(
                self.bundle.rig, tuple(self.control_states.values()),
                prepared_articulation=self._prepared_articulation,
            )
            deform = deform_mesh_lbs_v1(
                self.bundle.mesh, self.bundle.rig, self.bundle.skin, pose,
            )
        return pose,deform

    def enable_declared_native_affine_goals(self, program, *, expected_program_sha256):
        from copy import deepcopy
        from .mechanics_relative_attachment_bridge_v1 import validate_native_affine_editor_program_v1
        if self._native_goal_program is not None:
            raise QualificationError("PUPPET_NATIVE_AFFINE_PROGRAM_ALREADY_ENABLED")
        candidate=deepcopy(program)
        validate_native_affine_editor_program_v1(self.bundle.mesh,self.bundle.rig,self.bundle.skin,
            candidate,expected_program_sha256=expected_program_sha256)
        self._native_goal_program=candidate
        self._native_goal_program_pin=expected_program_sha256
        self._native_goal_state_index=None

    def disable_declared_native_affine_goals(self):
        self._native_goal_program=None
        self._native_goal_program_pin=None
        self._native_goal_state_index=None

    def frame(self, *, dt_seconds: float | None = None,
              execution_diagnostics: dict | None = None,
              native_affine_pose: NativeAffineMechanicsPoseIRV1 | None = None,
              native_goal_state_index: int | None = None) -> PuppetRuntimeFrameV1:
        if execution_diagnostics is not None and type(execution_diagnostics) is not dict:
            raise QualificationError("PUPPET_EXECUTION_DIAGNOSTICS_INVALID")
        from time import perf_counter_ns
        profiling=execution_diagnostics is not None
        start=perf_counter_ns() if profiling else 0
        native=NATIVE_AFFINE_BIND_KEY_V2 in self.bundle.rig.metadata
        native_goal_receipt=None;primary_native=None;goal_state=None
        if native or native_affine_pose is not None or native_goal_state_index is not None:
            primary_native=self._native_primary_pose if native_affine_pose is None else native_affine_pose
            if not native or type(primary_native) is not NativeAffineMechanicsPoseIRV1:
                raise QualificationError("PUPPET_NATIVE_AFFINE_EXPLICIT_POSE_REQUIRED")
            # No silent legacy rigid operator or physics dispatch on affine
            # commands. These owners still require their native lowering.
            if (dt_seconds is not None or self.control_states or self.bundle.rig.constraints
                    or self.bundle.rig.attachment_anchors
                    or self._mechanics_solver_mode!="FABRIK_V1"
                    or self._xpbd_policy is not None or self._xpbd_surface_policy is not None
                    or self._source_pin_activation is not None or self._candidate_pin_activation is not None
                    or self._rigid_socket_activations or self._articulated_root_activations
                    or self._attachment_program is not None):
                raise QualificationError("PUPPET_NATIVE_AFFINE_LEGACY_OPERATOR_HOLD")
            pose=primary_native
            if self._native_goal_program is not None:
                # Snapshot/view/pick replays the last committed PRIMARY and
                # exact timeline state, not accumulated corrected angles.
                goal_state=(self._native_goal_state_index if native_affine_pose is None
                            and native_goal_state_index is None else native_goal_state_index)
                if type(goal_state) is not int or goal_state<0:
                    raise QualificationError("PUPPET_NATIVE_AFFINE_GOAL_STATE_REQUIRED")
                from .mechanics_relative_attachment_bridge_v1 import execute_native_affine_editor_program_v1
                pose,native_goal_receipt=execute_native_affine_editor_program_v1(
                    self.bundle.mesh,self.bundle.rig,self.bundle.skin,primary_native,self._native_goal_program,
                    state_index=goal_state,expected_program_sha256=self._native_goal_program_pin)
            elif native_goal_state_index is not None:
                raise QualificationError("PUPPET_NATIVE_AFFINE_GOAL_PROGRAM_REQUIRED")
            deform=deform_mesh_lbs_v1(self.bundle.mesh,self.bundle.rig,self.bundle.skin,pose)
        else:
            pose,deform=self._solve_primary_v1()
        primary_done=perf_counter_ns() if profiling else 0
        xpbd_metrics=None;surface_metrics=None
        xpbd_next_state = self._xpbd_state
        if self._xpbd_policy is not None:
            if self._xpbd_domain is None:
                raise QualificationError("PUPPET_XPBD_DOMAIN_REQUIRED")
            xpbd = step_declared_xpbd_secondary_v1(
                self.bundle.rig, pose, self._xpbd_domain,
                self._xpbd_policy,
                previous_state=self._xpbd_state,
                dt_seconds=dt_seconds,
            )
            if xpbd.status not in {
                "INITIALIZED_XPBD_UNSIMULATED",
                "SNAPSHOT_XPBD_NO_STEP",
                "PASS_XPBD_SECONDARY_RUNTIME",
            }:
                raise QualificationError(
                    "PUPPET_XPBD_UNQUALIFIED:" + xpbd.status
                )
            pose=xpbd.pose
            deform=deform_mesh_lbs_v1(
                self.bundle.mesh, self.bundle.rig, self.bundle.skin, pose,
            )
            xpbd_next_state=xpbd.state
            if profiling:
                xpbd_metrics={"status":xpbd.status,"simulation_tick_count":xpbd.state.simulation_tick_count,
                    "state_digest":xpbd.state.state_digest}
        elif dt_seconds is not None and self._xpbd_surface_policy is None:
            raise QualificationError("PUPPET_XPBD_DT_WITHOUT_POLICY")
        secondary_done=perf_counter_ns() if profiling else 0
        surface_next_state=self._xpbd_surface_state
        if self._xpbd_surface_policy is not None:
            if self._xpbd_surface_domain is None:
                raise QualificationError("PUPPET_XPBD_SURFACE_DOMAIN_REQUIRED")
            surface=step_declared_xpbd_surface_v1(
                self.bundle.mesh,deform,self._xpbd_surface_domain,
                self._xpbd_surface_policy,
                previous_state=self._xpbd_surface_state,
                prepared=self._prepared_xpbd_surface,
                dt_seconds=dt_seconds,
                joint_world_positions=resolve_declared_xpbd_surface_joint_positions_v1(
                    pose,self._xpbd_surface_policy,
                ),
            )
            if surface.status not in {
                "INITIALIZED_XPBD_SURFACE_UNSIMULATED",
                "SNAPSHOT_XPBD_SURFACE_NO_STEP",
                "PASS_XPBD_SURFACE_RUNTIME",
            }:
                raise QualificationError(
                    "PUPPET_XPBD_SURFACE_UNQUALIFIED:"+surface.status
                )
            deform=surface.deformation
            surface_next_state=surface.state
            if profiling:
                surface_metrics={"status":surface.status,"substeps":surface.substeps,
                    "state_hash":surface.state.state_hash,"ticks":surface.state.ticks,
                    "max_stretch_relative_error":surface.max_stretch_relative_error,
                    "max_area_relative_error":surface.max_area_relative_error,
                    "max_contact_penetration":surface.max_contact_penetration,
                    "contact_projections":surface.contact_projections,
                    "solver_diagnostics":dict(surface.metadata)}
        surface_done=perf_counter_ns() if profiling else 0
        if tuple(deform.canonical_mesh_vertex_ids) != tuple(
            v.canonical_mesh_vertex_id for v in self.bundle.mesh.vertices
        ):
            raise QualificationError("PUPPET_RUNTIME_DEFORM_VERTEX_ID_DRIFT")
        # Optional diagnostic; no physical seam constraint or repair.
        if self._material_incidence_relation is not None:
            from .canonical_material_incidence_v1 import canonical_material_pose_gap_v1
            seam_gap=canonical_material_pose_gap_v1(self.bundle.mesh,deform,
                relation=self._material_incidence_relation)
            deform=replace(deform,metadata={**deform.metadata,"material_incidence_pose_gap":seam_gap})
        rigid_socket_residuals={}
        if self._rigid_socket_activations:
            from .mechanics_rigid_socket_authority_v1 import verify_rigid_socket_frame_v1
            for key,prepared in self._rigid_socket_activations.items():
                rigid_socket_residuals[key]=verify_rigid_socket_frame_v1(
                    self.bundle.mesh,self.bundle.rig,self.bundle.skin,pose,deform,prepared,
                    control_state=tuple(self.control_states.values()))
        articulated_root_residuals={}
        if self._articulated_root_activations:
            from .mechanics_articulated_root_authority_v1 import verify_articulated_root_frame_v1
            for key,prepared in self._articulated_root_activations.items():
                articulated_root_residuals[key]=verify_articulated_root_frame_v1(
                    self.bundle.mesh,self.bundle.rig,self.bundle.skin,pose,deform,prepared,
                    control_state=tuple(self.control_states.values()))
        candidate_pin_residuals={}
        if self._candidate_pin_activation is not None:
            from .mechanics_candidate_open_pin_v1 import verify_candidate_open_pin_frame_v1
            p=self._candidate_pin_activation
            candidate_pin_residuals[p.declaration.attachment_id]=verify_candidate_open_pin_frame_v1(
                self.bundle.mesh,self.bundle.rig,self.bundle.skin,pose,deform,p,
                control_state=tuple(self.control_states.values()))
        frame = RuntimeV3FrameComposition(
            view_id=self.view_id,
            draw_order_slot_ids=tuple(
                s.slot_id for s in sorted(
                    self.bundle.playback.slots, key=lambda x: x.setup_order,
                )
            ),
            active_attachment_by_slot=dict(self.active_attachments),
        )
        validate_frame_composition_v3(self.bundle.playback, frame)
        camera = self.cameras[self.view_id]
        socket_world = {} if native else solve_attachment_socket_world_v1(
            self.bundle.rig, pose, tuple(self.control_states.values()),
        )
        socket_view: dict[str, tuple[float, float, float]] = {}
        if socket_world:
            ordered = tuple(sorted(socket_world))
            projected_sockets = project_points_xyz_v3(
                np.asarray([socket_world[key] for key in ordered], dtype=np.float64),
                camera,
            )
            socket_view = {
                key: tuple(float(v) for v in projected_sockets[index])
                for index, key in enumerate(ordered)
            }
        xyz = {
            vertex_id: np.asarray(pos, dtype=np.float64)
            for vertex_id, pos in zip(
                deform.canonical_mesh_vertex_ids, deform.positions,
            )
        }
        visible = []
        for variant in self.bundle.playback.meshes:
            if variant.view_id != self.view_id:
                continue
            if frame.active_attachment_by_slot[variant.slot_id] != variant.attachment_id:
                continue
            ids = self.bundle.vertex_ids_by_attachment[variant.attachment_id]
            projected = project_points_xyz_v3(
                np.stack([xyz[x] for x in ids]), camera,
            )
            verts = tuple(RuntimeV3Vertex(
                float(projected[i, 0]), float(projected[i, 1]),
                float(projected[i, 2]), original.u, original.v,
            ) for i, original in enumerate(variant.vertices))
            visible.append(RuntimeV3Mesh(
                view_id=variant.view_id,
                mesh_id=variant.mesh_id,
                slot_id=variant.slot_id,
                attachment_id=variant.attachment_id,
                attachment_kind=variant.attachment_kind,
                topology_class=variant.topology_class,
                vertices=verts,
                triangles=variant.triangles,
            ))
        # Graphics Compiler's actual face/fragment ownership is now consumed
        # on the SAME newly deformed canonical vertices as interaction and
        # selection. No independent graphics mesh and no baked-frame fallback.
        graphics_projection = None
        graph = self.bundle.graphics
        if graph is not None:
            canonical_ids = tuple(
                vertex.canonical_mesh_vertex_id for vertex in self.bundle.mesh.vertices
            )
            indices = {vertex_id: i for i, vertex_id in enumerate(canonical_ids)}
            projected = project_points_xyz_v3(
                np.stack([xyz[vertex_id] for vertex_id in canonical_ids]),
                camera,
            )
            posed_faces = tuple(
                tuple(
                    tuple(float(c) for c in projected[indices[vertex_id]])
                    for vertex_id in triangle
                )
                for triangle in self.bundle.mesh.faces
            )
            addressed_view = next(
                (v for v in graph.views if v.view_index == self.view_index),
                None,
            )
            graphics_projection = PuppetGraphicsProjectionV1(
                graphics_hash=graph.runtime_graphics_hash,
                view_id=self.view_id,
                face_fragment_ids=tuple(
                    graph.fragment_ids[owner] for owner in graph.face_fragment_index
                ),
                projected_faces=posed_faces,
                candidate_visible_fragment_ids=(
                    None if addressed_view is None else tuple(
                        graph.fragment_ids[i]
                        for i in addressed_view.visible_fragment_indices
                    )
                ),
                candidate_presentation_order=(
                    None if addressed_view is None else tuple(
                        graph.fragment_ids[i]
                        for i in addressed_view.topological_fragment_order
                    )
                ),
            )
        result = PuppetRuntimeFrameV1(
            view_id=self.view_id,
            meshes=tuple(visible),
            composition=frame,
            pose=pose,
            deformed=deform,
            product_revision_id=self.bundle.product_revision_id,
            authority=("EXPLICIT_NATIVE_AFFINE_SURFACE_CANDIDATE" if native else
                "QUALIFIED_SOURCE_GEOMETRY_INTERACTION_CONSUMER"),
            graphics_projection=graphics_projection,
            socket_world_positions=socket_world,
            socket_view_positions=socket_view,
            xpbd_secondary_state=xpbd_next_state,
            xpbd_surface_state=surface_next_state,
            rigid_socket_residuals=rigid_socket_residuals,
            articulated_root_residuals=articulated_root_residuals,
            candidate_pin_residuals=candidate_pin_residuals,
            native_affine_goal_receipt=native_goal_receipt,
        )
        # Only commit temporal state after all canonical Graphics/Playback
        # projection and composition checks have succeeded.
        self._xpbd_state=xpbd_next_state
        self._xpbd_surface_state=surface_next_state
        if native:
            # Publish native primary/state only after successful projection.
            self._native_primary_pose=primary_native
            self._native_goal_state_index=goal_state
        if profiling:
            done=perf_counter_ns()
            execution_diagnostics.clear()
            execution_diagnostics.update({
                "primary_kinematics_lbs_ns":primary_done-start,
                "secondary_joint_physics_lbs_ns":secondary_done-primary_done,
                "surface_physics_ns":surface_done-secondary_done,
                "attachment_and_presentation_ns":done-surface_done,
                "session_frame_ns":done-start,
                "constraint_residuals":[[cid,float(v)] for cid,v in pose.constraint_residuals],
                "secondary":xpbd_metrics,"surface":surface_metrics,
            })
        return result

    def inspect_graphics_depth_raster(
        self, width: int, height: int,
        *, max_face_pixel_tests: int = 4_000_000,
    ) -> PoseDepthRasterV1:
        """On-demand full-frame face ownership on the current IK/LBS pose.

        This cannot produce RGB pixels, fill unobserved texture, or prove
        source-visible regions. Coplanar fronts remain explicitly ambiguous.
        """
        frame = self.frame()
        p = frame.graphics_projection
        if p is None:
            raise QualificationError("PUPPET_RUNTIME_GRAPHICS_DEPTH_REQUIRES_GRAPH")
        return rasterize_pose_depth_v1(
            view_id=p.view_id, graphics_hash=p.graphics_hash,
            projected_faces=p.projected_faces,
            face_fragment_ids=p.face_fragment_ids,
            width=width, height=height,
            max_face_pixel_tests=max_face_pixel_tests,
        )

    def inspect_graphics_depth_at(self, x: float, y: float) -> PoseDepthPixelEvidenceV1:
        """Source-agnostic pose-depth query on this session's IK/LBS geometry."""
        frame = self.frame()
        p = frame.graphics_projection
        if p is None:
            raise QualificationError("PUPPET_RUNTIME_GRAPHICS_DEPTH_REQUIRES_GRAPH")
        return inspect_pose_depth_pixel_v1(
            view_id=p.view_id, graphics_hash=p.graphics_hash,
            projected_faces=p.projected_faces,
            face_fragment_ids=p.face_fragment_ids,
            screen_x=x, screen_y=y,
        )

    def pick(
        self, x: float, y: float, *,
        sample_alpha: AlphaSampleV1,
    ) -> PuppetPickV1 | None:
        """Source-aware click on posed 3D triangles at currently selected view.

        We require caller-provided source-qualified UV alpha sampling. No
        'everything opaque' fallback: translucent empty pixels must not grab
        control handles. Clipped pick geometry is not yet supported.
        """
        if not callable(sample_alpha) or not math.isfinite(x) or not math.isfinite(y):
            raise QualificationError("PUPPET_RUNTIME_PICK_INPUT_INVALID")
        f = self.frame()
        if f.composition.clip_intervals:
            raise QualificationError("PUPPET_RUNTIME_CLIPPED_HIT_TEST_NOT_IMPLEMENTED")
        order = {slot_id: i for i, slot_id in enumerate(f.composition.draw_order_slot_ids)}
        candidates: list[tuple[tuple[float, int, str], PuppetPickV1]] = []
        for mesh in f.meshes:
            binding = self._binding[mesh.attachment_id]
            if not binding.selectable:
                continue
            ids = self.bundle.vertex_ids_by_attachment[mesh.attachment_id]
            for tri in mesh.triangles:
                a, b, c = (mesh.vertices[k] for k in tri)
                weights = _barycentric_2d(float(x), float(y), a, b, c)
                if weights is None:
                    continue
                u = sum(w * v.u for w, v in zip(weights, (a, b, c)))
                v = sum(w * vertex.v for w, vertex in zip(weights, (a, b, c)))
                alpha = float(sample_alpha(self.view_id, mesh.attachment_id, u, v))
                if not math.isfinite(alpha) or not 0 <= alpha <= 1:
                    raise QualificationError("PUPPET_RUNTIME_PICK_ALPHA_UNQUALIFIED")
                if alpha <= self.bundle.playback.visibility.alpha_cutout_threshold:
                    continue
                depth = sum(w * vertex.z for w, vertex in zip(weights, (a, b, c)))
                hit = PuppetPickV1(
                    view_id=self.view_id,
                    attachment_id=mesh.attachment_id,
                    canonical_component_id=binding.canonical_component_id,
                    source_support_evidence_id=binding.source_support_evidence_id,
                    canonical_face_vertex_ids=tuple(ids[k] for k in tri),
                    barycentric=weights, depth=depth,
                    control_id=binding.control_id,
                )
                candidates.append((
                    (depth, -order[mesh.slot_id], mesh.attachment_id), hit,
                ))
        self.selected = min(candidates, key=lambda pair: pair[0])[1] if candidates else None
        return self.selected


__all__ = [
    "ControllablePuppetBundleV1",
    "ControllablePuppetSessionV1",
    "PuppetRuntimeFrameV1",
    "PuppetGraphicsProjectionV1",
    "PuppetPickV1",
    "RuntimeSelectionBindingV1",
    "VIEW_IDS_V1",
]
