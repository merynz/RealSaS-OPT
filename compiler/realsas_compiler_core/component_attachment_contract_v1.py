from __future__ import annotations

"""BUSTED v1 persistent component / SLR / rig / attachment *proposal* ABI.

Source part, mesh connectivity, semantic layer, deformation chain, editable
component, directed attachment and 2D drawable are non-equivalent identities.
This validates structure and provenance boundaries. It does not grant source
truth, infer an author socket, run physics, or mint a Compiler PASS.

The active product may not yet serialize this entire sidecar; this file is a
versioned integration target, not a claim that its runtime is wired.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from typing import Literal

SCHEMA = "BUSTED.ComponentAttachmentGraph.v1"
COMPONENT_KINDS = (
    "BODY_CORE", "ANATOMICAL_APPENDAGE", "GARMENT", "ARMOR",
    "HAIR", "EQUIPMENT", "ORNAMENT", "OTHER",
)
PRESENTATION_ROLES = (
    "secondary_form", "focal_detail", "primary_form", "outer_covering",
)
DEFORMATION_MODES = ("SKINNED", "RIGID", "HYBRID", "NONE", "UNKNOWN")
SOCKET_PARENTS = ("JOINT", "CONTROL", "SURFACE", "WORLD")
ATTACHMENT_MODES = (
    "RIGID_SOCKET", "DEFORMABLE_PIN", "ARTICULATED_ROOT", "UNKNOWN",
)
EVIDENCE_STATES = (
    "SOURCE_OBSERVED", "MODEL_HYPOTHESIS", "ARTIST_DECLARED",
    "COMPILER_QUALIFIED",
)
SURFACE_AUTHORITY = ("SOURCE_QUALIFIED", "HYPOTHESIS", "UNKNOWN")
UNKNOWN = "UNKNOWN"


class ComponentGraphError(ValueError):
    pass


def _require(ok: bool, error: str) -> None:
    if not ok:
        raise ComponentGraphError(error)


def _id(value: object) -> bool:
    return type(value) is str and bool(value.strip()) and value.strip() == value


def _vec3(value: object) -> bool:
    return (type(value) is tuple and len(value) == 3
            and all(type(v) in (float, int) and math.isfinite(v) for v in value))


def _quat(value: object) -> bool:
    return (type(value) is tuple and len(value) == 4
            and all(type(v) in (float, int) and math.isfinite(v) for v in value)
            and abs(sum(v * v for v in value) - 1.0) <= 1.e-5)


def _sha64(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _unique(rows: tuple, attribute: str, code: str) -> set[str]:
    values = [getattr(row, attribute) for row in rows]
    _require(all(_id(x) for x in values) and len(set(values)) == len(values), code)
    return set(values)


@dataclass(frozen=True)
class ComponentV1:
    component_id: str
    kind: str
    subtype: str
    # Native mesh part addresses are NOT themselves stable editor components.
    source_part_ids: tuple[str, ...] = ()
    # May contain multiple disconnected TESSA component IDs. Source IDs are
    # never silently treated as current M* component IDs.
    canonical_mesh_component_ids: tuple[str, ...] = ()
    geometry_binding_sha256: str | None = None
    semantic_state: str = "UNKNOWN"

    def validate(self) -> None:
        _require(_id(self.component_id) and self.kind in COMPONENT_KINDS,
                 "COMPONENT_KIND_OR_ID")
        _require(_id(self.subtype) and self.semantic_state in SURFACE_AUTHORITY,
                 "COMPONENT_SEMANTIC_AUTHORITY")
        for group in (self.source_part_ids, self.canonical_mesh_component_ids):
            _require(type(group) is tuple and all(_id(x) for x in group)
                     and len(set(group)) == len(group), "COMPONENT_PART_ADDRESSES")
        _require(self.geometry_binding_sha256 is None or
                 _sha64(self.geometry_binding_sha256), "COMPONENT_GEOMETRY_SHA")


@dataclass(frozen=True)
class SurfaceRegionV1:
    region_id: str
    component_id: str
    role: str
    layer_rank: int | None
    # A source part is not a verified surface region/SLR role.
    source_face_addresses: tuple[str, ...] = ()
    authority: str = "UNKNOWN"
    source_review_receipt_sha256: str | None = None

    def validate(self) -> None:
        _require(_id(self.region_id) and _id(self.component_id),
                 "SURFACE_REGION_ID")
        _require(self.role in PRESENTATION_ROLES + (UNKNOWN,),
                 "SURFACE_REGION_ROLE")
        _require(self.layer_rank is None or
                 (type(self.layer_rank) is int and self.layer_rank >= 0),
                 "SURFACE_REGION_LAYER_RANK")
        _require(self.authority in SURFACE_AUTHORITY, "SURFACE_REGION_AUTHORITY")
        _require(type(self.source_face_addresses) is tuple and
                 all(_id(x) for x in self.source_face_addresses),
                 "SURFACE_REGION_FACE_ADDRESS")
        _require(self.source_review_receipt_sha256 is None or
                 _sha64(self.source_review_receipt_sha256),
                 "SURFACE_REGION_REVIEW_SHA")
        # Unknown is a *masked target*, not a valid positive label.
        if self.authority == "SOURCE_QUALIFIED":
            _require(self.role != UNKNOWN and bool(self.source_face_addresses)
                     and _sha64(self.source_review_receipt_sha256),
                     "SURFACE_REGION_QUALIFIED_PROOF_MISSING")
        if self.role == UNKNOWN:
            _require(self.authority != "SOURCE_QUALIFIED",
                     "SURFACE_REGION_UNKNOWN_AS_POSITIVE")


@dataclass(frozen=True)
class RigBindingV1:
    component_id: str
    mode: str
    # Native source joints vs canonical joints must not share an unmarked ID.
    canonical_joint_ids: tuple[str, ...] = ()
    canonical_chain_ids: tuple[str, ...] = ()
    canonical_rig_lineage_hash: str | None = None
    source_skin_evidence_sha256: str | None = None

    def validate(self) -> None:
        _require(_id(self.component_id) and self.mode in DEFORMATION_MODES,
                 "RIG_BINDING_COMPONENT_OR_MODE")
        for group in (self.canonical_joint_ids, self.canonical_chain_ids):
            _require(type(group) is tuple and
                     len(set(group)) == len(group) and all(_id(x) for x in group),
                     "RIG_BINDING_IDS")
        for digest in (self.canonical_rig_lineage_hash,
                       self.source_skin_evidence_sha256):
            _require(digest is None or _sha64(digest), "RIG_BINDING_SHA")
        if self.canonical_joint_ids or self.canonical_chain_ids:
            _require(_sha64(self.canonical_rig_lineage_hash),
                     "RIG_BINDING_MISSING_CANONICAL_RIG_LINEAGE")


@dataclass(frozen=True)
class SocketV1:
    socket_id: str
    host_component_id: str
    parent_kind: str
    parent_canonical_id: str
    local_position: tuple[float, float, float]
    local_rotation_xyzw: tuple[float, float, float, float]
    authority: str = "MODEL_HYPOTHESIS"
    evidence_sha256: str | None = None
    canonical_rig_lineage_hash: str | None = None

    def validate(self) -> None:
        _require(_id(self.socket_id) and _id(self.host_component_id)
                 and self.parent_kind in SOCKET_PARENTS
                 and _id(self.parent_canonical_id), "SOCKET_PARENT_OR_ID")
        _require(_vec3(self.local_position) and _quat(self.local_rotation_xyzw),
                 "SOCKET_FRAME_INVALID")
        _require(self.authority in EVIDENCE_STATES, "SOCKET_AUTHORITY")
        for digest in (self.evidence_sha256, self.canonical_rig_lineage_hash):
            _require(digest is None or _sha64(digest), "SOCKET_RECEIPT_SHA")
        if self.parent_kind in ("JOINT", "CONTROL"):
            _require(_sha64(self.canonical_rig_lineage_hash),
                     "SOCKET_RIG_LINEAGE_REQUIRED")
        if self.authority in ("SOURCE_OBSERVED", "COMPILER_QUALIFIED"):
            _require(_sha64(self.evidence_sha256),
                     "SOCKET_EVIDENCE_NOT_BOUND")


@dataclass(frozen=True)
class AttachmentV1:
    attachment_id: str
    # Direction is ALWAYS HELD -> HOLDER. Holder owns the socket.
    held_component_id: str
    holder_component_id: str
    holder_socket_id: str
    mode: str
    state: str = "MODEL_HYPOTHESIS"
    evidence_sha256: str | None = None
    # A detachable item may be temporarily held. None means no observed
    # interval; it never means the attachment is permanently active.
    active_interval_seconds: tuple[float, float] | None = None
    held_local_position: tuple[float, float, float] | None = None
    held_local_rotation_xyzw: tuple[float, float, float, float] | None = None

    def validate(self) -> None:
        _require(all(_id(x) for x in (
            self.attachment_id, self.held_component_id,
            self.holder_component_id, self.holder_socket_id,
        )), "ATTACHMENT_ENDPOINT_ID")
        _require(self.held_component_id != self.holder_component_id,
                 "ATTACHMENT_SELF_PARENT")
        _require(self.mode in ATTACHMENT_MODES and self.state in EVIDENCE_STATES,
                 "ATTACHMENT_MODE_OR_STATE")
        _require(self.evidence_sha256 is None or _sha64(self.evidence_sha256),
                 "ATTACHMENT_EVIDENCE_SHA")
        if self.state in ("SOURCE_OBSERVED", "COMPILER_QUALIFIED"):
            _require(_sha64(self.evidence_sha256),
                     "ATTACHMENT_SOURCE_PROOF_MISSING")
        if self.active_interval_seconds is not None:
            t = self.active_interval_seconds
            _require(type(t) is tuple and len(t) == 2
                     and all(type(x) in (float, int) and math.isfinite(x)
                             for x in t) and 0 <= t[0] < t[1],
                     "ATTACHMENT_ACTIVE_INTERVAL")
        # A complete grip uses position AND orientation, never position-only.
        _require((self.held_local_position is None) ==
                 (self.held_local_rotation_xyzw is None),
                 "ATTACHMENT_HELD_FRAME_PARTIAL")
        if self.held_local_position is not None:
            _require(_vec3(self.held_local_position)
                     and _quat(self.held_local_rotation_xyzw),
                     "ATTACHMENT_HELD_FRAME_INVALID")


@dataclass(frozen=True)
class ComponentAttachmentGraphV1:
    character_id: str
    components: tuple[ComponentV1, ...]
    surfaces: tuple[SurfaceRegionV1, ...]
    rig_bindings: tuple[RigBindingV1, ...]
    sockets: tuple[SocketV1, ...]
    attachments: tuple[AttachmentV1, ...]
    schema_version: str = SCHEMA
    # A qualified model/source split belongs to a separate signed registry.
    source_training_admission: bool = False
    compiler_product_admission: bool = False

    def validate(self) -> None:
        _require(self.schema_version == SCHEMA and _id(self.character_id),
                 "COMPONENT_GRAPH_SCHEMA")
        ids = _unique(self.components, "component_id", "COMPONENT_GRAPH_DUP_COMPONENT")
        _require(bool(ids), "COMPONENT_GRAPH_EMPTY")
        for part in self.components:
            part.validate()
        _require(sum(c.kind == "BODY_CORE" for c in self.components) == 1,
                 "COMPONENT_GRAPH_HUMANOID_CORE_REQUIRED")
        mesh_ids: set[str] = set()
        for component in self.components:
            for mid in component.canonical_mesh_component_ids:
                _require(mid not in mesh_ids, "COMPONENT_GRAPH_MESH_OWNER_DUPLICATE")
                mesh_ids.add(mid)
        _unique(self.surfaces, "region_id", "COMPONENT_GRAPH_DUP_REGION")
        for region in self.surfaces:
            region.validate()
            _require(region.component_id in ids, "COMPONENT_GRAPH_REGION_OWNER")
        _require(len({b.component_id for b in self.rig_bindings})
                 == len(self.rig_bindings), "COMPONENT_GRAPH_DUP_RIG_BINDING")
        for binding in self.rig_bindings:
            binding.validate()
            _require(binding.component_id in ids, "COMPONENT_GRAPH_RIG_OWNER")
        sockets = _unique(self.sockets, "socket_id", "COMPONENT_GRAPH_DUP_SOCKET")
        socket_map = {s.socket_id: s for s in self.sockets}
        for socket in self.sockets:
            socket.validate()
            _require(socket.host_component_id in ids,
                     "COMPONENT_GRAPH_SOCKET_OWNER")
        _unique(self.attachments, "attachment_id", "COMPONENT_GRAPH_DUP_ATTACHMENT")
        links_by_held: dict[str, list[AttachmentV1]] = {}
        for link in self.attachments:
            link.validate()
            _require(link.held_component_id in ids and
                     link.holder_component_id in ids and
                     link.holder_socket_id in sockets,
                     "COMPONENT_GRAPH_ATTACHMENT_ENDPOINT_MISSING")
            _require(socket_map[link.holder_socket_id].host_component_id
                     == link.holder_component_id,
                     "COMPONENT_GRAPH_SOCKET_HOST_MISMATCH")
            links_by_held.setdefault(link.held_component_id, []).append(link)
            if link.state == "COMPILER_QUALIFIED":
                _require(socket_map[link.holder_socket_id].authority
                         in ("COMPILER_QUALIFIED", "ARTIST_DECLARED"),
                         "COMPONENT_GRAPH_UNQUALIFIED_SOCKET")
        # One active holder at any given time. A sword may be moved from
        # hand to back if its old and new bindings carry disjoint intervals.
        # A timeless/unknown interval cannot be combined with another
        # potential parent. Multi-anchor cloth uses pins within one edge.
        for held, links in links_by_held.items():
            if len(links) <= 1:
                continue
            _require(all(x.active_interval_seconds is not None for x in links),
                     "COMPONENT_GRAPH_MULTIPLE_HOLDERS_UNSUPPORTED")
            periods = sorted(x.active_interval_seconds for x in links)
            _require(all(previous[1] <= current[0] for previous,current
                         in zip(periods, periods[1:])),
                     "COMPONENT_GRAPH_MULTIPLE_HOLDERS_UNSUPPORTED")
        # Acyclic under the union of possible bindings is conservative:
        # it prevents invalid control parent loops even if intervals differ.
        links_by_parent = {k: {x.holder_component_id for x in values}
                           for k,values in links_by_held.items()}
        for held in links_by_parent:
            stack = [(held, False)]
            active: set[str] = set()
            completed: set[str] = set()
            while stack:
                node, leaving = stack.pop()
                if leaving:
                    active.remove(node)
                    completed.add(node)
                    continue
                _require(node not in active,
                         "COMPONENT_GRAPH_ATTACHMENT_CYCLE")
                if node in completed:
                    continue
                active.add(node)
                stack.append((node, True))
                for parent in links_by_parent.get(node, ()):
                    stack.append((parent, False))
        # A structural validator cannot certify the real-world authority of
        # arbitrary caller-supplied digests. External Compiler/Foundry judges
        # must separately grant admissions; this proposal must never self-grant.
        _require(self.source_training_admission is False and
                 self.compiler_product_admission is False,
                 "COMPONENT_GRAPH_SELF_ATTESTED_ADMISSION_FORBIDDEN")

    @property
    def structural_sha256(self) -> str:
        self.validate()
        canonical = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"),
                               ensure_ascii=True, allow_nan=False)
        return sha256(canonical.encode("utf-8")).hexdigest()


__all__ = [
    "SCHEMA", "COMPONENT_KINDS", "PRESENTATION_ROLES", "DEFORMATION_MODES",
    "ComponentGraphError", "ComponentV1", "SurfaceRegionV1", "RigBindingV1",
    "SocketV1", "AttachmentV1", "ComponentAttachmentGraphV1",
]
