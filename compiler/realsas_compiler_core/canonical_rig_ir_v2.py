from __future__ import annotations

"""Canonical control-ready Rig authority for the AXIS V6 product line.

CanonicalRigIR.v2 separates deform structure identity from animator/control
program identity. Skin is expected to bind the deform-structure hash, not the
entire control program, so controller-only edits do not unnecessarily invalidate
otherwise identical skin weights.
"""

from dataclasses import asdict, dataclass, field, replace
import math

import numpy as np
from typing import Any, Mapping

from .canonical_mesh_ir_v1 import CanonicalMeshIR, canonical_mesh_lineage_hash_v1
from .hashing import content_sha256
from .rig_program_ir_v1 import QualifiedRigProgramIR, qualified_rig_program_hash_v1
from .types import QualificationError

Json = dict[str, Any]
Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]


@dataclass(frozen=True)
class CanonicalDeformJointIRV2:
    canonical_joint_id: str
    P: Vec3
    parent_canonical_joint_id: str | None
    source_proposal_joint_id: str
    support_evidence_ids: tuple[str, ...] = ()
    metadata: Json = field(default_factory=dict)


@dataclass(frozen=True)
class CanonicalJointFrameIRV2:
    canonical_joint_id: str
    basis: Mat3
    dof_labels: tuple[str, ...] = ()
    metadata: Json = field(default_factory=dict)


@dataclass(frozen=True)
class CanonicalRigControlIRV2:
    canonical_control_id: str
    control_kind: str
    target_canonical_joint_ids: tuple[str, ...] = ()
    parent_canonical_control_id: str | None = None
    rest_P: Vec3 = (0.0, 0.0, 0.0)
    source_proposal_control_id: str = ""
    metadata: Json = field(default_factory=dict)


@dataclass(frozen=True)
class CanonicalRigChainIRV2:
    canonical_chain_id: str
    canonical_joint_ids: tuple[str, ...]
    chain_kind: str
    source_proposal_chain_id: str
    metadata: Json = field(default_factory=dict)


@dataclass(frozen=True)
class CanonicalRigConstraintIRV2:
    canonical_constraint_id: str
    operator_id: str
    input_canonical_control_ids: tuple[str, ...] = ()
    output_canonical_joint_ids: tuple[str, ...] = ()
    canonical_chain_id: str | None = None
    parameters: Json = field(default_factory=dict)
    source_proposal_constraint_id: str = ""
    metadata: Json = field(default_factory=dict)


@dataclass(frozen=True)
class CanonicalAttachmentAnchorIRV2:
    canonical_anchor_id: str
    parent_canonical_joint_id: str | None = None
    parent_canonical_control_id: str | None = None
    local_P: Vec3 = (0.0, 0.0, 0.0)
    source_proposal_anchor_id: str = ""
    metadata: Json = field(default_factory=dict)


@dataclass(frozen=True)
class CanonicalRigIRV2:
    joints: tuple[CanonicalDeformJointIRV2, ...]
    local_frames: tuple[CanonicalJointFrameIRV2, ...]
    controls: tuple[CanonicalRigControlIRV2, ...]
    chains: tuple[CanonicalRigChainIRV2, ...]
    constraints: tuple[CanonicalRigConstraintIRV2, ...]
    attachment_anchors: tuple[CanonicalAttachmentAnchorIRV2, ...]
    deform_root_joint_ids: tuple[str, ...]
    mesh_lineage_hash: str
    feature_evidence_binding_hash: str
    proposal_evidence_hash: str
    rig_program_qualification_hash: str
    deform_structure_hash: str
    control_program_hash: str
    rig_lineage_hash: str
    schema_version: str = "RealSaS.CanonicalRigIR.v2"
    metadata: Json = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


NATIVE_AFFINE_BIND_KEY_V2 = "native_affine_bind_v1"


def _hash_deform_structure(value: CanonicalRigIRV2) -> str:
    return content_sha256({
        "schema": "RealSaS.CanonicalDeformStructure.v2",
        "joints": [asdict(x) for x in value.joints],
        "local_frames": [asdict(x) for x in value.local_frames],
        "deform_root_joint_ids": value.deform_root_joint_ids,
        "mesh_lineage_hash": value.mesh_lineage_hash,
        **({NATIVE_AFFINE_BIND_KEY_V2:value.metadata[NATIVE_AFFINE_BIND_KEY_V2]}
           if NATIVE_AFFINE_BIND_KEY_V2 in value.metadata else {}),
    })


def _hash_control_program(value: CanonicalRigIRV2) -> str:
    return content_sha256({
        "schema": "RealSaS.CanonicalControlProgram.v2",
        "controls": [asdict(x) for x in value.controls],
        "chains": [asdict(x) for x in value.chains],
        "constraints": [asdict(x) for x in value.constraints],
        "attachment_anchors": [asdict(x) for x in value.attachment_anchors],
        "deform_structure_hash": value.deform_structure_hash,
    })


def canonical_rig_lineage_hash_v2(value: CanonicalRigIRV2) -> str:
    payload = value.to_dict()
    payload.pop("rig_lineage_hash", None)
    return content_sha256(payload)


def native_affine_bind_v2(value: CanonicalRigIRV2):
    """Validate optional exact native affine deform extension, in explicit action order.

    This is numeric execution data, not a qualified anatomical frame, control,
    attachment or source constraint. An absent extension selects legacy ABI.
    """
    if NATIVE_AFFINE_BIND_KEY_V2 not in value.metadata:
        return None
    b=value.metadata[NATIVE_AFFINE_BIND_KEY_V2]
    if type(b) is not dict or set(b)!={"schema","joint_ids","inverse_bind","output_origin_offset",
            "vertex_ids","bind_xyz","evidence_sha256"}:
        raise QualificationError("CANONICAL_NATIVE_AFFINE_BIND_FIELDS")
    ids=b["joint_ids"];j=len(value.joints)
    by={x.canonical_joint_id:x for x in value.joints}
    pin=b["evidence_sha256"]
    vertices=b["vertex_ids"]
    if (b["schema"]!="RealSaS.CanonicalNativeAffineBind.v2" or type(ids) is not list
            or type(vertices) is not list or not 1<=len(vertices)<=524288
            or any(type(k) is not str or not k for k in vertices) or len(set(vertices))!=len(vertices)
            or not 1<=j<=4096 or len(ids)!=j or any(type(k) is not str for k in ids)
            or len(set(ids))!=j or set(ids)!=set(by)
            or type(pin) is not str or len(pin)!=64 or any(c not in "0123456789abcdef" for c in pin)):
        raise QualificationError("CANONICAL_NATIVE_AFFINE_BIND_IDENTITY")
    order={k:i for i,k in enumerate(ids)}
    parents=tuple(-1 if by[k].parent_canonical_joint_id is None else
                  order.get(by[k].parent_canonical_joint_id,j) for k in ids)
    if any(p>=i for i,p in enumerate(parents)):
        raise QualificationError("CANONICAL_NATIVE_AFFINE_PARENT_ORDER")
    try:
        ib=np.asarray(b["inverse_bind"],dtype=np.float64)
        offset=np.asarray(b["output_origin_offset"],dtype=np.float64)
        xyz=np.asarray(b["bind_xyz"],dtype=np.float64)
    except (TypeError,ValueError) as exc:
        raise QualificationError("CANONICAL_NATIVE_AFFINE_BIND_NUMERIC") from exc
    if (ib.shape!=(j,4,4) or offset.shape!=(3,) or xyz.shape!=(len(vertices),3)
            or not np.isfinite(xyz).all() or not np.isfinite(ib).all()
            or not np.isfinite(offset).all() or not np.all(ib[:,3]==[0,0,0,1])
            or np.any(np.linalg.det(ib[:,:3,:3])<=0)
            or np.any(np.linalg.cond(ib[:,:3,:3])>1e8)):
        raise QualificationError("CANONICAL_NATIVE_AFFINE_BIND_NUMERIC")
    if (value.deform_structure_hash!=_hash_deform_structure(value)
            or value.control_program_hash!=_hash_control_program(value)
            or value.rig_lineage_hash!=canonical_rig_lineage_hash_v2(value)):
        raise QualificationError("CANONICAL_NATIVE_AFFINE_BIND_LINEAGE_DRIFT")
    return tuple(ids),parents,ib,offset,tuple(vertices),xyz


def bind_native_affine_rig_v2(value: CanonicalRigIRV2, *, mesh, joint_ids, inverse_bind,
        vertex_ids, bind_xyz, output_origin_offset, evidence_sha256, expected_rig_lineage_hash):
    """Explicit numeric extension of the existing graph; downstream Skin must rebind.

    Caller owns independently verified generated/native evidence and exact
    graph/mesh address transport. Does not mint new joint/control semantics.
    """
    from .canonical_mesh_ir_v1 import canonical_mesh_lineage_hash_v1,validate_canonical_mesh_domain_v1
    validate_canonical_mesh_domain_v1(mesh)
    validate_canonical_rig_domain_v2(value)
    if (mesh.mesh_lineage_hash!=value.mesh_lineage_hash
            or mesh.mesh_lineage_hash!=canonical_mesh_lineage_hash_v1(mesh)
            or tuple(vertex_ids)!=tuple(v.canonical_mesh_vertex_id for v in mesh.vertices)):
        raise QualificationError("CANONICAL_NATIVE_AFFINE_VERTEX_ADDRESS")
    if (NATIVE_AFFINE_BIND_KEY_V2 in value.metadata
            or value.rig_lineage_hash!=expected_rig_lineage_hash
            or value.rig_lineage_hash!=canonical_rig_lineage_hash_v2(value)
            or value.deform_structure_hash!=_hash_deform_structure(value)
            or value.control_program_hash!=_hash_control_program(value)):
        raise QualificationError("CANONICAL_NATIVE_AFFINE_BASE_LINEAGE")
    # CanonicalMesh.P is the visible reference surface (Y), NOT X_bind.
    # Retain the separate native bind surface in the same exact vertex order.
    b=dict(schema="RealSaS.CanonicalNativeAffineBind.v2",joint_ids=list(joint_ids),
        vertex_ids=list(vertex_ids),bind_xyz=np.asarray(bind_xyz,dtype=np.float64).tolist(),
        inverse_bind=np.asarray(inverse_bind,dtype=np.float64).tolist(),
        output_origin_offset=np.asarray(output_origin_offset,dtype=np.float64).tolist(),
        evidence_sha256=evidence_sha256)
    v=replace(value,metadata={**value.metadata,NATIVE_AFFINE_BIND_KEY_V2:b})
    v=replace(v,deform_structure_hash=_hash_deform_structure(v))
    v=replace(v,control_program_hash=_hash_control_program(v))
    v=replace(v,rig_lineage_hash=canonical_rig_lineage_hash_v2(v))
    native_affine_bind_v2(v)
    return v


def _cid(prefix: str, identity_namespace: str, source_id: str) -> str:
    """Stable within the same canonical mesh and proposal-local entity identity.

    Qualification changes may update the control program without renaming deform
    joints. The deform_structure_hash separately invalidates skin whenever the
    actual deform structure changes; identity alone never authorizes skin reuse.
    """
    return prefix + ":" + content_sha256({
        "schema": "RealSaS.MeshBoundRigEntityIdentity.v1",
        "mesh_lineage_hash": identity_namespace,
        "entity_kind": prefix,
        "source_proposal_id": source_id,
    })[:20]


def mint_canonical_rig_v2(
    mesh: CanonicalMeshIR,
    *,
    qualified_program: QualifiedRigProgramIR,
) -> CanonicalRigIRV2:
    if mesh.mesh_lineage_hash != canonical_mesh_lineage_hash_v1(mesh):
        raise QualificationError("CANONICAL_RIG_V2_MESH_LINEAGE_DRIFT")
    if mesh.metadata.get("authority") != "COMPILER_CANONICAL_MESH":
        raise QualificationError("CANONICAL_RIG_V2_MESH_AUTHORITY_DRIFT")
    if qualified_program.qualification_hash != qualified_rig_program_hash_v1(qualified_program):
        raise QualificationError("CANONICAL_RIG_V2_PROGRAM_QUALIFICATION_HASH_DRIFT")
    report = dict(qualified_program.qualification_report or {})
    if report.get("status") != "PASS_RIG_PROGRAM_VALIDATED":
        raise QualificationError("CANONICAL_RIG_V2_PROGRAM_NOT_QUALIFIED")
    for forbidden in (
        "parent_reselection_performed",
        "control_synthesis_performed",
        "constraint_synthesis_performed",
        "frame_repair_performed",
        "constraint_solver_executed",
    ):
        if report.get(forbidden) is not False:
            raise QualificationError(f"CANONICAL_RIG_V2_COMPILER_OVERREACH:{forbidden}")

    p = qualified_program.proposal
    if p.mesh_lineage_hash != mesh.mesh_lineage_hash:
        raise QualificationError("CANONICAL_RIG_V2_MESH_PARENT_DRIFT")

    # Qualification hash includes learned controls/constraints; it cannot seed
    # deform joint or controller identity. A control-only edit must preserve
    # stable IDs and exact deform_structure_hash/skin compatibility.
    qh = qualified_program.qualification_hash  # provenance only, never entity identity
    identity_namespace = mesh.mesh_lineage_hash
    joint_map = {j.proposal_joint_id: _cid("J", identity_namespace, j.proposal_joint_id) for j in p.joints}
    control_map = {c.proposal_control_id: _cid("C", identity_namespace, c.proposal_control_id) for c in p.controls}
    chain_map = {c.proposal_chain_id: _cid("K", identity_namespace, c.proposal_chain_id) for c in p.chains}

    joints = tuple(
        CanonicalDeformJointIRV2(
            canonical_joint_id=joint_map[j.proposal_joint_id],
            P=tuple(map(float, j.P)),  # type: ignore[arg-type]
            parent_canonical_joint_id=(None if j.parent_proposal_joint_id is None else joint_map[j.parent_proposal_joint_id]),
            source_proposal_joint_id=j.proposal_joint_id,
            support_evidence_ids=tuple(map(str, j.support_evidence_ids)),
            metadata={"learned_proposal_identity_is_provenance_only": True},
        )
        for j in sorted(p.joints, key=lambda row: (row.sequence_index, row.proposal_joint_id))
    )
    frames_by = {f.proposal_joint_id: f for f in p.local_frames}
    frames = tuple(
        CanonicalJointFrameIRV2(
            canonical_joint_id=joint_map[j.proposal_joint_id],
            basis=frames_by[j.proposal_joint_id].basis,
            dof_labels=tuple(map(str, frames_by[j.proposal_joint_id].dof_labels)),
            metadata=dict(frames_by[j.proposal_joint_id].metadata or {}),
        )
        for j in sorted(p.joints, key=lambda row: (row.sequence_index, row.proposal_joint_id))
    )
    controls = tuple(
        CanonicalRigControlIRV2(
            canonical_control_id=control_map[c.proposal_control_id],
            control_kind=str(c.control_kind),
            target_canonical_joint_ids=tuple(joint_map[x] for x in c.target_proposal_joint_ids),
            parent_canonical_control_id=(None if c.parent_proposal_control_id is None else control_map[c.parent_proposal_control_id]),
            rest_P=tuple(map(float, c.rest_P)),  # type: ignore[arg-type]
            source_proposal_control_id=c.proposal_control_id,
            metadata=dict(c.metadata or {}),
        )
        for c in p.controls
    )
    chains = tuple(
        CanonicalRigChainIRV2(
            canonical_chain_id=chain_map[c.proposal_chain_id],
            canonical_joint_ids=tuple(joint_map[x] for x in c.proposal_joint_ids),
            chain_kind=str(c.chain_kind),
            source_proposal_chain_id=c.proposal_chain_id,
            metadata=dict(c.metadata or {}),
        )
        for c in p.chains
    )
    constraints = tuple(
        CanonicalRigConstraintIRV2(
            canonical_constraint_id=_cid("Q", identity_namespace, c.proposal_constraint_id),
            operator_id=str(c.operator_id),
            input_canonical_control_ids=tuple(control_map[x] for x in c.input_proposal_control_ids),
            output_canonical_joint_ids=tuple(joint_map[x] for x in c.output_proposal_joint_ids),
            canonical_chain_id=(None if c.proposal_chain_id is None else chain_map[c.proposal_chain_id]),
            parameters=dict(c.parameters or {}),
            source_proposal_constraint_id=c.proposal_constraint_id,
            metadata=dict(c.metadata or {}),
        )
        for c in p.constraints
    )
    anchors = tuple(
        CanonicalAttachmentAnchorIRV2(
            canonical_anchor_id=_cid("A", identity_namespace, a.proposal_anchor_id),
            parent_canonical_joint_id=(None if a.parent_proposal_joint_id is None else joint_map[a.parent_proposal_joint_id]),
            parent_canonical_control_id=(None if a.parent_proposal_control_id is None else control_map[a.parent_proposal_control_id]),
            local_P=tuple(map(float, a.local_P)),  # type: ignore[arg-type]
            source_proposal_anchor_id=a.proposal_anchor_id,
            metadata=dict(a.metadata or {}),
        )
        for a in p.attachment_anchors
    )
    roots = tuple(sorted(j.canonical_joint_id for j in joints if j.parent_canonical_joint_id is None))

    # Anatomical references are learned semantic addresses, not changes to
    # the deform skeleton. Store only a checked role -> canonical joint map
    # in top-level rig metadata. It changes whole-rig provenance but must
    # NEVER change the deform_structure_hash that MIRA skin binds to.
    anatomical_roles = {}
    for proposed in p.joints:
        role = (proposed.metadata or {}).get(
            "predicted_anatomical_role_ordinal",
        )
        if role is None:
            continue
        if type(role) is not int or not 0 <= role < 256:
            raise QualificationError("CANONICAL_RIG_V2_ANATOMICAL_ROLE_DOMAIN")
        label = str(role)
        if label in anatomical_roles:
            raise QualificationError("CANONICAL_RIG_V2_DUPLICATE_ANATOMICAL_ROLE")
        anatomical_roles[label] = joint_map[proposed.proposal_joint_id]

    value = CanonicalRigIRV2(
        joints=joints,
        local_frames=frames,
        controls=controls,
        chains=chains,
        constraints=constraints,
        attachment_anchors=anchors,
        deform_root_joint_ids=roots,
        mesh_lineage_hash=mesh.mesh_lineage_hash,
        feature_evidence_binding_hash=p.feature_evidence_binding_hash,
        proposal_evidence_hash=p.proposal_lineage_hash,
        rig_program_qualification_hash=qh,
        deform_structure_hash="",
        control_program_hash="",
        rig_lineage_hash="",
        metadata={
            "authority": "COMPILER_CANONICAL_RIG",
            "canonical_parent": "CANONICAL_MESH",
            "learned_family_embedded_in_schema": False,
            "learned_rig_program_is_proposal_evidence": True,
            "compiler_parent_reselection_performed": False,
            "compiler_control_synthesis_performed": False,
            "compiler_constraint_synthesis_performed": False,
            "constraint_execution_authority": "MECHANICS",
            "skin_binding_target": "DEFORM_STRUCTURE_HASH",
            "motion_editing_target": "CONTROL_PROGRAM",
            "entity_id_policy": "MESH_LINEAGE_AND_PROPOSAL_LOCAL_ID_V1",
            "control_only_edit_keeps_deform_identity": True,
            **({
                "predicted_anatomical_role_joint_ids_unqualified": anatomical_roles,
            } if anatomical_roles else {}),
        },
    )
    value = replace(value, deform_structure_hash=_hash_deform_structure(value))
    value = replace(value, control_program_hash=_hash_control_program(value))
    value = replace(value, rig_lineage_hash=canonical_rig_lineage_hash_v2(value))
    validate_canonical_rig_domain_v2(value)
    return value


def validate_canonical_rig_domain_v2(value: CanonicalRigIRV2) -> None:
    """Structural admission on canonical bytes, independent of their self-hash.

    The learned program court runs before minting. This read-time check closes
    the separate trust boundary when a consumer loads a rehashed artifact.
    It does not infer, synthesize or change any rig program or source semantics.
    """
    native_affine_bind_v2(value)

    def ids(rows, field: str, code: str) -> set[str]:
        values = [str(getattr(item, field)) for item in rows]
        if any(not value for value in values) or len(set(values)) != len(values):
            raise QualificationError(code)
        return set(values)

    joints = ids(value.joints, "canonical_joint_id", "CANONICAL_RIG_V2_JOINT_IDS_INVALID")
    if not joints:
        raise QualificationError("CANONICAL_RIG_V2_JOINT_DOMAIN_EMPTY")
    parents = {row.canonical_joint_id: row.parent_canonical_joint_id for row in value.joints}
    for jid, parent in parents.items():
        if parent is not None and parent not in joints:
            raise QualificationError("CANONICAL_RIG_V2_PARENT_UNKNOWN")
    visiting: set[str] = set()
    complete: set[str] = set()
    root_by_joint: dict[str,str] = {}
    for jid in joints:
        node = jid
        path: list[str] = []
        while node is not None and node not in complete:
            if node in visiting:
                raise QualificationError("CANONICAL_RIG_V2_PARENT_CYCLE")
            visiting.add(node)
            path.append(node)
            node = parents[node]
        # Each joint inherits its actual physical root. Reuse the same
        # linear traversal for persisted primary-role validation.
        root = path[-1] if node is None else root_by_joint[node]
        root_by_joint.update((j,root) for j in path)
        complete.update(path)
        visiting.difference_update(path)
    roots = tuple(sorted(jid for jid, parent in parents.items() if parent is None))
    if value.deform_root_joint_ids != roots:
        raise QualificationError("CANONICAL_RIG_V2_ROOT_SET_DRIFT")

    # Recheck source-free role→joint references on every persisted read.
    # A changed metadata digest alone is not authority for an unknown joint.
    role_map=value.metadata.get("predicted_anatomical_role_joint_ids_unqualified")
    if role_map is not None and (
        type(role_map) is not dict
        or len(role_map)>256
        or any(
            type(k) is not str or not k.isdecimal()
            or k!=str(int(k)) or not 0<=int(k)<256
            or type(v) is not str or v not in joints
            for k,v in role_map.items()
        )
        or len(set(role_map.values()))!=len(role_map)
    ):
        raise QualificationError("CANONICAL_RIG_V2_ANATOMICAL_ROLE_REPLAY_DRIFT")
    if role_map and len({root_by_joint[jid] for jid in role_map.values()})!=1:
        raise QualificationError("CANONICAL_RIG_V2_ANATOMICAL_ROLES_ACROSS_ROOTS")

    frames = ids(value.local_frames, "canonical_joint_id", "CANONICAL_RIG_V2_FRAME_IDS_INVALID")
    if frames != joints:
        raise QualificationError("CANONICAL_RIG_V2_FRAME_COVERAGE_DRIFT")
    for frame in value.local_frames:
        basis = np.asarray(frame.basis, dtype=np.float64)
        if basis.shape != (3, 3) or not np.isfinite(basis).all():
            raise QualificationError("CANONICAL_RIG_V2_FRAME_BASIS_INVALID")
        if abs(float(np.linalg.det(basis))) <= 1e-8:
            raise QualificationError("CANONICAL_RIG_V2_FRAME_BASIS_DEGENERATE")
        if len(set(frame.dof_labels)) != len(frame.dof_labels):
            raise QualificationError("CANONICAL_RIG_V2_FRAME_DOF_INVALID")

    controls = ids(value.controls, "canonical_control_id", "CANONICAL_RIG_V2_CONTROL_IDS_INVALID")
    control_parents = {row.canonical_control_id: row.parent_canonical_control_id for row in value.controls}
    for row in value.controls:
        if not row.control_kind or any(j not in joints for j in row.target_canonical_joint_ids):
            raise QualificationError("CANONICAL_RIG_V2_CONTROL_TARGET_INVALID")
        if row.parent_canonical_control_id is not None and row.parent_canonical_control_id not in controls:
            raise QualificationError("CANONICAL_RIG_V2_CONTROL_PARENT_UNKNOWN")
    visiting.clear()
    complete.clear()
    for cid in controls:
        node = cid
        path: list[str] = []
        while node is not None and node not in complete:
            if node in visiting:
                raise QualificationError("CANONICAL_RIG_V2_CONTROL_PARENT_CYCLE")
            visiting.add(node)
            path.append(node)
            node = control_parents[node]
        complete.update(path)
        visiting.difference_update(path)

    chain_ids = ids(value.chains, "canonical_chain_id", "CANONICAL_RIG_V2_CHAIN_IDS_INVALID")
    for chain in value.chains:
        path = chain.canonical_joint_ids
        if not path or len(set(path)) != len(path) or any(j not in joints for j in path):
            raise QualificationError("CANONICAL_RIG_V2_CHAIN_ADDRESS_INVALID")
        for parent, child in zip(path, path[1:]):
            if parents[child] != parent:
                raise QualificationError("CANONICAL_RIG_V2_CHAIN_NONCONTIGUOUS")
    ids(value.constraints, "canonical_constraint_id", "CANONICAL_RIG_V2_CONSTRAINT_IDS_INVALID")
    for constraint in value.constraints:
        if not constraint.operator_id or any(cid not in controls for cid in constraint.input_canonical_control_ids):
            raise QualificationError("CANONICAL_RIG_V2_CONSTRAINT_INPUT_INVALID")
        if any(jid not in joints for jid in constraint.output_canonical_joint_ids):
            raise QualificationError("CANONICAL_RIG_V2_CONSTRAINT_OUTPUT_INVALID")
        if constraint.canonical_chain_id is not None and constraint.canonical_chain_id not in chain_ids:
            raise QualificationError("CANONICAL_RIG_V2_CONSTRAINT_CHAIN_UNKNOWN")

    ids(value.attachment_anchors, "canonical_anchor_id", "CANONICAL_RIG_V2_ANCHOR_IDS_INVALID")
    for anchor in value.attachment_anchors:
        joint_bound = anchor.parent_canonical_joint_id is not None
        control_bound = anchor.parent_canonical_control_id is not None
        if joint_bound == control_bound:
            raise QualificationError("CANONICAL_RIG_V2_ANCHOR_PARENT_ARITY")
        if joint_bound and anchor.parent_canonical_joint_id not in joints:
            raise QualificationError("CANONICAL_RIG_V2_ANCHOR_JOINT_UNKNOWN")
        if control_bound and anchor.parent_canonical_control_id not in controls:
            raise QualificationError("CANONICAL_RIG_V2_ANCHOR_CONTROL_UNKNOWN")


def canonical_rig_from_dict_v2(payload: Mapping[str, Any]) -> CanonicalRigIRV2:
    schema = str(payload.get("schema_version") or payload.get("schema") or "")
    if schema != "RealSaS.CanonicalRigIR.v2":
        raise QualificationError("CANONICAL_RIG_V2_SCHEMA_DRIFT")
    def vec3(v):
        out = tuple(map(float, v))
        if len(out) != 3 or not all(math.isfinite(x) for x in out):
            raise QualificationError("CANONICAL_RIG_V2_VECTOR_INVALID")
        return out
    joints = tuple(CanonicalDeformJointIRV2(
        canonical_joint_id=str(x["canonical_joint_id"]), P=vec3(x["P"]),
        parent_canonical_joint_id=None if x.get("parent_canonical_joint_id") is None else str(x["parent_canonical_joint_id"]),
        source_proposal_joint_id=str(x["source_proposal_joint_id"]),
        support_evidence_ids=tuple(map(str, x.get("support_evidence_ids") or ())), metadata=dict(x.get("metadata") or {}),
    ) for x in payload.get("joints") or ())
    frames = tuple(CanonicalJointFrameIRV2(
        canonical_joint_id=str(x["canonical_joint_id"]), basis=tuple(tuple(map(float, row)) for row in x["basis"]),  # type: ignore[arg-type]
        dof_labels=tuple(map(str, x.get("dof_labels") or ())), metadata=dict(x.get("metadata") or {}),
    ) for x in payload.get("local_frames") or ())
    controls = tuple(CanonicalRigControlIRV2(
        canonical_control_id=str(x["canonical_control_id"]), control_kind=str(x["control_kind"]),
        target_canonical_joint_ids=tuple(map(str, x.get("target_canonical_joint_ids") or ())),
        parent_canonical_control_id=None if x.get("parent_canonical_control_id") is None else str(x["parent_canonical_control_id"]),
        rest_P=vec3(x.get("rest_P") or (0, 0, 0)), source_proposal_control_id=str(x.get("source_proposal_control_id") or ""), metadata=dict(x.get("metadata") or {}),
    ) for x in payload.get("controls") or ())
    chains = tuple(CanonicalRigChainIRV2(str(x["canonical_chain_id"]), tuple(map(str, x.get("canonical_joint_ids") or ())), str(x["chain_kind"]), str(x["source_proposal_chain_id"]), dict(x.get("metadata") or {})) for x in payload.get("chains") or ())
    constraints = tuple(CanonicalRigConstraintIRV2(
        canonical_constraint_id=str(x["canonical_constraint_id"]), operator_id=str(x["operator_id"]),
        input_canonical_control_ids=tuple(map(str, x.get("input_canonical_control_ids") or ())), output_canonical_joint_ids=tuple(map(str, x.get("output_canonical_joint_ids") or ())),
        canonical_chain_id=None if x.get("canonical_chain_id") is None else str(x["canonical_chain_id"]), parameters=dict(x.get("parameters") or {}),
        source_proposal_constraint_id=str(x.get("source_proposal_constraint_id") or ""), metadata=dict(x.get("metadata") or {}),
    ) for x in payload.get("constraints") or ())
    anchors = tuple(CanonicalAttachmentAnchorIRV2(
        canonical_anchor_id=str(x["canonical_anchor_id"]), parent_canonical_joint_id=None if x.get("parent_canonical_joint_id") is None else str(x["parent_canonical_joint_id"]),
        parent_canonical_control_id=None if x.get("parent_canonical_control_id") is None else str(x["parent_canonical_control_id"]), local_P=vec3(x.get("local_P") or (0, 0, 0)),
        source_proposal_anchor_id=str(x.get("source_proposal_anchor_id") or ""), metadata=dict(x.get("metadata") or {}),
    ) for x in payload.get("attachment_anchors") or ())
    value = CanonicalRigIRV2(
        joints, frames, controls, chains, constraints, anchors,
        tuple(map(str, payload.get("deform_root_joint_ids") or ())), str(payload["mesh_lineage_hash"]), str(payload["feature_evidence_binding_hash"]),
        str(payload["proposal_evidence_hash"]), str(payload["rig_program_qualification_hash"]), str(payload["deform_structure_hash"]), str(payload["control_program_hash"]),
        str(payload["rig_lineage_hash"]), schema, dict(payload.get("metadata") or {}),
    )
    if value.deform_structure_hash != _hash_deform_structure(value):
        raise QualificationError("CANONICAL_RIG_V2_DEFORM_HASH_DRIFT")
    if value.control_program_hash != _hash_control_program(value):
        raise QualificationError("CANONICAL_RIG_V2_CONTROL_HASH_DRIFT")
    if value.rig_lineage_hash != canonical_rig_lineage_hash_v2(value):
        raise QualificationError("CANONICAL_RIG_V2_LINEAGE_HASH_DRIFT")
    validate_canonical_rig_domain_v2(value)
    return value


__all__ = [
    "CanonicalAttachmentAnchorIRV2", "CanonicalDeformJointIRV2", "CanonicalJointFrameIRV2",
    "CanonicalRigChainIRV2", "CanonicalRigConstraintIRV2", "CanonicalRigControlIRV2", "CanonicalRigIRV2",
    "canonical_rig_from_dict_v2", "canonical_rig_lineage_hash_v2", "mint_canonical_rig_v2",
    "validate_canonical_rig_domain_v2", "native_affine_bind_v2", "bind_native_affine_rig_v2",
]
