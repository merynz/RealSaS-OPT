from __future__ import annotations

"""Exact V8 canonical runtime bridge; only explicitly declared dynamics.

No mesh/rig/skin authority is manufactured by this worker. No semantic
classification selects dynamics, and model socket guesses are not promoted
to runtime physical attachment declarations.
"""
import math
import numpy as np
from compiler.realsas_compiler_core.types import QualificationError
from compiler.realsas_compiler_core.canonical_mechanics_ir_v1 import mint_canonical_mechanics_v1
from compiler.realsas_compiler_core.mechanics_xpbd_domain_v1 import (
    DeclaredXPBDSecondaryRequestV1,prepare_declared_xpbd_secondary_domain_v1,
)
from compiler.realsas_compiler_core.mechanics_xpbd_surface_v1 import (
    DeclaredXPBDSurfaceRequestV1,prepare_declared_xpbd_surface_domain_v1,
)
from compiler.realsas_compiler_core.mechanics_physics_ownership_v1 import qualify_mechanics_physics_domain_ownership_v1
from compiler.realsas_compiler_core.mechanics_live_runtime_v1 import evaluate_mechanics_intervention_sequence_v1
from models.rss_vnext.material_indexed_physics_v1 import audit_indexed_physics_selection_v1
from .rss_vnext_v8_bind_program_v1 import (
    exact_bind_mesh_rows_v1,_array,measure_v8_socket_surface_candidates_v1,
)
from compiler.realsas_compiler_core.mechanics_rigid_socket_authority_v1 import (
    RigidSocketDeclarationV1,prepare_rigid_socket_v1,verify_rigid_socket_frame_v1,
)


def prepare_v8_declared_rigid_sockets_v1(outcome,mesh,rig,skin,mechanics,*,
        config,selected_sockets,trusted_contact_registry,max_pairs):
    """Bind explicit independent contact declarations to replayed V8 addresses.

    Each selection is (AXIS anchor event index, typed declaration). No face,
    barycentric coordinate, component, host or anchor is remapped by proximity.
    A model hypothesis cannot itself mint the independent contact receipt.
    """
    if type(selected_sockets) is not tuple or not selected_sockets:
        raise QualificationError("V8_SOCKET_EXPLICIT_SELECTION_REQUIRED")
    measurement=measure_v8_socket_surface_candidates_v1(outcome,mesh,
        config=config,max_pairs=max_pairs)
    by_event={r["anchor_event_index"]:r for r in measurement["rows"]}
    if len(by_event)!=len(measurement["rows"]):
        raise QualificationError("V8_SOCKET_DUPLICATE_EVENT")
    frames={r["anchor_event_index"]:r for r in
        measurement.get("anchor_frame_replay",{}).get("rows",())}
    anchors={a.source_proposal_anchor_id:a for a in rig.attachment_anchors}
    if len(anchors)!=len(rig.attachment_anchors):
        raise QualificationError("V8_SOCKET_DUPLICATE_ANCHOR")
    prepared=[]; events=set(); declarations=set()
    for item in selected_sockets:
        if type(item) is not tuple or len(item)!=2:
            raise QualificationError("V8_SOCKET_SELECTION_DOMAIN")
        event,d=item
        if (type(event) is not int or event in events
                or type(d) is not RigidSocketDeclarationV1
                or d.attachment_id in declarations):
            raise QualificationError("V8_SOCKET_SELECTION_DOMAIN")
        row=by_event.get(event)
        frame=frames.get(event)
        if (row is None or frame is None
                or row.get("status")!="UNQUALIFIED_BARYCENTRIC_SOCKET_HYPOTHESIS"):
            raise QualificationError("V8_SOCKET_REPLAYED_HYPOTHESIS_REQUIRED")
        anchor=anchors.get("P:A:%04d"%frame["anchor_ordinal"])
        if anchor is None or anchor.canonical_anchor_id!=d.anchor_id:
            raise QualificationError("V8_SOCKET_CANONICAL_ANCHOR_DRIFT")
        for side,component,face,bary in (
            ("held",d.held_component_id,d.held_face_index,d.held_barycentric),
            ("holder",d.holder_component_id,d.holder_face_index,d.holder_barycentric)):
            part=row[side]
            if (part["component_id"]!=component or part["face_index"]!=face
                    or tuple(part["barycentric"])!=tuple(bary)):
                raise QualificationError("V8_SOCKET_DECLARED_ADDRESS_DRIFT")
        prepared.append(prepare_rigid_socket_v1(mesh,rig,skin,mechanics,
            declaration=d,trusted_contact_registry=trusted_contact_registry))
        events.add(event); declarations.add(d.attachment_id)
    return tuple(prepared),measurement["measurement_sha256"]


def prepare_v8_declared_runtime_domains_v1(outcome,mesh,rig,skin,*,selection,
        secondary_request=None,surface_request=None,max_canonical_weight_error,
        rest_position_tolerance=1e-5,rest_constraint_tolerance=1e-4):
    """Translate explicit indexed declaration to the existing canonical domains.

    Requests already contain canonical IDs. Verify them against exact
    indexed selection rather than infer a patch or a chain from SLR.
    Numerical simplex adjustment allowed only within a bounded tolerance;
    nonzero influence support may not change.
    """
    if (type(max_canonical_weight_error) not in (int,float)
            or not math.isfinite(max_canonical_weight_error)
            or not 0<=max_canonical_weight_error<=1e-4):
        raise QualificationError("V8_RUNTIME_SKIN_TOLERANCE")
    audit=audit_indexed_physics_selection_v1(outcome,selection)
    b=outcome["bind_relation"]; m=outcome["mechanics"]
    faces=outcome.get("faces",outcome.get("bind_faces"))
    ordered=exact_bind_mesh_rows_v1(mesh,_array(b.xyz),faces.detach().cpu().numpy())
    vertex_ids=tuple(v.canonical_mesh_vertex_id for v in ordered)
    by_vertex={v:i for i,v in enumerate(vertex_ids)}
    w=_array(m["hard"][0])
    source_joint_ids=tuple("P:J:%04d"%i for i in range(w.shape[1]))
    by_source={j.source_proposal_joint_id:j.canonical_joint_id for j in rig.joints}
    if (set(by_source)!=set(source_joint_ids) or len(by_source)!=len(rig.joints)
            or len({j.canonical_joint_id for j in rig.joints})!=len(rig.joints)
            or len(vertex_ids)!=w.shape[0]):
        raise QualificationError("V8_RUNTIME_JOINT_ADDRESS_DRIFT")
    joint_ids=tuple(by_source[k] for k in source_joint_ids)
    by_joint={v:i for i,v in enumerate(joint_ids)}
    if (len(skin.rows)!=len(vertex_ids)
            or {row.canonical_mesh_vertex_id for row in skin.rows}!=set(vertex_ids)):
        raise QualificationError("V8_RUNTIME_SKIN_COVERAGE")
    # Row-wise comparison avoids an extra dense V*J allocation.
    max_error=0.
    for row in skin.rows:
        i=by_vertex[row.canonical_mesh_vertex_id]
        seen={}
        for j,v in row.influences:
            if j not in by_joint or j in seen or not math.isfinite(v) or v<=0:
                raise QualificationError("V8_RUNTIME_SKIN_INFLUENCE_DOMAIN")
            seen[j]=v
        if set(seen)!={joint_ids[k] for k in np.flatnonzero(w[i]>0)}:
            raise QualificationError("V8_RUNTIME_SKIN_SUPPORT_DRIFT")
        max_error=max(max_error,max((abs(v-w[i,by_joint[j]]) for j,v in seen.items()),default=0.))
    if max_error>max_canonical_weight_error:
        raise QualificationError("V8_RUNTIME_SKIN_WEIGHT_DRIFT")
    # Existing mechanics mint executes rest constraints and canonical LBS.
    mechanics=mint_canonical_mechanics_v1(mesh,rig,skin,
        rest_position_tolerance=rest_position_tolerance,
        rest_constraint_tolerance=rest_constraint_tolerance)
    if selection.secondary_mode not in ("NONE","DECLARED_XPBD_JOINT"):
        raise QualificationError("V8_RUNTIME_EXPLICIT_XPBD_MODE_REQUIRED")
    if (secondary_request is None)!=(selection.secondary_mode=="NONE"):
        raise QualificationError("V8_RUNTIME_SECONDARY_REQUEST_MISMATCH")
    if (surface_request is None)!= (not selection.dynamic_surface_vertices and not selection.pinned_surface_vertices):
        raise QualificationError("V8_RUNTIME_SURFACE_REQUEST_MISMATCH")
    secondary=None; surface=None
    if secondary_request is not None:
        if type(secondary_request) is not DeclaredXPBDSecondaryRequestV1:
            raise QualificationError("V8_RUNTIME_SECONDARY_REQUEST_TYPE")
        secondary=prepare_declared_xpbd_secondary_domain_v1(mesh,rig,skin,mechanics,secondary_request)
        actual={j for r in secondary.regions for j in r.dynamic_joint_ids}
        if actual!={joint_ids[i] for i in selection.dynamic_joints}:
            raise QualificationError("V8_RUNTIME_SECONDARY_DOMAIN_DRIFT")
    if surface_request is not None:
        if type(surface_request) is not DeclaredXPBDSurfaceRequestV1:
            raise QualificationError("V8_RUNTIME_SURFACE_REQUEST_TYPE")
        surface=prepare_declared_xpbd_surface_domain_v1(mesh,rig,skin,mechanics,surface_request)
        if (set(surface.dynamic_vertex_ids)!={vertex_ids[i] for i in selection.dynamic_surface_vertices}
                or set(surface.pinned_vertex_ids)!={vertex_ids[i] for i in selection.pinned_surface_vertices}):
            raise QualificationError("V8_RUNTIME_SURFACE_DOMAIN_DRIFT")
    ownership=qualify_mechanics_physics_domain_ownership_v1(rig,skin,
        xpbd_secondary_domain=secondary,xpbd_surface_domain=surface)
    return dict(mechanics=mechanics,secondary_domain=secondary,surface_domain=surface,
        indexed_ownership=audit,canonical_ownership=ownership,
        canonical_weight_max_abs_error=float(max_error),source_physics_qualified=False,
        attachment_qualified=False,product_release_admission=False)


def evaluate_v8_declared_runtime_sequence_v1(outcome,mesh,rig,skin,steps,*,selection,
        secondary_request=None,surface_request=None,secondary_policy=None,surface_policy=None,
        max_canonical_weight_error,rest_position_tolerance=1e-5,rest_constraint_tolerance=1e-4,
        selected_sockets=(),socket_config=None,trusted_contact_registry=None,max_socket_pairs=128,
        required_attachment_world_positions=None,required_attachment_world_orientations=None,
        solve_attachment_targets=False,relative_attachment_bridges=()):
    """Run existing sequential Mechanics on explicit policy and exact domains.

    No new integration solver. Original per-frame state/timestep and
    attachment-frame checks remain owned by the existing live runtime.
    """
    ready=prepare_v8_declared_runtime_domains_v1(outcome,mesh,rig,skin,selection=selection,
        secondary_request=secondary_request,surface_request=surface_request,
        max_canonical_weight_error=max_canonical_weight_error,
        rest_position_tolerance=rest_position_tolerance,rest_constraint_tolerance=rest_constraint_tolerance)
    sd,fd=ready["secondary_domain"],ready["surface_domain"]
    for domain,policy in ((sd,secondary_policy),(fd,surface_policy)):
        if (domain is None)!=(policy is None) or (domain is not None and getattr(policy,"domain_hash",None)!=domain.domain_hash):
            raise QualificationError("V8_RUNTIME_EXACT_DOMAIN_POLICY_REQUIRED")
    if type(solve_attachment_targets) is not bool or type(relative_attachment_bridges) is not tuple:
        raise QualificationError("V8_RUNTIME_EXPLICIT_ATTACHMENT_SOLVER_POLICY")
    sockets=(); measurement_sha=None
    if selected_sockets:
        if socket_config is None or trusted_contact_registry is None:
            raise QualificationError("V8_SOCKET_EXPLICIT_EVIDENCE_CONTEXT_REQUIRED")
        sockets,measurement_sha=prepare_v8_declared_rigid_sockets_v1(
            outcome,mesh,rig,skin,ready["mechanics"],config=socket_config,
            selected_sockets=selected_sockets,trusted_contact_registry=trusted_contact_registry,
            max_pairs=max_socket_pairs)
    elif type(selected_sockets) is not tuple:
        raise QualificationError("V8_SOCKET_SELECTION_DOMAIN")
    multigoal=solve_attachment_targets or bool(relative_attachment_bridges)
    sequence=evaluate_mechanics_intervention_sequence_v1(mesh,rig,skin,ready["mechanics"],steps,
        solver_mode="DECLARED_MULTI_GOAL_V1" if multigoal else "FABRIK_V1",
        multi_goal_jacobian_mode="ANALYTIC_RESEARCH_V1" if multigoal else "NUMERIC_V1",
        attachment_orientation_mode="SOLVE_DECLARED_RESEARCH_V1" if solve_attachment_targets else "EVALUATE_ONLY",
        required_attachment_world_positions=required_attachment_world_positions,
        required_attachment_world_orientations=required_attachment_world_orientations,
        relative_attachment_bridges=relative_attachment_bridges,
        xpbd_secondary_domain=sd,xpbd_secondary_policy=secondary_policy,
        xpbd_surface_domain=fd,xpbd_surface_policy=surface_policy)
    # Check the actual final vertex bank, including secondary and surface XPBD.
    # Do not repair geometry or promote a failed sequence.
    socket_residuals=tuple(tuple(verify_rigid_socket_frame_v1(
        mesh,rig,skin,frame.pose,frame.deformation,socket,control_state=step.overrides)
        for socket in sockets) for step,frame in zip(steps,sequence.frames))
    return dict(**ready,sequence=sequence,socket_measurement_sha256=measurement_sha,
        rigid_socket_frame_residuals=socket_residuals,
        independent_rigid_socket_selection_count=len(sockets),
        authority="DECLARED_CANONICAL_RUNTIME_DIAGNOSTIC_NOT_SOURCE_PHYSICS")
