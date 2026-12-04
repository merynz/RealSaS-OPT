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
from .rss_vnext_v8_bind_program_v1 import exact_bind_mesh_rows_v1,_array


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
        max_canonical_weight_error,rest_position_tolerance=1e-5,rest_constraint_tolerance=1e-4):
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
    sequence=evaluate_mechanics_intervention_sequence_v1(mesh,rig,skin,ready["mechanics"],steps,
        xpbd_secondary_domain=sd,xpbd_secondary_policy=secondary_policy,
        xpbd_surface_domain=fd,xpbd_surface_policy=surface_policy)
    return dict(**ready,sequence=sequence,
        authority="DECLARED_CANONICAL_RUNTIME_DIAGNOSTIC_NOT_SOURCE_PHYSICS")
