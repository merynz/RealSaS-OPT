from __future__ import annotations

"""Pre-Compiler dynamic writer audit on exact V8 bind/skin addresses."""
from dataclasses import dataclass
import torch
from .native_face_layer_truth_v1 import tensor_sha256_v1
from .attachment_face_correspondence_v1 import axis_sequence_digest_v1
from compiler.realsas_compiler_core.mechanics_physics_ownership_v1 import (
    require_disjoint_dynamic_vertex_writers_v1,
)


def indexed_physics_parent_fields_v1(outcome):
    faces=outcome.get("faces",outcome.get("bind_faces"))
    x=outcome["bind_view"].xyz[0]
    m=outcome["mechanics"]
    return dict(face_sha256=tensor_sha256_v1(faces),bind_sha256=tensor_sha256_v1(x),
        skin_sha256=tensor_sha256_v1(m["hard"][0]),axis_sequence_sha256=axis_sequence_digest_v1(m["seq"]))


@dataclass(frozen=True)
class IndexedPhysicsSelectionV1:
    # Explicit actor-local proposed program domain, never inferred from role.
    secondary_mode: str
    dynamic_joints: tuple[int,...]
    dynamic_surface_vertices: tuple[int,...]
    pinned_surface_vertices: tuple[int,...]
    parent_fields: dict


@torch.no_grad()
def audit_indexed_physics_selection_v1(outcome,selection):
    if type(selection) is not IndexedPhysicsSelectionV1:
        raise ValueError("MATERIAL_PHYSICS_EXPLICIT_SELECTION_REQUIRED")
    if outcome.get("authority") not in ("UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP",
            "UNQUALIFIED_CANONICAL_RECORD_EDIT_MECHANICAL_REEVALUATION"):
        raise ValueError("MATERIAL_PHYSICS_CANONICAL_OUTCOME_REQUIRED")
    fields=indexed_physics_parent_fields_v1(outcome)
    if selection.parent_fields!=fields:
        raise ValueError("MATERIAL_PHYSICS_PARENT_DRIFT")
    x=outcome["bind_view"].xyz[0]
    w=outcome["mechanics"]["hard"][0]
    if (w.ndim!=2 or w.shape[0]!=len(x) or not w.shape[1]
            or not bool(torch.isfinite(w).all()) or bool((w<0).any())
            or bool(((w.sum(-1)-1).abs()>1e-5).any())):
        raise ValueError("MATERIAL_PHYSICS_SKIN_DOMAIN")
    def indices(values,n):
        if (type(values) is not tuple or len(set(values))!=len(values)
                or any(type(v) is not int or not 0<=v<n for v in values)):
            raise ValueError("MATERIAL_PHYSICS_SELECTION_ADDRESS")
        return set(values)
    joints=indices(selection.dynamic_joints,w.shape[1])
    dynamic=indices(selection.dynamic_surface_vertices,len(x))
    pins=indices(selection.pinned_surface_vertices,len(x))
    if (selection.secondary_mode not in ("NONE","DECLARED_OSCILLATOR","DECLARED_XPBD_JOINT")
            or (selection.secondary_mode=="NONE")!= (not joints)
            or dynamic&pins):
        raise ValueError("MATERIAL_PHYSICS_SELECTION_MODE")
    owned=torch.where((w[:,sorted(joints)]>0).any(-1))[0].tolist() if joints else []
    require_disjoint_dynamic_vertex_writers_v1(joint_owned_vertices=owned,
        surface_dynamic_vertices=dynamic,error_code="MATERIAL_PHYSICS_DYNAMIC_WRITER_OVERLAP")
    return dict(**fields,secondary_mode=selection.secondary_mode,
        secondary_owned_vertices=tuple(owned),dynamic_surface_vertices=tuple(sorted(dynamic)),
        pinned_surface_vertices=tuple(sorted(pins)),disjoint=True,
        authority="INDEXED_DYNAMIC_WRITER_AUDIT_NOT_PHYSICS_ACTIVATION",
        physics_execution_qualified=False,compiler_admission=False)
