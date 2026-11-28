from __future__ import annotations

"""Source-free research inference using the same pre-mesh AXIS memory as training.

Deliberately does not expose the Compiler candidate ABI or ProductProof.
A rig program can exist when surface realization abstains. No teacher mesh,
source component IDs, teacher sequence, skin or correspondence is accepted.
"""
from dataclasses import dataclass

import torch
from torch import Tensor

from models.axis.rig_program_model_v6 import RigTokenKindV6
from .pre_mesh_control_context_v1 import build_pre_mesh_control_context_v1
from .axis_rollout_skin_correspondence_v1 import generate_training_rollout_v1
from .automatic_component_seed_v1 import propose_automatic_component_seed_v1
from .native_first_realization_v1 import CANDIDATE_ABSTENTIONS, POLICY


@dataclass(frozen=True)
class NativeFirstTeacherFreeProposalV1:
    rig_status: str
    geometry_status: str
    skin_status: str
    rig_sequence: object | None
    research_mesh: object | None
    research_skin: Tensor | None
    geometry_failure: str=""
    policy: str=POLICY
    compiler_admission: bool=False


@torch.no_grad()
def propose_native_first_teacher_free_v1(
    *,model,rgba,camera_features,generated_rgba,generated_cameras,
    generated_normals,generation_checkpoint_sha256,source_binding_sha256,
    executable_constraint_operators,flexicubes_extractor,
) -> NativeFirstTeacherFreeProposalV1:
    if (model.training or not model.cfg.component_signed_field_enabled
        or model.cfg.axis_body_role_policy!="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
        or camera_features is not None
        or flexicubes_extractor is None or rgba.shape[0]!=1
        or type(executable_constraint_operators) is not tuple):
        raise ValueError("RSS_VNEXT_NATIVE_FIRST_INFERENCE_DOMAIN")
    # Match training exactly: only image-local original tokens; no measured
    # source camera projection and no unused topology forward before AXIS.
    state=model.encode_generated_multiview(
        rgba,None,generated_rgba=generated_rgba,
        generated_cameras=generated_cameras,generated_normals=generated_normals,
        generation_checkpoint_sha256=generation_checkpoint_sha256,
        source_binding_sha256=source_binding_sha256,
    )
    if (state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
        or state.camera_features is not None
        or state.source_camera_authority!="UNKNOWN_NO_ORIGINAL_CAMERA_PROJECTION"):
        raise ValueError("RSS_VNEXT_NATIVE_FIRST_INFERENCE_SCENE")
    # Predict mechanics first, with no indexed mesh prerequisite.
    context=build_pre_mesh_control_context_v1(model,state)
    seq=generate_training_rollout_v1(
        model,context.memory,context.body_alignment,executable_constraint_operators)
    rig_status="UNQUALIFIED_RIG_PROPOSAL" if seq is not None else "RIG_RESOURCE_ABSTAIN"
    try:
        proposal=propose_automatic_component_seed_v1(
            model=model,state=state,extractor=flexicubes_extractor)
        candidate=model.build_seeded_mechanics_candidate_v1(
            state,proposal.seed,structural_memory=model._structural_memory(state,None),
            adaptive_refinement=True)
        mesh=candidate["mesh_candidate"]
        if (candidate["mesh_status"]!="UNQUALIFIED_SINGLE_SURFACE_CANDIDATE"
            or mesh.seeded_surface is None):
            raise RuntimeError("RSS_VNEXT_NATIVE_FIRST_INFERENCE_MESH_INTEGRITY")
    except ValueError as exc:
        if str(exc) not in CANDIDATE_ABSTENTIONS:
            raise
        return NativeFirstTeacherFreeProposalV1(
            rig_status,"EXTRACTION_ABSTAINED","NO_INDEXED_MESH",seq,None,None,str(exc))
    if seq is None or not bool((seq.kind_ids==int(RigTokenKindV6.SKIN_CODE)).any()):
        return NativeFirstTeacherFreeProposalV1(
            rig_status,"UNQUALIFIED_INDEXED_CANDIDATE","NO_RIG_SKIN_PROGRAM",seq,mesh,None)
    controls=model.axis(context.memory,seq)
    skin,valid,_=model.mira(
        mesh.mechanics_local_features,mesh.rest_vertices_iris,
        controls["hidden"],controls["skin_code_logits"],seq,
        vertex_normals=mesh.normals,faces=mesh.faces,use_emitted_skin_codes=True)
    if (not bool(valid.all()) or not bool(torch.isfinite(skin).all())
        or skin.shape[:2]!=mesh.rest_vertices_iris.shape[:2]):
        raise ValueError("RSS_VNEXT_NATIVE_FIRST_INFERENCE_SKIN_INTEGRITY")
    return NativeFirstTeacherFreeProposalV1(
        rig_status,"UNQUALIFIED_INDEXED_CANDIDATE","UNQUALIFIED_EMITTED_SKIN",
        seq,mesh,skin)
