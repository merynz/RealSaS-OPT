from __future__ import annotations

"""Extract distinct learned CLOSED slots using the pinned FC bridge.

No role masking, source component IDs, geometric union or nearest weld.
This is an explicit unqualified proposal, not automatic inventory inference.
"""
from dataclasses import dataclass
from hashlib import sha256
import torch
from .component_conditioned_udf_v1 import KIND_CLOSED
from .native_layer_open_boundary_v1 import exact_open_boundary_edges_v1
from .semantic_geometry_prior import RSSvNextSemanticLayerSpec
from .tessa_seeded_surface_v1 import (
    TESSASeededSurfaceV1,tessa_seed_from_flexicubes_v1,build_tessa_seeded_surface_v1,
)
from .native_face_layer_truth_v1 import tensor_sha256_v1

@dataclass(frozen=True)
class IndependentClosedComponentSeedV1:
    seed:TESSASeededSurfaceV1
    component_slot_indices:tuple[int,...]
    field_sha256s:tuple[str,...]
    product_admission_claimed:bool=False

def propose_independent_closed_component_seed_v1(*,model,state,extractor,slot_indices,high_resolution_training=False,context_features=None):
    if (not model.cfg.component_signed_field_enabled
        or state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
        or state.camera_features is not None
        or type(slot_indices) is not tuple or not slot_indices
        or (context_features is None and len(slot_indices)>32)
        or len(set(slot_indices))!=len(slot_indices)):
        raise ValueError("RSS_VNEXT_COMPONENT_CLOSED_SEED_POLICY")
    if context_features is not None:
        if (not model.cfg.component_context_sequence_enabled or context_features.ndim!=3
            or context_features.shape[0]!=1 or not bool(torch.isfinite(context_features).all())):
            raise ValueError("RSS_VNEXT_COMPONENT_CLOSED_CONTEXT_DOMAIN")
        logits=model.component_udf.topology_kind_logits(context_features)
    else:
        logits=model.query_component_topology_kind_logits(state)
    if logits.ndim!=3 or logits.shape[0]!=1 or logits.shape[-1]!=3 or not bool(torch.isfinite(logits).all()):
        raise ValueError("RSS_VNEXT_COMPONENT_CLOSED_KIND_DOMAIN")
    prob=logits[0].detach().float().softmax(-1)
    schema=model.cfg.semantic_role_schema()
    xyz=[];faces=[];comps=[];slots=[];hashes=[];fields=[]
    offset=0;face_count=0;scene_sha=None
    for slot in slot_indices:
        if (type(slot) is not int or not 0<=slot<len(prob)
            or float(prob[slot,KIND_CLOSED])<.75
            or float(prob[slot,KIND_CLOSED]-prob[slot,1:].max())<.2):
            raise ValueError("RSS_VNEXT_COMPONENT_CLOSED_KIND_ABSTAIN")
        def field(h,selected=slot):
            if context_features is not None:
                from .component_context_sequence_v1 import query_component_context_field_v1
                return query_component_context_field_v1(model.component_udf,h,context_features,index=selected,signed=True)
            return model.component_udf.query_signed_slot(
                h,state.region_slot_features,slot_index=selected,
            )
        witness=model.fc_surface_bridge(
            state.scene_triplanes,extractor=extractor,
            role_head=model.presentation_role_head,schema=schema,
            layer=RSSvNextSemanticLayerSpec("closed_slot_%03d"%slot,schema.roles),
            field_policy="SIGNED_HYPOTHESIS_ONLY",signed_field_from_h=field,
            high_resolution_training=high_resolution_training,
        )
        # A closed extraction must not run into the grid boundary or have
        # nonmanifold/duplicate triangles. Require one connected shell per
        # slot until a qualified multi-shell policy exists.
        if len(exact_open_boundary_edges_v1(witness.faces)):
            raise ValueError("RSS_VNEXT_COMPONENT_CLOSED_BOUNDARY_ABSTAIN")
        if int(witness.faces.unique().numel())!=witness.xyz.shape[1]:
            raise ValueError("RSS_VNEXT_COMPONENT_CLOSED_ORPHAN_ABSTAIN")
        boundary=(witness.sample_grid_xyz[0].abs()>=1.-1.e-5).any(-1)
        if bool((witness.signed_field_grid[0,boundary]<=0).any()):
            raise ValueError("RSS_VNEXT_COMPONENT_CLOSED_GRID_BOUNDARY_ABSTAIN")
        values=witness.signed_field_grid.detach().float()
        if any(old.shape==values.shape and bool(((old-values).abs()<=.001).all())
               for old in fields):
            raise ValueError("RSS_VNEXT_COMPONENT_CLOSED_DUPLICATE_FIELD_ABSTAIN")
        fields.append(values)
        one=tessa_seed_from_flexicubes_v1(witness=witness,scene_triplanes=state.scene_triplanes)
        if len(one.vertex_component_ids.unique())!=1:
            raise ValueError("RSS_VNEXT_COMPONENT_CLOSED_MULTI_SHELL_ABSTAIN")
        if scene_sha is not None and scene_sha!=one.scene_sha256:
            raise ValueError("RSS_VNEXT_COMPONENT_CLOSED_SCENE_DRIFT")
        scene_sha=one.scene_sha256
        v=one.original_vertex_count
        if offset+v>2_000_000 or face_count+len(one.faces)>2_000_000:
            raise ValueError("RSS_VNEXT_COMPONENT_CLOSED_BUDGET")
        xyz.append(one.xyz)
        faces.append(one.faces+offset)
        comps.append(torch.full((v,),len(slots),device=one.faces.device,dtype=torch.long))
        slots.append(slot)
        hashes.append(tensor_sha256_v1(witness.signed_field_grid))
        offset+=v;face_count+=len(one.faces)
    x,f,c=torch.cat(xyz,1),torch.cat(faces),torch.cat(comps)
    seed=build_tessa_seeded_surface_v1(
        iris_surface_xyz=x,iris_surface_faces=f,component_ids_by_vertex=c,
        scene_sha256=scene_sha,
        original_surface_sha256=sha256((
            tensor_sha256_v1(x)+tensor_sha256_v1(f)+tensor_sha256_v1(c)
        ).encode()).hexdigest(),
    )
    return IndependentClosedComponentSeedV1(seed,tuple(slots),tuple(hashes))
