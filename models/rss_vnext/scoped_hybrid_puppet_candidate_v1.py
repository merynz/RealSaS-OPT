"""Source-free dynamic scoped hybrid geometry and rigged candidate.

This is a candidate bridge, not Compiler admission or an extractor quality
claim. Each generated field can yield multiple connected indexed shells.
Field lineage, semantic classes and connected components remain distinct.
No native inventory, source count, source labels or source geometry enter.
"""
from dataclasses import dataclass
from hashlib import sha256
import torch
from torch import Tensor
from .component_sequence_candidate_v2 import CLOSED,OPEN
from .open_udf_surface_v1 import extract_open_udf_surface_v1,tensor_bytes_sha256_v1
from .native_layer_open_boundary_v1 import exact_open_boundary_edges_v1
from .semantic_geometry_prior import RSSvNextSemanticLayerSpec
from .tessa_seeded_surface_v1 import (
    TESSASeededSurfaceV1,tessa_seed_from_flexicubes_v1,build_tessa_seeded_surface_v1,
)
from .axis_rollout_skin_correspondence_v1 import generate_training_rollout_v1
from compiler.realsas_compiler_core.rig_constraint_schema_v1 import RIG_CONSTRAINT_OPERATOR_IDS_V1


@dataclass(frozen=True)
class ScopedHybridSeedV1:
    seed:TESSASeededSurfaceV1
    component_to_field:tuple[int,...]
    field_kinds:tuple[int,...]
    field_sha256s:tuple[str,...]
    production_admitted:bool=False


def assemble_scoped_seeds_v1(*,scene,parts,field_kinds,field_hashes,
                             max_total_vertices,max_total_faces):
    """Assemble independently extracted indexed fields; never XYZ weld.

    parts: (xyz[1,V,3], faces[F,3], local connectivity IDs[V]) per field.
    Generated component IDs are offset and retained separately from field IDs.
    """
    if (not parts or len(parts)!=len(field_kinds) or len(parts)!=len(field_hashes)
        or any(k not in (OPEN,CLOSED) for k in field_kinds)
        or type(max_total_vertices) is not int or max_total_vertices<3
        or type(max_total_faces) is not int or max_total_faces<1
        or any(not isinstance(h,str) or len(h)!=64 or any(c not in "0123456789abcdef" for c in h)
               for h in field_hashes)):
        raise ValueError("SCOPED_HYBRID_ASSEMBLY_POLICY")
    xs,fs,cs,lineage=[],[],[],[]
    vcount=fcount=0
    for i,(x,f,c) in enumerate(parts):
        if (x.ndim!=3 or x.shape[0]!=1 or x.shape[-1]!=3 or x.shape[1]<3
            or f.ndim!=2 or f.shape[-1]!=3 or not len(f) or f.dtype!=torch.long
            or f.min()<0 or f.max()>=x.shape[1]
            or c.shape!=(x.shape[1],) or c.dtype!=torch.long or (c<0).any()
            or any(a.device!=scene.device for a in (x,f,c)) or x.dtype!=scene.dtype
            or not torch.isfinite(x).all() or (x.abs()>1.00001).any()
            or f.unique().numel()!=x.shape[1] or not (c[f]==c[f[:,0:1]]).all()):
            raise ValueError("SCOPED_HYBRID_ASSEMBLY_DOMAIN")
        boundary=exact_open_boundary_edges_v1(f)
        if (field_kinds[i]==CLOSED and len(boundary)) or (field_kinds[i]==OPEN and not len(boundary)):
            raise ValueError("SCOPED_HYBRID_ASSEMBLY_DOMAIN_HOLD")
        unique,local=torch.unique(c,sorted=True,return_inverse=True)
        if field_kinds[i]==OPEN and local[boundary[:,0]].unique().numel()!=len(unique):
            raise ValueError("SCOPED_HYBRID_OPEN_CLOSED_SHELL_LEAK")
        if vcount+x.shape[1]>max_total_vertices or fcount+len(f)>max_total_faces:
            raise ValueError("SCOPED_HYBRID_ASSEMBLY_RESOURCE_HOLD")
        xs.append(x);fs.append(f+vcount);cs.append(local+len(lineage))
        lineage.extend([i]*len(unique))
        vcount+=x.shape[1];fcount+=len(f)
    x,f,c=torch.cat(xs,1),torch.cat(fs),torch.cat(cs)
    seed=build_tessa_seeded_surface_v1(
        iris_surface_xyz=x,iris_surface_faces=f,component_ids_by_vertex=c,
        scene_sha256=tensor_bytes_sha256_v1(scene),
        original_surface_sha256=sha256((
            tensor_bytes_sha256_v1(x)+tensor_bytes_sha256_v1(f)+tensor_bytes_sha256_v1(c)
        ).encode()).hexdigest())
    return ScopedHybridSeedV1(seed,tuple(lineage),tuple(field_kinds),tuple(field_hashes))


@torch.no_grad()
def propose_scoped_hybrid_seed_v1(*,model,state,extractor,step_budget,
        generated_skeleton_feedback=False,open_resolution=(24,24,24),
        max_total_vertices=2_000_000,max_total_faces=2_000_000):
    """Reuse existing FC and directional open-UDF candidates on learned scopes.

    Unresolved domain is HOLD, not a fabricated OPEN or global SDF fallback.
    Explicit resource policies do not truncate field proposals.
    """
    if (not model.cfg.hybrid_scoped_fields_v3 or model.training
        or state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
        or state.generated_view_count!=6 or state.camera_features is not None
        or type(max_total_vertices) is not int or max_total_vertices<3
        or type(max_total_faces) is not int or max_total_faces<1):
        raise ValueError("SCOPED_HYBRID_INFERENCE_POLICY")
    predicted=model.propose_premesh_field_contexts_v1(
        state,step_budget=step_budget,generated_skeleton_feedback=generated_skeleton_feedback)
    fields,kinds,memory=(predicted["field_contexts"],predicted["kinds"],predicted["articulation_memory"])
    if any(k not in (OPEN,CLOSED) for k in kinds):
        raise ValueError("SCOPED_HYBRID_UNRESOLVED_DOMAIN_HOLD")
    if CLOSED in kinds and extractor is None:
        raise ValueError("SCOPED_HYBRID_FLEXICUBES_REQUIRED")
    scene=state.scene_triplanes
    scene_hash=tensor_bytes_sha256_v1(scene)
    schema=model.cfg.semantic_role_schema()
    parts=[];hashes=[];probes_seen=[];vcount=fcount=0
    probe_xyz=torch.cartesian_prod(*[
        torch.linspace(-.9,.9,6,device=scene.device,dtype=scene.dtype) for _ in range(3)])
    def query(points,i,signed):
        rows=torch.arange(len(points),device=points.device)
        return model.query_sparse_surface_fields_v4(state,points[None],
            fields[i:i+1],rows,torch.zeros_like(rows),signed=signed,
            articulation_memory=memory)
    for i,kind in enumerate(kinds):
        # Identical probes are ambiguous, not grounds to merge or discard.
        p=query(probe_xyz,i,False).float()
        if any(torch.allclose(p,old,atol=.001,rtol=0.) for old in probes_seen):
            raise ValueError("SCOPED_HYBRID_DUPLICATE_FIELD_HOLD")
        probes_seen.append(p)
        if kind==CLOSED:
            def signed_from_h(h):
                h=model.condition_geometry_on_premesh_rig_v1(h,memory)[0]
                rows=torch.arange(len(h),device=h.device)
                return model.component_udf.query_sparse_pairs_v4(
                    h,fields[i:i+1],rows,torch.zeros_like(rows),signed=True)[None]
            witness=model.fc_surface_bridge(scene,extractor=extractor,
                role_head=model.presentation_role_head,schema=schema,
                layer=RSSvNextSemanticLayerSpec("scoped_field_%d"%i,schema.roles),
                field_policy="SIGNED_HYPOTHESIS_ONLY",signed_field_from_h=signed_from_h)
            grid_boundary=(witness.sample_grid_xyz[0].abs()>=1.-1.e-5).any(-1)
            if (witness.signed_field_grid[0,grid_boundary]<=0).any():
                raise ValueError("SCOPED_HYBRID_SIGN_GRID_BOUNDARY_HOLD")
            seed=tessa_seed_from_flexicubes_v1(witness=witness,scene_triplanes=scene)
            if seed.scene_sha256!=scene_hash:
                raise ValueError("SCOPED_HYBRID_SCENE_DRIFT")
            part=(seed.xyz,seed.faces,seed.vertex_component_ids)
            field_hash=tensor_bytes_sha256_v1(witness.signed_field_grid)
        else:
            remain=max_total_vertices-vcount
            if remain<3:
                raise ValueError("SCOPED_HYBRID_ASSEMBLY_RESOURCE_HOLD")
            candidate=extract_open_udf_surface_v1(scene_triplanes=scene,
                query_unsigned_distance=lambda points:query(points,i,False),
                resolution=open_resolution,max_output_vertices=min(200_000,remain))
            candidate.validate()
            if candidate.scene_sha256!=scene_hash:
                raise ValueError("SCOPED_HYBRID_SCENE_DRIFT")
            part=(candidate.xyz,candidate.faces,candidate.component_ids)
            field_hash=candidate.sampled_udf_sha256
        vcount+=part[0].shape[1];fcount+=len(part[1])
        if vcount>max_total_vertices or fcount>max_total_faces:
            raise ValueError("SCOPED_HYBRID_ASSEMBLY_RESOURCE_HOLD")
        parts.append(part);hashes.append(field_hash)
    return assemble_scoped_seeds_v1(scene=scene,parts=parts,field_kinds=kinds,
        field_hashes=hashes,max_total_vertices=max_total_vertices,max_total_faces=max_total_faces),predicted


@torch.no_grad()
def propose_scoped_hybrid_puppet_v1(*,model,state,extractor,step_budget,
                                    generated_skeleton_feedback=False,**extraction_policy):
    """One same-H research route from learned fields to TESSA, AXIS and MIRA.

    Uses actual generated AXIS tokens (including emitted skin codes).
    No canonical product, attachment, motion or Compiler authority is claimed.
    """
    assembled,premesh=propose_scoped_hybrid_seed_v1(model=model,state=state,
        extractor=extractor,step_budget=step_budget,
        generated_skeleton_feedback=generated_skeleton_feedback,**extraction_policy)
    result=model.build_seeded_mechanics_candidate_v1(state,assembled.seed)
    mesh=result["mesh_candidate"]
    structural=model._structural_memory(state,None)
    memory=model._control_memory(state,structural,mesh)
    alignment=(model.humanoid_body_aligner(vertex_xyz=mesh.rest_vertices_iris,
        vertex_features=mesh.local_features,vertex_mass=model._surface_conditioning_mass(mesh)[0])
        if model.humanoid_body_aligner is not None else None)
    seq=generate_training_rollout_v1(model,memory,alignment,RIG_CONSTRAINT_OPERATOR_IDS_V1)
    if seq is None:
        raise ValueError("SCOPED_HYBRID_FINAL_RIG_HOLD")
    controls=model.axis(memory,seq)
    weights,valid,joints=model.mira(mesh.mechanics_local_features,mesh.rest_vertices_iris,
        controls["hidden"],controls["skin_code_logits"],seq,
        vertex_normals=mesh.normals,faces=mesh.faces,use_emitted_skin_codes=True)
    if (weights.ndim!=3 or weights.shape[:2]!=mesh.rest_vertices_iris.shape[:2]
        or not torch.isfinite(weights).all() or not bool(valid.all())):
        raise ValueError("SCOPED_HYBRID_SKIN_HOLD")
    return dict(result,field_inventory=assembled,premesh_skeleton_sequence=premesh["skeleton_sequence"],
        control_sequence=seq,skin_weight_proposal=weights,skin_joint_valid_mask=valid,
        dynamic_mesh_candidate=model.dynamic_refine(mesh,weights,joints),
        product_admitted=False)
