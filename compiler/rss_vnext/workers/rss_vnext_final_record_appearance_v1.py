"""Final edited native material appearance -> existing UV bake.

The producer queries the already trained material field on REFERENCE face
addresses, after final edit selection. Bind and observation poses share
the same indexed surface. No nearest-coordinate transfer or fresh topology.
"""
from __future__ import annotations
import torch
from models.rss_vnext.surface_appearance_lattice_v1 import (
    lattice_subdivision_v1,lattice_barycentric_v1,query_surface_appearance_lattice_v1,MATERIAL_POLICY,
)


APPEARANCE_FRAME_POLICY = "ANATOMICAL_REFERENCE_TO_OBSERVATION_IRIS_GRID_V2"


def final_record_h_support_v2(xyz,faces,frame,subdivision):
    """Deterministic CPU FP64 address support, not source visibility proof.

    The support predicate uses barycentric grid coordinates and a fixed 1e-6
    boundary tolerance, independent of GPU matmul rounding. It does not
    confer source ownership or validate H's learned values.
    """
    from models.rss_vnext.material_observation_anatomical_frame_v1 import ObservationAnatomicalFrameV1
    cpu_frame=ObservationAnatomicalFrameV1(frame.center.detach().cpu(),frame.log_scale.detach().cpu())
    g=cpu_frame.grid_points(xyz.detach().cpu())[0]
    f=faces.detach().cpu()
    vertex=(g.abs()<=1.+1e-6).all(-1)
    bary=lattice_barycentric_v1(subdivision,device=g.device,dtype=torch.float64)
    rows=[]
    for start in range(0,len(f),4096):
        points=torch.einsum("sk,fkc->fsc",bary,g[f[start:start+4096]])
        rows.append((points.abs()<=1.+1e-6).all(-1))
    return vertex.to(xyz.device),torch.cat(rows,0).to(xyz.device)


def validate_final_record_appearance_v1(fields,*,vertex_count,face_count,subdivision):
    if subdivision!=lattice_subdivision_v1(face_count):
        raise ValueError("FINAL_RECORD_APPEARANCE_SUBDIVISION")
    k=(subdivision+1)*(subdivision+2)//2
    shapes=dict(appearance_vertex_logits=(vertex_count,5),
        appearance_lattice_logits=(face_count,k,5),
        appearance_opacity_logits=(face_count,k),slr_face_role_logits=(face_count,4))
    emb=fields["slr_face_instance_embedding"]
    if emb.ndim!=2 or emb.shape[0]!=face_count or not 1<=emb.shape[1]<=1024:
        raise ValueError("FINAL_RECORD_SLR_INSTANCE_DOMAIN")
    shapes["slr_face_instance_embedding"]=tuple(emb.shape)
    rel=fields["graphics_region_relation_logits"]
    if rel.ndim!=3 or rel.shape[0]!=rel.shape[1] or rel.shape[-1]!=3 or not 2<=rel.shape[0]<=256:
        raise ValueError("FINAL_RECORD_GRAPHICS_REGION_DOMAIN")
    r=rel.shape[0]
    valid=fields["graphics_region_relation_valid"]
    if (valid.dtype!=torch.bool or valid.shape!=(r,r)
            or not torch.equal(valid,~torch.eye(r,dtype=torch.bool,device=valid.device))):
        raise ValueError("FINAL_RECORD_GRAPHICS_REGION_MASK")
    shapes.update(graphics_region_membership_logits=(vertex_count,r+1),graphics_region_relation_logits=(r,r,3))
    for key,shape in (("appearance_vertex_h_supported",(vertex_count,)),
                      ("appearance_lattice_h_supported",(face_count,k))):
        mask=fields.get(key)
        if not isinstance(mask,torch.Tensor) or mask.dtype!=torch.bool or mask.shape!=shape:
            raise ValueError("FINAL_RECORD_APPEARANCE_SUPPORT_DOMAIN")
    if set(fields)!=set(shapes)|{"graphics_region_relation_valid","appearance_vertex_h_supported",
                                "appearance_lattice_h_supported"} or any(
        not isinstance(fields[key],torch.Tensor) or fields[key].shape!=shape
        or fields[key].dtype!=torch.float32 or not bool(torch.isfinite(fields[key]).all())
        for key,shape in shapes.items()):
        raise ValueError("FINAL_RECORD_APPEARANCE_TENSOR_DOMAIN")


@torch.no_grad()
def produce_final_record_appearance_v1(model,state,final,*,observation_frame):
    if model.training or final.get("authority")!="UNQUALIFIED_SINGLE_REFERENCE_RECORD_EDIT_CANDIDATE":
        raise ValueError("FINAL_RECORD_APPEARANCE_MODEL_DOMAIN")
    o=final["outcome"];out=o["reference_view"];faces=o["faces"]
    if not torch.equal(faces,final["surface"].retained_faces):
        raise ValueError("FINAL_RECORD_APPEARANCE_FACE_DRIFT")
    from models.rss_vnext.material_observation_anatomical_frame_v1 import ObservationAnatomicalFrameV1
    if type(observation_frame) is not ObservationAnatomicalFrameV1:
        raise ValueError("FINAL_RECORD_APPEARANCE_OBSERVATION_FRAME_REQUIRED")
    domain=model.tessa.material_domain
    def grid_query(points):
        return observation_frame.grid_points(points).float()
    def material_query(ids,bary):
        return domain.query_appearance(out.surface_h,out.xyz,ids,bary)
    n,lattice,opacity=query_surface_appearance_lattice_v1(
        rest_xyz=out.xyz,faces=faces,scene_triplanes=state.scene_triplanes,
        iris=model.iris,graphics_head=model.graphics,material_query=material_query,material_opacity=True,
        iris_query_points=grid_query)
    vertex_supported,lattice_supported=final_record_h_support_v2(out.xyz,faces,observation_frame,n)
    h=model.iris.query(state.scene_triplanes,grid_query(out.xyz))["H"]
    vertex=model.graphics(h)[0].float()
    # Border extension is not H support. Material RGB, opacity and
    # uncertainty retain their separately addressed predictions.
    vertex=torch.where(vertex_supported[:,None],vertex,torch.zeros_like(vertex))
    lattice=lattice.clone()
    lattice[...,3]=torch.where(lattice_supported,lattice[...,3],torch.zeros_like(lattice[...,3]))
    slr=o["slr_prediction"]
    relation=state.region_relation_logits;valid=state.region_relation_valid_mask
    if (relation is None or valid is None or relation.shape[0]!=1 or valid.shape[0]!=1
            or not bool(((valid==0)|(valid==1)).all())):
        raise ValueError("FINAL_RECORD_TYPED_GRAPHICS_RELATIONS_REQUIRED")
    membership=model.semantic(h)+model.semantic_structure.assign(h,state.region_slot_features)
    fields=dict(appearance_vertex_logits=vertex,appearance_lattice_logits=lattice.float(),
        appearance_opacity_logits=opacity.float(),slr_face_role_logits=slr.role_logits.float(),
        slr_face_instance_embedding=slr.instance_embedding.float(),
        graphics_region_membership_logits=membership[0].float(),
        graphics_region_relation_logits=relation[0].float(),graphics_region_relation_valid=valid[0].bool(),
        appearance_vertex_h_supported=vertex_supported,appearance_lattice_h_supported=lattice_supported)
    validate_final_record_appearance_v1(fields,vertex_count=out.xyz.shape[1],
        face_count=len(faces),subdivision=n)
    return fields


def bake_final_record_uv_v1(*,mesh,source,tensors,policy,scene_sha256,uv_page_policy="AUTO"):
    from .rss_vnext_source_rgb_projection_candidate_v1 import build_single_observation_rgb_candidates_v1
    from .rss_vnext_native_uv_transport_v1 import compile_product_uv_candidate_v1
    if uv_page_policy not in ("AUTO","PAGED","ADAPTIVE","DETAIL"):
        raise ValueError("FINAL_RECORD_UV_PAGE_POLICY")
    n=lattice_subdivision_v1(len(mesh.faces))
    from .rss_vnext_final_record_archive_v1 import APPEARANCE_FIELDS
    fields={k:tensors[k] for k in APPEARANCE_FIELDS}
    validate_final_record_appearance_v1(fields,vertex_count=len(mesh.vertices),face_count=len(mesh.faces),subdivision=n)
    source_blob,source_manifest=build_single_observation_rgb_candidates_v1(
        source=source,mesh=mesh,observation_xyz=tensors["observation_xyz"].double().numpy(),
        faces=tensors["faces"].numpy(),policy=policy)
    # AUTO may choose the explicit compact chart policy when the fixed32
    # producer's conservative byte bound cannot fit. Do not retry after a
    # failed bake or change the requested PAGED/ADAPTIVE/DETAIL modes.
    from .rss_vnext_uv_page_plan_v1 import plan_product_uv_pages_v1
    compact=False
    if uv_page_policy=="AUTO" and len(mesh.faces)>4096:
        try:
            p=plan_product_uv_pages_v1(canonical_mesh_lineage_hash=mesh.mesh_lineage_hash,
                face_count=len(mesh.faces))
            compact=sum(q.atlas_width_px*q.atlas_height_px*25+q.face_count*96+512
                        for q in p.pages)>512*1024*1024
        except ValueError:
            compact=True
    atlas,manifest=compile_product_uv_candidate_v1(mesh=mesh,source_rgb_candidates=source_blob,
        paged=uv_page_policy!="AUTO" or len(mesh.faces)>4096,
        native_preview_required=True,compact16=compact,adaptive_flat=uv_page_policy=="ADAPTIVE",
        adaptive_detail=uv_page_policy=="DETAIL",
        graphics_vertex_logits=fields["appearance_vertex_logits"].numpy(),
        graphics_scene_content_sha256=scene_sha256,
        surface_appearance_logits=fields["appearance_lattice_logits"].numpy(),
        surface_appearance_subdivision=n,surface_appearance_policy=MATERIAL_POLICY,
        surface_material_opacity_logits=fields["appearance_opacity_logits"].numpy())
    if manifest.get("source_view_count")!=1 or manifest["source_view_color_texel_counts"][1]!=0:
        raise ValueError("FINAL_RECORD_UV_SINGLE_OBSERVATION_DRIFT")
    return source_blob,source_manifest,atlas,manifest


def compile_final_record_graphics_v1(request,*,mesh,rig,skin,read_object,consumer,uv_page_policy):
    """Replay canonical mesh and original source, then reuse graph + UV owners."""
    from dataclasses import replace
    from compiler.realsas_compiler_core.hashing import content_sha256
    from compiler.realsas_compiler_core.graphics_v1 import (
        _adj,_rss_typed_face_graphics_candidates_v1,build_graphics_evidence_v1,
        TYPED_PAIR_BLOCK_POLICY_V1,TYPED_PAIR_MAX_PAIRS_V1,
        compile_graphics_on_canonical_puppet_v1,compiled_graphics_hash_v1,GraphicsViewStateV1,
    )
    from compiler.realsas_compiler_core.rss_vnext_uncalibrated_upload_v1 import (
        SINGLE_ARTIFACT_TYPE,decode_uncalibrated_single_image_source_v1,
    )
    from .rss_vnext_final_record_transport_v1 import SCENE,RECEIPT
    from .rss_vnext_final_record_mechanics_v1 import _parents,lower_final_bind_rig_v1
    from .rss_vnext_rig_executor_v4 import CANONICAL_MESH,STATIC_QUALIFICATION,_bytes
    from .rss_vnext_final_record_archive_v1 import APPEARANCE_FIELDS
    # The existing Graphics request includes Mechanics/Skin artifacts as
    # well. Replay only the exact typed Mesh parent subset here, without
    # weakening the strict parent cardinality of the earlier owners.
    kinds={SINGLE_ARTIFACT_TYPE,SCENE,RECEIPT,CANONICAL_MESH,STATIC_QUALIFICATION}
    all_refs=request.get("input_artifacts") or ()
    if any(type(r) is not dict for r in all_refs):
        raise ValueError("FINAL_RECORD_GRAPHICS_PARENT_DOMAIN")
    if any(r.get("artifact_type") in ("RealSaS.RSSvNextUncalibratedTwoImageSource",
            "RealSaS.RSSvNextTwoViewSource","RealSaS.GraphicsEvidence") for r in all_refs):
        raise ValueError("FINAL_RECORD_GRAPHICS_FOREIGN_SOURCE")
    sub=dict(request,input_artifacts=[r for r in all_refs if r.get("artifact_type") in kinds])
    src,refs,receipt,replay_mesh,t,witness=_parents(sub,read_object,consumer)
    if replay_mesh.mesh_lineage_hash!=mesh.mesh_lineage_hash or not APPEARANCE_FIELDS<=set(t):
        raise ValueError("FINAL_RECORD_GRAPHICS_APPEARANCE_PARENT_REQUIRED")
    expected_rig,code,_,_=lower_final_bind_rig_v1(mesh,t,receipt,consumer)
    if expected_rig.rig_lineage_hash!=rig.rig_lineage_hash or skin.skin_code_proposal_hash!=code.proposal_lineage_hash:
        raise ValueError("FINAL_RECORD_GRAPHICS_RIG_SKIN_PARENT_DRIFT")
    vmap={v.canonical_mesh_vertex_id:i for i,v in enumerate(mesh.vertices)}
    f=tuple(tuple(vmap[v] for v in face) for face in mesh.faces)
    if f!=tuple(map(tuple,t["faces"].tolist())):
        raise ValueError("FINAL_RECORD_GRAPHICS_FACE_ORDER_DRIFT")
    # Verify actual deployed skin values, not merely the claimed parent hash.
    jmap={j.canonical_joint_id:i for i,j in enumerate(rig.joints)}
    hard=t["skin"][0].double()
    deployed=torch.zeros_like(hard)
    for row in skin.rows:
        for jid,w in row.influences: deployed[vmap[row.canonical_mesh_vertex_id],jmap[jid]]=w
    if not torch.equal(deployed>0,hard>0) or not torch.allclose(deployed,hard,atol=consumer.budget.numeric_tolerance,rtol=0):
        raise ValueError("FINAL_RECORD_GRAPHICS_DEPLOYED_SKIN_DRIFT")
    scene_sha=refs[SCENE]["content_sha256"]
    binding=content_sha256(dict(schema="RSSvNext.FinalRecordGraphicsBinding.v1",
        typed_pair_numeric_policy=TYPED_PAIR_BLOCK_POLICY_V1,
        archive_sha256=receipt["archive_sha256"],scene_sha256=scene_sha,
        source_binding_sha256=receipt["source_binding_sha256"],mesh=mesh.mesh_lineage_hash))
    vertex_probs=t["graphics_region_membership_logits"].double().softmax(-1)
    unknown=torch.zeros_like(vertex_probs);unknown[:,-1]=1.
    vertex_probs=torch.where(t["appearance_vertex_h_supported"][:,None],vertex_probs,unknown)
    probs=vertex_probs[t["faces"]].mean(1)
    adjacent=tuple(sorted(_adj(f,max_pairs=TYPED_PAIR_MAX_PAIRS_V1)))
    fp={i:(tuple(float(x) for x in p[:-1]),float(p[-1])) for i,p in enumerate(probs)}
    rows,coverage=_rss_typed_face_graphics_candidates_v1(
        scene=dict(region_relation_logits=t["graphics_region_relation_logits"].double().tolist(),
                   region_relation_valid_mask=t["graphics_region_relation_valid"].tolist()),
        face_probabilities=fp,adjacent_pairs=adjacent,evidence_hash=binding,blocked=True)
    evidence=build_graphics_evidence_v1(mesh_binding_hash=mesh.mesh_lineage_hash,
        static_relations=rows,view_relations=(),metadata=dict(
            source_neural_evidence_hash=binding,real_source_static_alpha_replayed=True,
            candidate_region_unknown_retained=True,typed_candidate_pair_coverage=coverage,
            typed_pair_numeric_policy=TYPED_PAIR_BLOCK_POLICY_V1,
            source_2d_drawable_truth=False,original_source_camera_observed=False))
    compiled=compile_graphics_on_canonical_puppet_v1(mesh=mesh,rig=rig,skin=skin,
        source_graphics_binding_hash=binding,evidence=evidence)
    from .rss_vnext_instance_graphics_v8 import refine_instance_graphics_v8
    compiled,instance_report=refine_instance_graphics_v8(compiled,t,policy=getattr(consumer,"slr_partition_policy",None))
    candidates=tuple(sorted(x.fragment_id for x in compiled.fragments))
    views=tuple(GraphicsViewStateV1(i,candidates,(),metadata=dict(
        camera_authority="VIRTUAL_PRODUCT_DIRECTION_NOT_SOURCE_CAMERA",
        visibility_known_from_original_source=False,visibility_unknown_fragment_ids=candidates,
        unobserved_visibility_raster_policy="DRAW_GEOMETRY_AND_DEFER_OCCLUSION_TO_DEPTH",
        source_order_edges_observed=False,pose_conditioned_source_visibility_qualified=False,
        view_was_generated_or_hypothesized=True)) for i in range(8))
    compiled=replace(compiled,views=views,graph_hash="",metadata={**compiled.metadata,
        "origin":"SINGLE_OBSERVATION_FINAL_MATERIAL_RECORD_GRAPHICS_CANDIDATES",
        "qualified_source_occlusion":False,"qualified_drawable_source_truth":False,
        "qualified_source_attachments":False,"source_rgb_surface_owner_qualified":False,
        "unobserved_draw_order_deferred_to_geometry_depth":True,
        "eight_virtual_runtime_views_not_source_observations":True,
        "independent_editability_proven":False})
    compiled=replace(compiled,graph_hash=compiled_graphics_hash_v1(compiled))
    source=decode_uncalibrated_single_image_source_v1(_bytes(src,read_object,limit=70*1024*1024))
    source_blob,source_manifest,atlas,atlas_manifest=bake_final_record_uv_v1(mesh=mesh,source=source,
        tensors=t,policy=consumer.static_observation_policy,scene_sha256=scene_sha,uv_page_policy=uv_page_policy)
    w=dict(schema="RealSaS.RSSvNext.GraphicsNativeCandidateReceipt.v1",
        unified_checkpoint_sha256=consumer.binding.checkpoint_sha256,source_binding_sha256=source.source_binding_sha256,
        neural_evidence_hash=binding,canonical_mesh_lineage_hash=mesh.mesh_lineage_hash,
        canonical_rig_lineage_hash=rig.rig_lineage_hash,canonical_skin_lineage_hash=skin.skin_lineage_hash,
        candidate_graph_hash=compiled.graph_hash,source_evidence_binding_court_hash=content_sha256(witness),
        original_observation_count=1,appearance_binding=receipt["archive"]["appearance_binding"],
        slr_face_role_and_instance_predictions_carried=True,slr_partition_execution_qualified=False,
        predicted_instance_graphics=instance_report,
        appearance_frame_policy=APPEARANCE_FRAME_POLICY,
        appearance_vertex_h_supported_count=int(t["appearance_vertex_h_supported"].sum()),
        appearance_lattice_h_supported_count=int(t["appearance_lattice_h_supported"].sum()),
        source_rgb_raster_coverage=source_manifest["raster_coverage"],
        source_rgb_is_hypothesis_addressed_not_intrinsic_albedo=True,
        graphics_source_observation_qualified=False,source_hidden_surface_qualified=False,
        pose_conditioned_visibility_qualified=False,virtual_runtime_view_count=8,
        virtual_runtime_views_are_original_observations=False,attachment_socket_authority=False,
        product_revision_minted=False)
    w["receipt_hash"]=content_sha256(w)
    return compiled,w,(source_blob,source_manifest,atlas,atlas_manifest)
