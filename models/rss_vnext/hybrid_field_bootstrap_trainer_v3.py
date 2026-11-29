"""Qualified same-H field optimizer stage, before any student extraction.

Field, premesh AXIS and native MIRA objectives may share one optimizer step.
Source geometry is an admitted native query domain, never scene input.
This is not the full generated-product joint trainer.
"""
from dataclasses import dataclass
import json
import math
import torch
from torch import Tensor
from .qualified_generated_scene_v1 import encode_qualified_generated_scene_v1
from .hybrid_surface_field_v3 import HybridSurfaceTeacherV3, hybrid_field_objective_v3
from .sparse_scope_field_training_v1 import SparseScopeFieldTeacherV1,sparse_scope_field_objective_v1
from .premesh_axis_training_v1 import (
    PreMeshAxisTeacherV1,premesh_axis_objective_v1,premesh_native_mira_objective_v1,
)
from .native_source_skin_field_v1 import SourceNativeR3SkinFieldTeacherV1
from .premesh_slr_training_v1 import NativeSLRSurfaceTeacherV1,native_slr_surface_objective_v1
from .training_optimizer_ownership_v1 import qualify_rss_vnext_optimizer_ownership_v1


@dataclass(frozen=True)
class HybridFieldBootstrapBatchV3:
    rgba:Tensor
    product_generated_rgba:Tensor
    product_generated_normals:Tensor
    product_generated_cameras:Tensor
    source_asset_sha256:str
    source_qualification_key:str
    product_source_binding_sha256:str
    product_canonical_checkpoint_sha256:str
    product_multiview_checkpoint_sha256:str
    product_generation_checkpoint_sha256:str
    product_conditioning_admission_key:str
    teacher:HybridSurfaceTeacherV3
    product_generation_abi:str="V2_SDXL_MVADAPTER"
    product_pose_program_sha256:str=""
    scoped_teacher:SparseScopeFieldTeacherV1 | None=None
    premesh_axis_teacher:PreMeshAxisTeacherV1 | None=None
    generated_skeleton_feedback:bool=False
    native_skin_teacher:SourceNativeR3SkinFieldTeacherV1 | None=None
    native_slr_teacher:NativeSLRSurfaceTeacherV1 | None=None


class HybridFieldBootstrapTrainerV3:
    """Real optimizer step with independent conditioning and field receipts."""
    def __init__(self,model,optimizer,*,manifest_sha256,generated_registry,field_registry,
                 clip_gradient_norm=1.,chunk_size=4096,scope_match_pair_budget=16777216):
        from .training_engine import architecture_digest,source_surface_tensor_sha256
        if (not model.cfg.hybrid_scoped_fields_v3
            or model.cfg.component_signed_field_enabled
            or model.cfg.constructed_total_views!=0
            or not generated_registry or not field_registry
            or not isinstance(manifest_sha256,str) or len(manifest_sha256)!=64
            or any(c not in "0123456789abcdef" for c in manifest_sha256)
            or not math.isfinite(clip_gradient_norm) or clip_gradient_norm<=0
            or type(chunk_size) is not int or not 1<=chunk_size<=65536
            or type(scope_match_pair_budget) is not int or scope_match_pair_budget<1):
            raise ValueError("HYBRID_BOOTSTRAP_CONFIG")
        self.model=model;self.optimizer=optimizer
        self.manifest_sha256=manifest_sha256
        self.generated_registry=json.loads(json.dumps({k:dict(v) for k,v in generated_registry.items()},allow_nan=False))
        self.field_registry=json.loads(json.dumps({k:dict(v) for k,v in field_registry.items()},allow_nan=False))
        self.ownership=qualify_rss_vnext_optimizer_ownership_v1(model,optimizer)
        self.architecture_sha256=architecture_digest(model.cfg)
        self.tensor_digest=source_surface_tensor_sha256
        self.clip_gradient_norm=clip_gradient_norm;self.chunk_size=chunk_size
        self.scope_match_pair_budget=scope_match_pair_budget
        self.global_step=0

    def step(self,batch:HybridFieldBootstrapBatchV3):
        from .training_engine import architecture_digest
        if (type(batch) is not HybridFieldBootstrapBatchV3
            or type(batch.teacher) is not HybridSurfaceTeacherV3
            or (batch.scoped_teacher is not None and type(batch.scoped_teacher) is not SparseScopeFieldTeacherV1)
            or (batch.premesh_axis_teacher is not None and type(batch.premesh_axis_teacher) is not PreMeshAxisTeacherV1)
            or (batch.native_skin_teacher is not None and (
                type(batch.native_skin_teacher) is not SourceNativeR3SkinFieldTeacherV1
                or batch.premesh_axis_teacher is None
                or batch.premesh_axis_teacher.skeleton_prefix_only
                or self.model.cfg.skin_decoder_mode!="POINT_QUERY_CROSS_ATTENTION"))
            or (batch.native_slr_teacher is not None and type(batch.native_slr_teacher) is not NativeSLRSurfaceTeacherV1)
            or type(batch.generated_skeleton_feedback) is not bool
            or (batch.generated_skeleton_feedback and (batch.scoped_teacher is None or batch.premesh_axis_teacher is None
                or batch.premesh_axis_teacher.skeleton_prefix_only))
            or not self.model.training or not torch.is_grad_enabled()
            or architecture_digest(self.model.cfg)!=self.architecture_sha256
            or qualify_rss_vnext_optimizer_ownership_v1(self.model,self.optimizer)!=self.ownership
            or not isinstance(batch.source_asset_sha256,str)
            or len(batch.source_asset_sha256)!=64
            or any(c not in "0123456789abcdef" for c in batch.source_asset_sha256)
            or not batch.source_qualification_key):
            raise ValueError("HYBRID_BOOTSTRAP_STEP_DOMAIN")
        self.optimizer.zero_grad(set_to_none=True)
        for p in self.model.parameters():
            if not p.requires_grad:p.grad=None
        state=encode_qualified_generated_scene_v1(
            model=self.model,batch=batch,manifest_sha256=self.manifest_sha256,
            registry=self.generated_registry,tensor_digest=self.tensor_digest)
        losses=hybrid_field_objective_v3(
            model=self.model,state=state,teacher=batch.teacher,registry=self.field_registry,
            source_asset_sha256=batch.source_asset_sha256,
            source_qualification_key=batch.source_qualification_key,
            manifest_sha256=self.manifest_sha256,
            source_binding_sha256=batch.product_source_binding_sha256,
            generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
            observed_rgba=batch.rgba,camera_features=None,tensor_digest=self.tensor_digest,
            chunk_size=self.chunk_size)
        scope_report=None
        native_skin_report=None
        articulation_memory=None
        if batch.scoped_teacher is not None or batch.premesh_axis_teacher is not None:
            articulation_memory,alignment=self.model.premesh_articulation_v1(state)
            if batch.premesh_axis_teacher is not None:
                axis_losses=premesh_axis_objective_v1(model=self.model,state=state,
                    memory=articulation_memory,alignment=alignment,teacher=batch.premesh_axis_teacher,
                    registry=self.field_registry,manifest_sha256=self.manifest_sha256,
                    source_asset_sha256=batch.source_asset_sha256,
                    source_qualification_key=batch.source_qualification_key,
                    source_binding_sha256=batch.product_source_binding_sha256,
                    generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
                    tensor_digest=self.tensor_digest)
                losses["total"]=losses["total"]+torch.stack(tuple(axis_losses.values())).sum()
                losses.update(axis_losses)
            base_axis_memory=articulation_memory
            generated_sequence=None
            if batch.generated_skeleton_feedback:
                articulation_memory,generated_sequence=self.model.premesh_generated_skeleton_context_v1(
                    base_axis_memory,alignment)
            if batch.native_skin_teacher is not None:
                native_loss,native_skin_report=premesh_native_mira_objective_v1(
                    model=self.model,state=state,memory=base_axis_memory,
                    axis_teacher=batch.premesh_axis_teacher,skin_teacher=batch.native_skin_teacher,
                    registry=self.field_registry,manifest_sha256=self.manifest_sha256,
                    source_asset_sha256=batch.source_asset_sha256,
                    source_qualification_key=batch.source_qualification_key,
                    native_probe_seed=self.global_step,generated_sequence=generated_sequence)
                losses["premesh_native_skin"]=native_loss
                losses["total"]=losses["total"]+native_loss
        if batch.scoped_teacher is not None:
            scoped,scope_report=sparse_scope_field_objective_v1(
                model=self.model,state=state,teacher=batch.scoped_teacher,
                registry=self.field_registry,manifest_sha256=self.manifest_sha256,
                source_asset_sha256=batch.source_asset_sha256,
                source_qualification_key=batch.source_qualification_key,
                source_binding_sha256=batch.product_source_binding_sha256,
                generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
                tensor_digest=self.tensor_digest,match_pair_budget=self.scope_match_pair_budget,
                articulation_memory=articulation_memory)
            losses["total"]=losses["total"]+torch.stack(tuple(scoped.values())).sum()
            losses.update(scoped)
        slr_report=None
        if batch.native_slr_teacher is not None:
            slr_loss,slr_report=native_slr_surface_objective_v1(
                model=self.model,state=state,teacher=batch.native_slr_teacher,registry=self.field_registry,
                manifest_sha256=self.manifest_sha256,source_asset_sha256=batch.source_asset_sha256,
                source_qualification_key=batch.source_qualification_key,source_binding_sha256=batch.product_source_binding_sha256,
                generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
                tensor_digest=self.tensor_digest,chunk_size=self.chunk_size)
            losses["native_slr"]=slr_loss
            losses["total"]=losses["total"]+slr_loss
        if not torch.isfinite(losses["total"]) or not losses["total"].requires_grad:
            raise RuntimeError("HYBRID_BOOTSTRAP_LOSS_NOT_LIVE")
        losses["total"].backward()
        required={"IRIS":self.model.iris,"GLOBAL_UDF":self.model.udf}
        if "closed_sdf" in losses:required["CLOSED_SDF"]=self.model.iris.field.field_head
        if "unsigned_complement_udf" in losses:required["COMPLEMENT"]=self.model.hybrid_fields_v3.complement
        if "scope_presence" in losses:required["SCOPE_PRESENCE"]=self.model.hybrid_fields_v3.presence
        if scope_report is not None:
            required["SCOPED_UDF"]=self.model.component_udf.distance
            required["SCOPE_CONTEXT_PROPOSAL"]=self.model.component_context_proposal
            required["PREMESH_AXIS_TO_FIELD"]=self.model.premesh_axis_to_field
            required["PREMESH_CONTROL_MEMORY"]=self.model.control_cross
            if "scoped_sdf" in losses:
                required["SCOPED_SDF"]=self.model.component_udf.signed_distance
        if "premesh_native_skin" in losses:
            required["MIRA_NATIVE"]=self.model.mira.spatial_decoder
            if self.model.mira.hierarchical_skin is not None:
                required["MIRA_NATIVE_HIERARCHY"]=self.model.mira.hierarchical_skin
        if "premesh_axis_program" in losses or "premesh_axis_skeleton_prefix" in losses:
            required["AXIS_PREMESH"]=self.model.axis
        if "premesh_body_alignment" in losses:required["AXIS_BODY_ALIGNMENT"]=self.model.humanoid_body_aligner
        if batch.generated_skeleton_feedback:required["PREMESH_JOINT_FEEDBACK"]=self.model.premesh_joint_to_axis
        if slr_report is not None:required["SLR_NATIVE"]=self.model.presentation_role_head
        for name,module in required.items():
            if not any(p.requires_grad and p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in module.parameters()):
                raise RuntimeError("HYBRID_BOOTSTRAP_GRADIENT_MISSING:"+name)
        norm=torch.nn.utils.clip_grad_norm_(
            (p for p in self.model.parameters() if p.requires_grad),
            self.clip_gradient_norm,error_if_nonfinite=True)
        self.optimizer.step()
        self.global_step+=1
        return {"step":self.global_step,"losses":{k:float(v.detach()) for k,v in losses.items()},
                "gradient_norm":float(norm),"gradient_owners":tuple(sorted(required)),
                "student_mesh_required":False,"product_training_admitted":False,
                "scoped_field_report":scope_report,
                "premesh_axis_supervised":batch.premesh_axis_teacher is not None,
                "premesh_axis_skeleton_prefix_only":(batch.premesh_axis_teacher is not None and batch.premesh_axis_teacher.skeleton_prefix_only),
                "native_skin_report":native_skin_report,
                "native_slr_report":slr_report,
                "generated_skeleton_feedback":batch.generated_skeleton_feedback}
