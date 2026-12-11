from __future__ import annotations

"""First-party S-LRM clean-room training driver with 1/6-view neural conditioning.

References: the CVPR 2025 multi-view reference §3.2, InstantNeRF/InstantMesh S-LRM.
Stage1/2: jointly render RGB, opacity and semantic posterior through the
SAME IRIS H(x). Stage3: separately extract pinned FlexiCubes surface from
the SAME scene and use PyTorch3D's compiled CUDA raster (CPU: BUSTED-owned
reference raster) for RGB, opacity, semantics, normals, depth and deformation.
Camera/teacher
render authority stays with independently admitted source-3D data. An
optional second observed image never becomes six 'source' observations.

Stage3 raster backend identity and device policy are checkpoint-pinned.
PyTorch3D's actual CUDA build, gradients and speed require a separate
qualification on the intended training GPU.

IMPORTANT: not a proof of pretrained InstantNeRF initialization, LoRA
stage policy, full multiview refinement or published-reference-level image quality.
"""

from dataclasses import dataclass,asdict
from hashlib import sha256
import json
from pathlib import Path
import os
import tempfile
from types import MappingProxyType
from typing import Callable,Mapping

import torch
from torch import Tensor,nn

from .realsas_scene_conditioning_v1 import (
    encode_realsas_conditioning_into_shared_H_v1,
    CANONICAL_REFERENCE,SIX_VIEW_PRIOR,ONE_MEASURED_SOURCE,
    NativeStageBConditioningBankV1,native_stage_b_to_shared_conditioning_v1,NATIVE_B_TO_H_POLICY,
)
from .realsas_joint_slrm_render_v1 import (
    STAGE_1,STAGE_2,STAGE_3,RealSaSJointTargetV1,
    render_realsas_joint_from_shared_scene_v1,realsas_joint_stage_loss_v1,RAY_CHUNK_POLICY_V1,
    qualify_joint_teacher_role_support_v1,TEACHER_ROLE_SUPPORT_POLICY_V1,
    JOINT_OPTICAL_DEPTH_POLICY_V1,NATIVE_NERF_RAY_POLICY_V1,
    qualify_native_nerf_ray_replay_v1,
)
from .realsas_flexicubes_mesh_render_v1 import (
    RASTER_ID as STAGE3_CPU_REFERENCE_ID,
    PYTORCH3D_RASTER_ID,
    stage3_default_raster_backend_v1,
    render_realsas_layered_flexicubes_mesh_v1,
)
from .unified_character_model import RSSvNextUnifiedCharacterModel
from .training_optimizer_ownership_v1 import qualify_rss_vnext_optimizer_ownership_v1
from .semantic_geometry_prior import (
    RSSvNextSemanticLayerSpec, reference_isolated_role_index_v1,
    REFERENCE_ISOLATED_ROLE_HALO_POLICY_V1,
)
from .flexicubes_surface_evidence import SIGNED_HOLE_POLICY_V1, signed_surface_hole_regularizer_v1
from .realsas_observed_source_ray_tether_v1 import (
    CAMERA_ABI as ORIGINAL_RAY_CAMERA_ABI,
    RSSvNextOriginalObservedRayBatchV1,
    construct_original_observed_ray_samples_v1,
    original_observed_source_photometric_loss_v1,
)


def _sha(v: object) -> bool:
    return type(v) is str and len(v)==64 and all(x in "0123456789abcdef" for x in v)


def _digest(t: Tensor) -> str:
    if type(t) is not Tensor and not isinstance(t,Tensor):
        raise ValueError("RSS_VNEXT_REALSAS_SLRM_TENSOR_RECEIPT_REQUIRED")
    cpu=t.detach().contiguous().cpu()
    metadata=json.dumps({"dtype":str(cpu.dtype),"shape":list(cpu.shape)},
        sort_keys=True,separators=(",",":")).encode()
    return sha256(metadata+b"\0"+cpu.numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class RealSaSSLRMBatchV1:
    conditioning_rgba: Tensor
    conditioning_cameras: Tensor
    conditioning_authority: str
    source_binding_sha256: str
    original_observed_view_count: int
    generating_checkpoint_sha256: str | None
    ray_xyz: Tensor             # [B,R,S,3] qualified camera ray sampling policy
    ray_deltas: Tensor          # [B,R,S]
    ray_depths: Tensor          # [B,R,S]
    ray_directions: Tensor      # [B,R,3]
    keep_roles: Tensor          # [B,R,K]
    source_3d_render_target: RealSaSJointTargetV1
    admitted_3d_render_key: str
    # Actual original user/source images condition H(x) WITHOUT calibrated
    # cameras. This is independent of the optional camera-qualified ray teacher.
    original_source_rgba: Tensor | None = None
    stage3_flexicubes_extractor: object | None = None
    stage3_high_resolution_training: bool = False
    stage3_semantic_layer: object | None = None
    stage3_camera_features: Tensor | None = None
    stage3_hw: tuple[int,int] | None = None
    stage3_target_normal: Tensor | None = None
    stage3_target_depth: Tensor | None = None
    stage3_normal_mask: Tensor | None = None
    stage3_depth_mask: Tensor | None = None
    conditioning_normals: Tensor | None = None  # learned 6-view normal conditioning
    # Optional original pixels: source camera geometry must be independently
    # qualified. The six constructed views are NEVER their replacement.
    source_observed_rays: RSSvNextOriginalObservedRayBatchV1 | None = None
    source_observed_admission_key: str = ""
    # Explicit native full-raster image layout for NeRF LPIPS; row-major per view.
    # Mandatory on NeRF stages when LPIPS is active; Stage3 already pins its raster.
    lpips_image_hw: tuple[int,int] | None = None
    native_stage_b_bank: NativeStageBConditioningBankV1 | None = None
    # Independent source render camera(s), NOT generated B conditioning rows.
    native_nerf_render_cameras: Tensor | None = None
    native_render_level: int = 0
    native_render_plan_sha256: str | None = None
    native_render_selection_sha256: str | None = None
    native_membership_points: object | None = None


@dataclass(frozen=True)
class RealSaSSLRMTrainingLossWeightsV1:
    rgb: float=1.
    alpha: float=1.
    semantic: float=1.
    lpips: float=2.
    mesh_normal: float=.2
    mesh_depth: float=.5
    flexicubes_deformation: float=.5
    observed_source_rgb: float=0.
    observed_source_alpha: float=0.
    flexicubes_weight_l2: float=.1
    signed_hole: float=1.e-4

    def validate(self) -> None:
        import math
        for value in asdict(self).values():
            if type(value) not in (float,int) or not math.isfinite(value) or value<0:
                raise ValueError("RSS_VNEXT_REALSAS_SLRM_LOSS_WEIGHT_DOMAIN")
        if sum(asdict(self).values()) <= 0:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_NO_ACTIVE_LOSS")


REALSAS_SIX_VIEW_TRAINING_PROFILE="REALSAS_2025_SIX_PREDICTED_RGB_SLRM_BASELINE"
RESEARCH_ONE_VIEW_TRAINING_PROFILE="BUSTED_DIRECT_SINGLE_VIEW_SLRM_ABLATION_NOT_REALSAS"
V8_SHARED_H_PROFILE="BUSTED_V8_SHARED_H_NESTED_MEMBERSHIP_RGB_ALPHA_SLR_V2"
_GENERATED_PROFILES=(REALSAS_SIX_VIEW_TRAINING_PROFILE,V8_SHARED_H_PROFILE)


class RealSaSSLRMTrainerV1:
    """Actual optimizer step, stages 1/2 with 1/6 source-conditioned H(x).

    The caller's independently attested 3D render registry is required for
    each minibatch. It binds original source, generated input, cameras,
    camera rays, peeled role mask, RGB, alpha and semantic GT.
    """
    schema="RealSaS.RSSvNext.RealSaSSLRMTrainer.v6"

    def __init__(
        self, model: RSSvNextUnifiedCharacterModel, optimizer: torch.optim.Optimizer,
        *, dataset_manifest_sha256: str,
        trusted_source_3d_render_registry: Mapping[str,Mapping[str,object]],
        trusted_original_observed_ray_registry: Mapping[str,Mapping[str,object]] | None = None,
        lpips_loss_fn: Callable[[Tensor,Tensor],Tensor] | None = None,
        weights: RealSaSSLRMTrainingLossWeightsV1 = RealSaSSLRMTrainingLossWeightsV1(),
        clip_gradient_norm: float=1.,
        input_profile: str=REALSAS_SIX_VIEW_TRAINING_PROFILE,
        required_gradient_prefixes: tuple[str, ...] = (),
        semantic_class_weights: tuple[float,...] | None = None,
        native_membership_point_weight: float=0.,
    ) -> None:
        weights.validate()
        if input_profile not in (
            *_GENERATED_PROFILES,RESEARCH_ONE_VIEW_TRAINING_PROFILE,
        ):
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_TRAINING_PROFILE_INVALID")
        if not _sha(dataset_manifest_sha256) or not isinstance(model,RSSvNextUnifiedCharacterModel):
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_TRAINER_CONFIG")
        if clip_gradient_norm<=0:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_GRAD_CLIP_INVALID")
        if (
            type(required_gradient_prefixes) is not tuple
            or len(set(required_gradient_prefixes)) != len(required_gradient_prefixes)
            or any(type(p) is not str or not p.endswith(".")
                   for p in required_gradient_prefixes)
        ):
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_REQUIRED_GRADIENT_POLICY_INVALID")
        self.required_gradient_prefixes = required_gradient_prefixes
        v8=input_profile==V8_SHARED_H_PROFILE
        if v8:
            from .busted_humanoid_taxonomy_v2 import SLR_ROLES_V8,SURFACE_ROLE_SCHEMA_V8
            if (model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
                or model.cfg.semantic_role_schema_id!=SURFACE_ROLE_SCHEMA_V8
                or model.cfg.semantic_role_names!=SLR_ROLES_V8
                or weights.observed_source_rgb or weights.observed_source_alpha
                or min(weights.rgb,weights.alpha,weights.semantic)<=0
                or not {"iris.","normal_condition_proj.","graphics.","presentation_role_head."}<=set(required_gradient_prefixes)):
                raise ValueError("RSS_VNEXT_V8_H_PROFILE_DOMAIN")
        import math
        if (type(native_membership_point_weight) not in (float,int)
            or not math.isfinite(native_membership_point_weight) or native_membership_point_weight<0
            or (native_membership_point_weight>0 and not v8)):
            raise ValueError("V8_MEMBERSHIP_POINT_WEIGHT_DOMAIN")
        self.native_membership_point_weight=float(native_membership_point_weight)
        self.model=model;self.optimizer=optimizer;self.weights=weights
        # The published class weights attach to role semantics, never to
        # coincidentally equal cardinality of the broad product taxonomy.
        from .semantic_geometry_prior import realsas_style_generic_schema
        roles=model.cfg.semantic_role_schema().roles
        if semantic_class_weights is None and model.cfg.semantic_role_schema()==realsas_style_generic_schema():
            semantic_class_weights=(1.255,1.758,.913,.650)
        if semantic_class_weights is not None:
            import math
            if (type(semantic_class_weights) is not tuple or len(semantic_class_weights)!=len(roles)
                or any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in semantic_class_weights)):
                raise ValueError("RSS_VNEXT_SLRM_SEMANTIC_CLASS_WEIGHTS")
        self.semantic_class_weights=semantic_class_weights
        # Same architecture identity as the structural trainer. An S-LRM
        # checkpoint with the same tensor SHAPES but different semantics may
        # not be silently resumed.
        from .training_engine import architecture_digest
        self.architecture_id=model.architecture_id
        self.architecture_sha256=architecture_digest(model.cfg)
        self.optimizer_ownership=qualify_rss_vnext_optimizer_ownership_v1(
            self.model,self.optimizer,
        )
        self.input_profile=input_profile
        self.stage3_raster_device_type=next(model.parameters()).device.type
        if self.stage3_raster_device_type not in ("cpu","cuda"):
            raise ValueError("RSS_VNEXT_SLRM_STAGE3_RASTER_DEVICE_UNSUPPORTED")
        backend=stage3_default_raster_backend_v1(
            torch.device(self.stage3_raster_device_type),
        )
        self.stage3_raster_backend_id=(
            PYTORCH3D_RASTER_ID if self.stage3_raster_device_type=="cuda"
            else STAGE3_CPU_REFERENCE_ID
        )
        if backend is None:
            raise ValueError("RSS_VNEXT_SLRM_STAGE3_RASTER_BACKEND_UNAVAILABLE")
        self.lpips_loss_fn=lpips_loss_fn
        if weights.lpips>0 and lpips_loss_fn is None:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_LPIPS_REQUIRED_NOT_MSE_SURROGATE")
        self.manifest_sha256=dataset_manifest_sha256
        snapshot={str(key):dict(value) for key,value in trusted_source_3d_render_registry.items()}
        if not snapshot:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_SOURCE_RENDER_REGISTRY_REQUIRED")
        self.trusted_source_3d_render_registry=MappingProxyType({
            k:MappingProxyType(v) for k,v in snapshot.items()
        })
        self.registry_sha256=sha256(json.dumps(
            snapshot,sort_keys=True,separators=(",",":"),allow_nan=False,
        ).encode()).hexdigest()
        original_snapshot={
            str(key):dict(value)
            for key,value in (trusted_original_observed_ray_registry or {}).items()
        }
        self.trusted_original_observed_ray_registry=MappingProxyType({
            k:MappingProxyType(v) for k,v in original_snapshot.items()
        })
        self.original_observed_ray_registry_sha256=sha256(json.dumps(
            original_snapshot,sort_keys=True,separators=(",",":"),allow_nan=False,
        ).encode()).hexdigest()
        if (
            (weights.observed_source_rgb>0 or weights.observed_source_alpha>0)
            and not original_snapshot
        ):
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_ORIGINAL_SOURCE_REGISTRY_REQUIRED")
        self.policy_sha256=sha256(json.dumps(
            {"weights":asdict(weights),"input_profile":input_profile,
             **({"native_membership_point_weight":self.native_membership_point_weight,
                 "native_membership_point_policy":"NATIVE_REFERENCE_FACE_CENTROID_INTERVAL_AREA_V8_1"} if v8 else {}),
             "semantic_class_weights":self.semantic_class_weights,
             "required_gradient_prefixes":list(required_gradient_prefixes),
             "stage3_raster_backend":self.stage3_raster_backend_id,
             "stage3_device":self.stage3_raster_device_type,
             "lpips_raster_contract":"QUALIFIED_ROW_MAJOR_PER_VIEW_V1",
             "ray_execution_policy":RAY_CHUNK_POLICY_V1,
             "teacher_role_support_policy":TEACHER_ROLE_SUPPORT_POLICY_V1,
             "joint_optical_depth_policy":JOINT_OPTICAL_DEPTH_POLICY_V1,
             "native_nerf_ray_policy":NATIVE_NERF_RAY_POLICY_V1,
             "extraction_lattice_policy":model.cfg.iris.extraction_lattice_policy,
             "signed_hole_policy":SIGNED_HOLE_POLICY_V1,
             "reference_isolated_role_policy":REFERENCE_ISOLATED_ROLE_HALO_POLICY_V1,
             "source_memory_contract":"EXACT_OBSERVATION_COUNT_CAMERA_FREE_V1"},
            sort_keys=True,separators=(",",":"),
        ).encode()).hexdigest()
        self.clip_gradient_norm=clip_gradient_norm
        self.global_step=0

    def _signed_hole_grid_cells(self,batch:RealSaSSLRMBatchV1) -> tuple[int,int,int]:
        cfg=self.model.cfg.iris
        return (tuple(cfg.extraction_refinement_resolution) if batch.stage3_high_resolution_training
                else (cfg.extraction_training_resolution,)*3)

    def _verify_receipt(self,batch:RealSaSSLRMBatchV1,*,evaluation_only=False) -> Tensor | None:
        if type(evaluation_only) is not bool or (evaluation_only and (
                self.input_profile!=V8_SHARED_H_PROFILE or torch.is_grad_enabled() or self.model.training)):
            raise ValueError("FACTORY_H_HELDOUT_RECEIPT_DOMAIN")
        t=batch.source_3d_render_target
        # Published CVPR 2025 baseline: ONE input -> canonicalization ->
        # SIX generated orthographic RGBs -> S-LRM. Direct one-view
        # S-LRM is BUSTED-specific ablation, never advertised as baseline.
        input_views=batch.conditioning_rgba.shape[1] if batch.conditioning_rgba.ndim==5 else -1
        if (
            (self.input_profile in _GENERATED_PROFILES and (
                input_views!=6 or batch.conditioning_authority!=SIX_VIEW_PRIOR
            )) or
            (self.input_profile==RESEARCH_ONE_VIEW_TRAINING_PROFILE and (
                input_views!=1 or batch.conditioning_authority not in (
                    CANONICAL_REFERENCE,ONE_MEASURED_SOURCE,
                )
            ))
        ):
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_SIX_VIEW_BASELINE_VS_ONE_VIEW_ABLATION")
        # Independently admitted 3D renders are supervision; ORIGINAL
        # images are camera-free conditioning, and never require a 3D ray
        # calibration receipt. This separation is required for product input.
        original_rgba = batch.original_source_rgba
        generated_source = self.input_profile in _GENERATED_PROFILES
        if generated_source:
            if (
                not isinstance(original_rgba, Tensor)
                or original_rgba.ndim != 5
                or original_rgba.shape[0] != batch.conditioning_rgba.shape[0]
                or batch.original_observed_view_count not in (1,2)
                or original_rgba.shape[1:3] != (batch.original_observed_view_count, 4)
                or original_rgba.dtype != batch.conditioning_rgba.dtype
                or original_rgba.device != batch.conditioning_rgba.device
                or min(original_rgba.shape[-2:]) < 8
                or max(original_rgba.shape[-2:]) > 2048
                or not bool(torch.isfinite(original_rgba).all())
                or bool(((original_rgba < 0) | (original_rgba > 1)).any())
            ):
                raise ValueError("RSS_VNEXT_SLRM_CAMERA_FREE_SOURCE_PIXELS_REQUIRED")
        elif original_rgba is not None:
            raise ValueError("RSS_VNEXT_SLRM_ORIGINAL_PIXEL_PROFILE_DRIFT")
        if batch.original_observed_view_count == 2 and not generated_source:
            raise ValueError("RSS_VNEXT_SLRM_TWO_ORIGINALS_REQUIRE_SIX_VIEW_PROFILE")
        # Six generated RGB views without their normal-map partner are not
        # the joint RGB+normal construction prescribed for this product
        # profile. Omitting normals silently leaves normal_condition_proj
        # without the input it was designed to learn. The direct one-view
        # research profile has no generated normal teacher.
        normals=batch.conditioning_normals
        if self.input_profile in _GENERATED_PROFILES:
            if (
                not isinstance(normals,Tensor)
                or normals.shape!=(
                    batch.conditioning_rgba.shape[0],6,3,
                    *batch.conditioning_rgba.shape[-2:],
                )
                or normals.dtype!=batch.conditioning_rgba.dtype
                or normals.device!=batch.conditioning_rgba.device
                or not bool(torch.isfinite(normals).all())
                or bool(((normals < -1.0001) | (normals > 1.0001)).any())
            ):
                raise ValueError("RSS_VNEXT_REALSAS_SLRM_SIX_VIEW_NORMAL_CONDITION_REQUIRED")
        elif normals is not None:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_ONE_VIEW_NORMAL_CONDITION_FORBIDDEN")
        if type(t) is not RealSaSJointTargetV1 or not batch.admitted_3d_render_key:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_SOURCE_TARGET_REQUIRED")
        if t.stage not in (STAGE_1,STAGE_2,STAGE_3):
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_UNKNOWN_STAGE")
        if self.input_profile==V8_SHARED_H_PROFILE:
            # Membership is not physical SLR. A peeled teacher cannot
            # supervise the old role-extinction operator by ordinal reuse.
            level=batch.native_render_level
            if (type(level) is not int or not 0<=level<=2
                or t.stage!=(STAGE_1 if level==0 else STAGE_2)
                or not _sha(batch.native_render_plan_sha256)
                or not _sha(batch.native_render_selection_sha256)
                or batch.original_observed_view_count!=1
                or type(batch.native_stage_b_bank) is not NativeStageBConditioningBankV1
                or not bool(batch.keep_roles.all())
                or any(x.requires_grad for x in (batch.conditioning_rgba,batch.conditioning_normals,
                    batch.conditioning_cameras,original_rgba,batch.ray_xyz,batch.ray_deltas,batch.ray_depths,
                    t.rgb_white,t.alpha))):
                raise ValueError("RSS_VNEXT_V8_H_MEMBERSHIP_REQUIRED")
        elif (batch.native_render_level!=0 or batch.native_render_plan_sha256 is not None
              or batch.native_render_selection_sha256 is not None):
            raise ValueError("RSS_VNEXT_V8_H_FOREIGN_MEMBERSHIP")
        # SkinTokens/AniGen-style curriculum: the same trainable H(x) may
        # enter independent stages. Do not require ray RGB/semantic losses
        # during a source-qualified PyTorch3D mesh-only refinement stage.
        ray_objectives=(
            self.weights.rgb+self.weights.alpha
            +self.weights.semantic+self.weights.lpips
            +self.weights.observed_source_rgb+self.weights.observed_source_alpha
        )
        mesh_objectives=(
            self.weights.mesh_normal+self.weights.mesh_depth
        )
        if t.stage in (STAGE_1,STAGE_2) and ray_objectives<=0:
            raise ValueError("RSS_VNEXT_SLRM_RAY_STAGE_SUPERVISION_REQUIRED")
        if t.stage==STAGE_3 and ray_objectives+mesh_objectives<=0:
            raise ValueError("RSS_VNEXT_SLRM_MESH_STAGE_SUPERVISION_REQUIRED")
        inputs={
            "admission_status":"QUALIFIED_SOURCE_3D_RENDER_MULTILAYER",
            "slrm_training_input_profile":self.input_profile,
            "dataset_manifest_sha256":self.manifest_sha256,
            "original_source_binding_sha256":batch.source_binding_sha256,
            "original_observed_view_count":batch.original_observed_view_count,
            **({"original_source_rgba_sha256":_digest(original_rgba)}
               if generated_source else {}),
            "conditioning_authority":batch.conditioning_authority,
            "conditioning_checkpoint_sha256":batch.generating_checkpoint_sha256,
            "conditioning_rgba_sha256":_digest(batch.conditioning_rgba),
            # The normal map is a live component of the SAME H(x) encoder.
            # Its bytes must be receipt-bound just like RGB and cameras,
            # otherwise source teacher records would survive conditioning
            # changes and wrongly claim a stationary shared scene.
            "conditioning_normals_sha256":(
                _digest(normals) if normals is not None else None
            ),
            "conditioning_cameras_sha256":_digest(batch.conditioning_cameras),
            "ray_xyz_sha256":_digest(batch.ray_xyz),
            "ray_deltas_sha256":_digest(batch.ray_deltas),
            "ray_depths_sha256":_digest(batch.ray_depths),
            "ray_directions_sha256":_digest(batch.ray_directions),
            "keep_roles_sha256":_digest(batch.keep_roles),
            "target_rgb_sha256":_digest(t.rgb_white),
            "target_alpha_sha256":_digest(t.alpha),
            "target_role_sha256":_digest(t.role_indices),
            "target_rgb_mask_sha256":_digest(t.qualified_rgb_mask),
            "target_alpha_mask_sha256":_digest(t.qualified_mask_mask),
            "target_role_mask_sha256":_digest(t.qualified_role_mask),
            "training_stage":t.stage,
            "semantic_layer_name":t.layer_name,
            "source_3d_truth_binding_sha256":t.source_3d_truth_binding_sha256,
            "generated_2d_as_3d_teacher":False,
            "source_rights_independently_admitted":True,
            "role_visibility_from_source_3d":True,
        }
        if self.input_profile==V8_SHARED_H_PROFILE:
            inputs.update(split="VAL" if evaluation_only else "TRAIN",native_render_level=batch.native_render_level,
                native_render_plan_sha256=batch.native_render_plan_sha256,
                native_render_selection_sha256=batch.native_render_selection_sha256,
                native_render_selection_independently_reviewed=True,
                semantic_role_schema_id=self.model.cfg.semantic_role_schema_id,
                semantic_role_names=list(self.model.cfg.semantic_role_names),
                render_membership_is_not_slr=True,
                source_3d_render_is_full_native_actor=batch.native_render_level==0)
        if self.weights.lpips>0 and t.stage!=STAGE_3 and batch.lpips_image_hw is None:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_EXPLICIT_LPIPS_IMAGE_LAYOUT_REQUIRED")
        if batch.lpips_image_hw is not None:
            hw=batch.lpips_image_hw
            if (type(hw) is not tuple or len(hw)!=2
                or any(type(x) is not int or x<1 for x in hw)
                or t.rgb_white.shape[1]%(hw[0]*hw[1])
                or (t.stage==STAGE_3 and hw!=batch.stage3_hw)):
                raise ValueError("RSS_VNEXT_REALSAS_SLRM_LPIPS_IMAGE_LAYOUT")
            inputs["lpips_image_hw"]=list(hw)
            inputs["lpips_image_layout"]="VIEW_MAJOR_ROW_MAJOR_V1"
        if batch.native_stage_b_bank is not None:
            bank=batch.native_stage_b_bank
            if not generated_source or batch.original_observed_view_count!=1:
                raise ValueError("RSS_VNEXT_NATIVE_B_H_SOURCE_PROFILE_DRIFT")
            expected=native_stage_b_to_shared_conditioning_v1(bank)
            actual=(batch.conditioning_rgba,batch.conditioning_cameras,batch.conditioning_normals)
            if any(not isinstance(a,Tensor) or a.dtype!=v.dtype or a.device!=v.device
                   or not torch.equal(a,v) for a,v in zip(actual,expected)):
                raise ValueError("RSS_VNEXT_NATIVE_B_H_REPLAY_DRIFT")
            inputs.update({
                "native_stage_b_to_h_policy":NATIVE_B_TO_H_POLICY,
                "native_stage_b_level":0,
                "native_stage_b_rgb_sha256":_digest(bank.rgb),
                "native_stage_b_normal_rgb_sha256":_digest(bank.normal_rgb),
                "native_stage_b_virtual_cameras_sha256":_digest(bank.virtual_cameras),
                "native_stage_b_camera_frame_evidence_sha256":bank.camera_frame_evidence_sha256,
                "native_stage_b_camera_frame_independently_qualified":True,
                "native_stage_b_alpha_is_transport_only":True,
                "native_stage_b_normal_rgb_is_geometric_teacher":False,
            })
            from .realsas_camera_basis_policy_v1 import LEGACY_CAMERA_BASIS_V1
            if bank.camera_basis_policy!=LEGACY_CAMERA_BASIS_V1:
                inputs["native_stage_b_camera_basis_policy"]=bank.camera_basis_policy
        native_nerf=(batch.native_stage_b_bank is not None and t.stage in (STAGE_1,STAGE_2))
        if native_nerf:
            if not isinstance(batch.native_nerf_render_cameras,Tensor) or batch.lpips_image_hw is None:
                raise ValueError("RSS_VNEXT_NATIVE_NERF_SOURCE_RASTER_CAMERA_REQUIRED")
            inputs.update({
                "native_nerf_render_camera_sha256":_digest(batch.native_nerf_render_cameras),
                "native_nerf_render_hw":list(batch.lpips_image_hw),
                "native_nerf_ray_policy":NATIVE_NERF_RAY_POLICY_V1,
                "native_nerf_camera_frame_independently_qualified":True,
            })
        elif batch.native_nerf_render_cameras is not None:
            raise ValueError("RSS_VNEXT_NATIVE_NERF_CAMERA_ON_NON_NATIVE_RAY_STAGE")
        if t.stage==STAGE_3:
            stage3=(
                batch.stage3_flexicubes_extractor,batch.stage3_semantic_layer,
                batch.stage3_camera_features,batch.stage3_hw,
                batch.stage3_target_normal,batch.stage3_target_depth,
                batch.stage3_normal_mask,batch.stage3_depth_mask,
            )
            if any(x is None for x in stage3):
                raise ValueError("RSS_VNEXT_REALSAS_SLRM_STAGE3_MESH_RENDER_REQUIRED")
            layer=batch.stage3_semantic_layer
            if getattr(layer,"name",None)!=t.layer_name:
                raise ValueError("RSS_VNEXT_REALSAS_SLRM_STAGE3_SEMANTIC_LAYER_DRIFT")
            schema=self.model.cfg.semantic_role_schema()
            if not hasattr(layer,"validate") or not hasattr(layer,"keep_roles"):
                raise ValueError("RSS_VNEXT_REALSAS_SLRM_STAGE3_ROLE_LAYER_CONTRACT")
            layer.validate(schema)
            expected_keep=torch.tensor(
                [role in layer.keep_roles for role in schema.roles],
                device=batch.keep_roles.device,dtype=torch.bool,
            )[None,None,:].expand_as(batch.keep_roles)
            if not torch.equal(batch.keep_roles,expected_keep):
                raise ValueError("RSS_VNEXT_REALSAS_SLRM_STAGE3_RENDER_ROLE_PEEL_MISMATCH")
            camera=batch.stage3_camera_features
            normal=batch.stage3_target_normal
            depth=batch.stage3_target_depth
            nmask=batch.stage3_normal_mask
            dmask=batch.stage3_depth_mask
            hw=batch.stage3_hw
            if (
                type(hw) is not tuple or len(hw)!=2
                or any(type(x) is not int or x<8 or x>1024 for x in hw)
                or not isinstance(camera,Tensor) or camera.ndim!=3
                or camera.shape[0]!=1 or camera.shape[1] not in (1,6)
                or camera.shape[2]!=13
                or hw[0]*hw[1]*camera.shape[1]!=t.rgb_white.shape[1]
                or normal.shape!=(*t.rgb_white.shape[:2],3)
                or depth.shape!=(*t.rgb_white.shape[:2],1)
                or nmask.shape!=t.alpha.shape[:2]
                or dmask.shape!=t.alpha.shape[:2]
                or nmask.dtype!=torch.bool or dmask.dtype!=torch.bool
                or not bool(nmask.any()) or not bool(dmask.any())
                or not all(bool(torch.isfinite(x).all()) for x in (camera,normal,depth))
                or not bool((camera[:,:,12]>0).all())
                or not bool((t.alpha[...,0][nmask]>0).all())
                or not bool((t.alpha[...,0][dmask]>0).all())
                or not bool((depth[...,0][dmask]>=0).all())
            ):
                raise ValueError("RSS_VNEXT_REALSAS_SLRM_STAGE3_SOURCE_RENDER_DOMAIN")
            # Stage3 target normal/depth must have been independently
            # source-rendered IN THE SAME WORLD/CAMERA convention as mesh.
            inputs.update({
                "independently_qualified_closed_signed_source":True,
                "stage3_source_camera_sha256":_digest(camera),
                "stage3_normal_target_sha256":_digest(normal),
                "stage3_depth_target_sha256":_digest(depth),
                "stage3_normal_mask_sha256":_digest(nmask),
                "stage3_depth_mask_sha256":_digest(dmask),
                "stage3_render_height":hw[0],"stage3_render_width":hw[1],
                "stage3_world_normal_convention":"SOURCE_GEOMETRIC_NORMAL_WORLD_XYZ",
                "stage3_metric_depth_convention":"SOURCE_CAMERA_FORWARD_FIRST_HIT_WORLD_UNITS",
                "stage3_visibility_convention":"SOURCE_3D_ZBUFFER_VISIBLE_ONLY",
                "stage3_semantic_role_schema_id":self.model.cfg.semantic_role_schema_id,
                "stage3_layer_keep_roles":list(layer.keep_roles),
            })
            if reference_isolated_role_index_v1(schema,layer) is not None:
                inputs["stage3_isolated_role_policy"]=REFERENCE_ISOLATED_ROLE_HALO_POLICY_V1
        elif any(x is not None for x in (
            batch.stage3_flexicubes_extractor,batch.stage3_semantic_layer,
            batch.stage3_camera_features,batch.stage3_hw,
            batch.stage3_target_normal,batch.stage3_target_depth,
            batch.stage3_normal_mask,batch.stage3_depth_mask,
        )):
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_MESH_TEACHER_ON_NERF_STAGE")
        if batch.native_membership_points is not None:
            from .native_render_membership_v8 import MembershipPointTargetsV8
            points=batch.native_membership_points
            if (self.input_profile!=V8_SHARED_H_PROFILE or self.native_membership_point_weight<=0
                or batch.native_render_level!=0 or type(points) is not MembershipPointTargetsV8
                or points.render_plan_sha256!=batch.native_render_plan_sha256):
                raise ValueError("V8_MEMBERSHIP_POINT_FOREIGN_TARGET")
            point_fields=points.receipt_fields()
            if point_fields["reviewed_area_fraction"]<=0:
                raise ValueError("V8_MEMBERSHIP_POINT_NO_SUPPORTED_AREA")
            inputs.update(native_membership_points=point_fields,
                native_membership_point_frame_independently_reviewed=True,
                native_membership_point_source_is_loss_only=True,
                canonical_pose_program_sha256=points.reference_program_sha256)
        receipt=self.trusted_source_3d_render_registry.get(batch.admitted_3d_render_key)
        if receipt is not None and (("native_membership_points" in receipt)!=(batch.native_membership_points is not None)):
            raise ValueError("V8_MEMBERSHIP_POINT_PRESENCE_DRIFT")
        if receipt is None or any(receipt.get(key)!=value for key,value in inputs.items()):
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_RENDER_RECEIPT_DRIFT")
        native_hits=None
        if native_nerf:
            if not _sha(receipt.get("native_nerf_camera_frame_evidence_sha256")):
                raise ValueError("RSS_VNEXT_NATIVE_NERF_CAMERA_FRAME_RECEIPT_REQUIRED")
            native_hits=qualify_native_nerf_ray_replay_v1(
                cameras=batch.native_nerf_render_cameras,image_hw=batch.lpips_image_hw,
                sample_xyz=batch.ray_xyz,ray_delta=batch.ray_deltas,
                ray_depth=batch.ray_depths,ray_direction=batch.ray_directions)
            if (t.alpha.shape!=(*native_hits.shape,1)
                or t.qualified_mask_mask.shape!=native_hits.shape
                or t.qualified_role_mask.shape!=native_hits.shape
                or bool(((~native_hits)&((t.qualified_mask_mask&(t.alpha[...,0]>0))|t.qualified_role_mask)).any())):
                raise ValueError("RSS_VNEXT_NATIVE_NERF_SOURCE_FOREGROUND_OUTSIDE_CUBE")
            if not torch.equal(batch.keep_roles,batch.keep_roles[:,:1].expand_as(batch.keep_roles)):
                raise ValueError("RSS_VNEXT_NATIVE_NERF_SOURCE_LAYER_ROLE_DRIFT")
        if t.stage==STAGE_3 and self.weights.signed_hole>0:
            # Admission applies to the EXACT peeled role set in the signed
            # render receipt, not a generic whole-actor watertight claim.
            if (receipt.get("stage3_signed_hole_policy")!=SIGNED_HOLE_POLICY_V1
                or receipt.get("stage3_signed_hole_role_set_independently_qualified") is not True
                or not _sha(receipt.get("stage3_signed_hole_source_evidence_sha256"))
                or receipt.get("stage3_signed_hole_grid_cells")!=list(self._signed_hole_grid_cells(batch))):
                raise ValueError("RSS_VNEXT_SLRM_SIGNED_HOLE_RECEIPT_HOLD")
        if t.stage==STAGE_1 and not bool(batch.keep_roles.all()):
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_STAGE1_MUST_KEEP_ALL_ROLES")
        if t.stage==STAGE_2 and bool(batch.keep_roles.all()) and self.input_profile!=V8_SHARED_H_PROFILE:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_PEELED_STAGE_MUST_REMOVE_OUTER_ROLE")
        # Stage3 ray payload is provenance, not the raster pixel layout.
        # Expand its already-qualified layer role set on actual raster pixels.
        if t.stage == STAGE_3:
            raster_keep = expected_keep[:, :1, :].expand(-1, t.role_indices.shape[1], -1)
            qualify_joint_teacher_role_support_v1(t, raster_keep)
        else:
            qualify_joint_teacher_role_support_v1(t, batch.keep_roles)
        # Samples have no source 3D mesh at inference. Teacher arrays are
        # compared with independently verified bytes; *only* this step reads
        # privileged rendering target data.
        if t.generated_completion_used_as_truth:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_GENERATED_TEACHER_FORBIDDEN")
        source=batch.source_observed_rays
        # A calibrated source-ray teacher may exist as an ADDITIONAL loss.
        # Its original pixels must match the camera-free source tokens byte
        # for byte, never a different pair with a valid camera receipt.
        if generated_source and source is not None and not torch.equal(
            original_rgba.detach(), source.original_linear_rgba.detach(),
        ):
            raise ValueError("RSS_VNEXT_SLRM_SOURCE_PIXEL_IDENTITY_DRIFT")
        key=batch.source_observed_admission_key
        source_enabled=(
            self.weights.observed_source_rgb>0 or
            self.weights.observed_source_alpha>0
        )
        if (source is not None or key) and not source_enabled:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_ORIGINAL_SOURCE_LOSS_NOT_ENABLED")
        if source_enabled:
            if (
                type(source) is not RSSvNextOriginalObservedRayBatchV1
                or not key
                or self.input_profile not in _GENERATED_PROFILES
                or batch.original_observed_view_count != 2
                or t.stage not in (STAGE_1,STAGE_2,STAGE_3)
            ):
                raise ValueError("RSS_VNEXT_REALSAS_SLRM_ORIGINAL_SOURCE_CALIBRATED_PAIR_REQUIRED")
            r=self.trusted_original_observed_ray_registry.get(key)
            fields={
                "admission_status":"QUALIFIED_NATIVE_TWO_SOURCE_CAMERA_PHOTOMETRY",
                "dataset_manifest_sha256":self.manifest_sha256,
                "original_source_binding_sha256":batch.source_binding_sha256,
                "original_observed_view_count":2,
                "original_linear_rgba_sha256":_digest(source.original_linear_rgba),
                "original_camera_13d_sha256":_digest(source.original_camera_13d),
                "source_pixel_indices_sha256":_digest(source.source_pixel_indices),
                "ray_depth_sha256":_digest(source.ray_depth),
                "ray_delta_sha256":_digest(source.ray_delta),
                "source_rgb_mask_sha256":_digest(source.qualified_rgb_mask),
                "source_alpha_mask_sha256":_digest(source.qualified_alpha_mask),
                "original_camera_abi":ORIGINAL_RAY_CAMERA_ABI,
                "original_cameras_independently_calibrated":True,
                "original_source_linear_rgb_straight_alpha":True,
                "source_pixels_are_native_not_generated":True,
                "source_rays_supply_3d_depth_truth":False,
                "generated_completion_used_as_source_photometry":False,
            }
            if r is None or any(r.get(k)!=v for k,v in fields.items()):
                raise ValueError("RSS_VNEXT_REALSAS_SLRM_ORIGINAL_SOURCE_RECEIPT_DRIFT")
            # Camera consistency and two-source pixel coverage are asserted
            # *after* cryptographic source binding, before student forward.
            construct_original_observed_ray_samples_v1(source)
        return native_hits

    def objective(self,batch:RealSaSSLRMBatchV1) -> dict[str,Tensor]:
        return self._objective(batch,evaluation_only=False)

    @torch.no_grad()
    def predict_heldout_v8(self,batch):
        if self.input_profile!=V8_SHARED_H_PROFILE or any(m.training for m in self.model.modules()):
            raise ValueError("FACTORY_H_HELDOUT_FROZEN_EVAL_REQUIRED")
        return self._objective(batch,evaluation_only=True)

    def _objective(self,batch,*,evaluation_only):
        if self.model.training==evaluation_only:
            raise RuntimeError("RSS_VNEXT_REALSAS_SLRM_REQUIRES_CORRECT_MODEL_MODE")
        native_hits=self._verify_receipt(batch,evaluation_only=True) if evaluation_only else self._verify_receipt(batch)
        # Product-style source-bound S-LRM can no longer train a
        # generated-only scene: the independently received original photos
        # are CAMERA-FREE scene-memory inputs alongside virtual-camera views.
        # Calibrated rays remain a SEPARATE source photometric teacher.
        original_tokens = original_xy = None
        if (
            batch.conditioning_authority == SIX_VIEW_PRIOR
        ):
            if batch.original_source_rgba is None:
                raise ValueError("RSS_VNEXT_SLRM_ORIGINAL_PIXELS_REQUIRED_FOR_H")
            raw_source = batch.original_source_rgba.detach()
            _, original_xy, original_early = (
                self.model._observed_pixel_tokens_without_camera(raw_source)
            )
            original_tokens = original_early.conditioned_image_tokens
        state=encode_realsas_conditioning_into_shared_H_v1(
            self.model,conditioning_rgba=batch.conditioning_rgba,
            conditioning_cameras=batch.conditioning_cameras,
            source_binding_sha256=batch.source_binding_sha256,
            original_observed_view_count=batch.original_observed_view_count,
            conditioning_authority=batch.conditioning_authority,
            generating_checkpoint_sha256=batch.generating_checkpoint_sha256,
            conditioning_normals=batch.conditioning_normals,
            original_source_tokens=original_tokens,
            original_source_xy=original_xy,
            **({"conditioning_camera_policy":batch.native_stage_b_bank.camera_basis_policy}
               if batch.native_stage_b_bank is not None else {}),
        )
        teacher=batch.source_3d_render_target
        # Stage3 has its OWN mesh raster objective: never consume NeRF RGB,
        # role, alpha or depth as a stand-in for mesh rendering. Save memory.
        pred=None
        if teacher.stage in (STAGE_1,STAGE_2):
            pred=render_realsas_joint_from_shared_scene_v1(
                iris=self.model.iris,scene_triplanes=state.scene_triplanes,
                sample_xyz=batch.ray_xyz,ray_delta=batch.ray_deltas,
                ray_depth=batch.ray_depths,ray_direction=batch.ray_directions,
                keep_roles=batch.keep_roles,
                shared_graphics_head=self.model.graphics,
                shared_semantic_role_head=self.model.presentation_role_head,
                **({"adaptive_hit_mask":native_hits} if native_hits is not None else {}),
                **(dict(shared_membership_head=self.model.render_membership_head,
                    render_level=batch.native_render_level)
                    if self.input_profile==V8_SHARED_H_PROFILE else {}),
            )
        if evaluation_only:
            if pred is None:raise ValueError("FACTORY_H_HELDOUT_RAY_REQUIRED")
            return pred
        mesh=None
        extra={}
        if type(batch.stage3_high_resolution_training) is not bool:
            raise ValueError("RSS_VNEXT_SLRM_STAGE3_RESOLUTION_POLICY_TYPE")
        if batch.stage3_high_resolution_training and teacher.stage != STAGE_3:
            raise ValueError("RSS_VNEXT_SLRM_HIGHRES_REQUIRES_STAGE3")
        if teacher.stage==STAGE_3:
            # A resumed CPU/reference objective is NOT silently equivalent
            # to the compiled PyTorch3D CUDA stage. Device and raster
            # identities are checkpoint-pinned at trainer construction.
            if (
                next(self.model.parameters()).device.type
                != self.stage3_raster_device_type
            ):
                raise RuntimeError("RSS_VNEXT_SLRM_STAGE3_RASTER_ENVIRONMENT_DRIFT")
            if any(x is None for x in (
                batch.stage3_flexicubes_extractor,batch.stage3_semantic_layer,
                batch.stage3_camera_features,batch.stage3_hw,
                batch.stage3_target_normal,batch.stage3_target_depth,
                batch.stage3_normal_mask,batch.stage3_depth_mask,
            )):
                raise ValueError("RSS_VNEXT_REALSAS_SLRM_STAGE3_MESH_RENDER_REQUIRED")
            # Signed-solid status is an independently admitted teacher
            # qualification in the receipt, NOT an inference claim.
            signed=self.trusted_source_3d_render_registry[
                batch.admitted_3d_render_key
            ].get("independently_qualified_closed_signed_source")
            if signed is not True:
                raise ValueError("RSS_VNEXT_REALSAS_SLRM_STAGE3_SOURCE_SIGN_NOT_ADMITTED")
            # High-resolution gradient refinement is an explicit Stage3
            # operation. Its source receipt must pin the exact grid, since
            # coarse Stage3 and high-res Stage3 are NOT interchangeable.
            if batch.stage3_high_resolution_training:
                expected = list(
                    self.model.cfg.iris.extraction_refinement_resolution,
                )
                if self.trusted_source_3d_render_registry[
                    batch.admitted_3d_render_key
                ].get("stage3_refinement_grid_xyz") != expected:
                    raise ValueError("RSS_VNEXT_SLRM_HIGHRES_GRID_RECEIPT_REQUIRED")
            layer=batch.stage3_semantic_layer
            if layer.name!=teacher.layer_name:
                raise ValueError("RSS_VNEXT_REALSAS_SLRM_STAGE3_SEMANTIC_LAYER_DRIFT")
            witness=self.model.fc_surface_bridge(
                state.scene_triplanes,extractor=batch.stage3_flexicubes_extractor,
                role_head=self.model.presentation_role_head,
                schema=self.model.cfg.semantic_role_schema(),
                layer=layer,field_policy="SIGNED_HYPOTHESIS_ONLY",
                # Preserve the existing Stage3 raster mock seam on the
                # default profile; true high-res uses the new typed contract.
                **({"high_resolution_training": True}
                  if batch.stage3_high_resolution_training else {}),
            )
            scene_digest=_digest(state.scene_triplanes)
            mesh=render_realsas_layered_flexicubes_mesh_v1(
                witness=witness,iris=self.model.iris,
                scene_triplanes=state.scene_triplanes,
                graphics_head=self.model.graphics,
                semantic_role_head=self.model.presentation_role_head,
                cameras=batch.stage3_camera_features,
                height=batch.stage3_hw[0],width=batch.stage3_hw[1],
                source_scene_prediction_sha256=scene_digest,
            )
            if mesh.rasterizer_identity!=self.stage3_raster_backend_id:
                raise RuntimeError("RSS_VNEXT_SLRM_STAGE3_RASTER_BACKEND_DRIFT")
            extra=dict(
                mesh_raster=mesh,target_normal=batch.stage3_target_normal,
                target_depth=batch.stage3_target_depth,
                qualified_normal_mask=batch.stage3_normal_mask,
                qualified_depth_mask=batch.stage3_depth_mask,
            )
        parts=realsas_joint_stage_loss_v1(
            pred,teacher,lpips_loss_fn=self.lpips_loss_fn if self.weights.lpips>0 else None,
            lpips_image_hw=(batch.stage3_hw if teacher.stage==STAGE_3
                            else batch.lpips_image_hw),
            semantic_class_weights=self.semantic_class_weights,**extra,
        )
        if teacher.stage==STAGE_3 and self.weights.signed_hole>0:
            parts["signed_hole"]=signed_surface_hole_regularizer_v1(
                witness,expected_cells=self._signed_hole_grid_cells(batch))
        if teacher.stage==STAGE_3 and self.weights.flexicubes_weight_l2>0:
            # Raw extraction parameters actually passed into FlexiCubes;
            # never regularize MIRA skin weights or normalized beta/alpha.
            raw=witness.cube_parameters
            if raw.ndim!=2 or raw.shape[-1]!=21 or raw.numel()==0 or not bool(torch.isfinite(raw).all()):
                raise ValueError("RSS_VNEXT_SLRM_FC_WEIGHT_REGULARIZER_DOMAIN")
            parts["flexicubes_weight_l2"]=raw.float().square().mean()
        if batch.source_observed_rays is not None:
            # Full source photographs are rendered with ALL roles, even
            # while the independent 3D teacher peels outer layers in Stage2.
            # The source target is never a guessed peeled image or 3D point.
            observed=construct_original_observed_ray_samples_v1(
                batch.source_observed_rays,
            )
            if teacher.stage==STAGE_3:
                # Stage3 must preserve original FRONT/BACK via an ACTUAL
                # FlexiCubes mesh raster, never an auxiliary NeRF ray proxy.
                # It is an all-role surface extracted from the SAME H(x);
                # the independent source photo contributes color/alpha only.
                rgba=batch.source_observed_rays.original_linear_rgba
                hh,ww=rgba.shape[-2:]
                if (
                    rgba.shape[0]!=1 or hh>1024 or ww>1024
                    or rgba.shape[1]!=2
                ):
                    raise ValueError("RSS_VNEXT_REALSAS_STAGE3_ORIGINAL_SOURCE_RASTER_DOMAIN")
                schema=self.model.cfg.semantic_role_schema()
                source_layer=RSSvNextSemanticLayerSpec(
                    "original_source_all_visible_roles",schema.roles,
                )
                full_witness=self.model.fc_surface_bridge(
                    state.scene_triplanes,
                    extractor=batch.stage3_flexicubes_extractor,
                    role_head=self.model.presentation_role_head,
                    schema=schema,layer=source_layer,
                    field_policy="SIGNED_HYPOTHESIS_ONLY",
                    **({"high_resolution_training": True}
                      if batch.stage3_high_resolution_training else {}),
                )
                full_mesh=render_realsas_layered_flexicubes_mesh_v1(
                    witness=full_witness,iris=self.model.iris,
                    scene_triplanes=state.scene_triplanes,
                    graphics_head=self.model.graphics,
                    semantic_role_head=self.model.presentation_role_head,
                    cameras=batch.source_observed_rays.original_camera_13d.detach(),
                    height=hh,width=ww,
                    source_scene_prediction_sha256=_digest(state.scene_triplanes),
                )
                if full_mesh.rasterizer_identity!=self.stage3_raster_backend_id:
                    raise RuntimeError("RSS_VNEXT_SLRM_ORIGINAL_SOURCE_RASTER_BACKEND_DRIFT")
                addr=batch.source_observed_rays.source_pixel_indices
                flat=(addr[...,0]*hh*ww+addr[...,1]*ww+addr[...,2]).long()
                selected_rgb=torch.gather(
                    full_mesh.rgb_white_composite,1,
                    flat[...,None].expand(-1,-1,3),
                )
                selected_alpha=torch.gather(
                    full_mesh.alpha,1,flat[...,None],
                )
            else:
                visible_all_roles=torch.ones(
                    (*observed.ray_direction.shape[:2],
                     self.model.cfg.semantic_role_schema().count),
                    dtype=torch.bool,device=observed.ray_direction.device,
                )
                source_prediction=render_realsas_joint_from_shared_scene_v1(
                    iris=self.model.iris,scene_triplanes=state.scene_triplanes,
                    sample_xyz=observed.sample_xyz,
                    ray_delta=observed.ray_delta,
                    ray_depth=observed.ray_depth,
                    ray_direction=observed.ray_direction,
                    keep_roles=visible_all_roles,
                    shared_graphics_head=self.model.graphics,
                    shared_semantic_role_head=self.model.presentation_role_head,
                )
                selected_rgb=source_prediction.rgb_white_composite
                selected_alpha=source_prediction.alpha
            parts.update(original_observed_source_photometric_loss_v1(
                selected_rgb,selected_alpha,observed,
            ))
        if batch.native_membership_points is not None:
            from .native_render_membership_v8 import shared_h_membership_point_loss_v8
            parts["native_membership_interval"]=shared_h_membership_point_loss_v8(
                self.model,state.scene_triplanes,batch.native_membership_points)
        weighted={
            "native_membership_interval":self.native_membership_point_weight,
            "rgb_mse":self.weights.rgb,"mask_mse":self.weights.alpha,
            "semantic_ce":self.weights.semantic,"lpips":self.weights.lpips,
            "normal_cosine":self.weights.mesh_normal,"depth_l1":self.weights.mesh_depth,
            "flexicubes_deformation":self.weights.flexicubes_deformation,
            "flexicubes_weight_l2":self.weights.flexicubes_weight_l2,
            "signed_hole":self.weights.signed_hole,
            "observed_source_rgb_mse":self.weights.observed_source_rgb,
            "observed_source_alpha_mse":self.weights.observed_source_alpha,
        }
        total=sum(weighted[k]*v for k,v in parts.items() if k in weighted)
        if not bool(torch.isfinite(total)):
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_NONFINITE_LOSS")
        return {**parts,"total":total}

    def _assert_optimizer_ownership(self)->None:
        current=qualify_rss_vnext_optimizer_ownership_v1(
            self.model,self.optimizer,
        )
        if current.binding_sha256!=self.optimizer_ownership.binding_sha256:
            raise RuntimeError("RSS_VNEXT_REALSAS_SLRM_OPTIMIZER_PHASE_DRIFT")

    def train_step(self,batch:RealSaSSLRMBatchV1) -> dict[str,Tensor]:
        self._assert_optimizer_ownership()
        for p in self.model.parameters():
            if not p.requires_grad:
                p.grad=None
        self.optimizer.zero_grad(set_to_none=True)
        parts=self.objective(batch)
        parts["total"].backward()
        # Fail before optimizer.step, not afterwards: a disconnected shared-H
        # head must not allow the other task heads to update a bad checkpoint.
        required=self.required_gradient_prefixes
        if self.input_profile==V8_SHARED_H_PROFILE and (batch.native_render_level>0 or batch.native_membership_points is not None):
            required=(*required,"render_membership_head.")
        for prefix in required:
            gradients = [
                p.grad for name,p in self.model.named_parameters()
                if name.startswith(prefix) and p.requires_grad
            ]
            if not gradients or not any(g is not None for g in gradients):
                raise RuntimeError(
                    "RSS_VNEXT_REALSAS_SLRM_REQUIRED_OWNER_GRADIENT_MISSING:" + prefix
                )
            if any(g is not None and (g.is_sparse or not bool(torch.isfinite(g).all()))
                   for g in gradients):
                raise RuntimeError(
                    "RSS_VNEXT_REALSAS_SLRM_REQUIRED_OWNER_GRADIENT_NONFINITE:" + prefix
                )
        torch.nn.utils.clip_grad_norm_(
            (p for p in self.model.parameters() if p.requires_grad),
            self.clip_gradient_norm,error_if_nonfinite=True,
        )
        self.optimizer.step()
        self.global_step+=1
        return parts

    def export_phase_handoff(self,path:str|Path,*,target_kind:str="STRUCTURAL"):
        """Transfer S-LRM -> codec or structural weights, never optimizer moments."""
        if target_kind not in ("MIRA_CODEC","STRUCTURAL","NATIVE_MATERIAL") or (
                target_kind=="NATIVE_MATERIAL" and self.input_profile!=V8_SHARED_H_PROFILE):
            raise ValueError("RSS_VNEXT_SLRM_HANDOFF_TARGET_UNSUPPORTED")
        from .training_phase_handoff_v1 import (
            export_rss_vnext_training_phase_handoff_v1,
        )
        self._assert_optimizer_ownership()
        return export_rss_vnext_training_phase_handoff_v1(
            path,model=self.model,source_kind="SLRM",
            target_kind=target_kind,source_global_step=self.global_step,
            dataset_manifest_sha256=self.manifest_sha256,
            source_objective_policy_sha256=self.policy_sha256,
            source_optimizer_binding_sha256=self.optimizer_ownership.binding_sha256,
            architecture_id=self.architecture_id,
            architecture_digest=self.architecture_sha256,
        )

    def save_checkpoint(self,path:str|Path,*,sampler_cursor:int)->None:
        if sampler_cursor<0:raise ValueError("RSS_VNEXT_REALSAS_SLRM_BAD_SAMPLER_CURSOR")
        self._assert_optimizer_ownership()
        filename=Path(path);filename.parent.mkdir(parents=True,exist_ok=True)
        payload={
            "schema":self.schema,"dataset_manifest_sha256":self.manifest_sha256,
            "architecture_id":self.architecture_id,
            "architecture_digest":self.architecture_sha256,
            "teacher_registry_sha256":self.registry_sha256,
            "original_source_registry_sha256":self.original_observed_ray_registry_sha256,
            "objective_policy_sha256":self.policy_sha256,
            "stage3_raster_backend_identity":self.stage3_raster_backend_id,
            "stage3_raster_device_type":self.stage3_raster_device_type,
            "optimizer_ownership_binding_sha256":self.optimizer_ownership.binding_sha256,
            "global_step":self.global_step,"sampler_cursor":sampler_cursor,
            "model":self.model.state_dict(),
            "optimizer":self.optimizer.state_dict(),
            "torch_cpu_rng":torch.get_rng_state(),
            "torch_cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        with tempfile.NamedTemporaryFile(dir=filename.parent,prefix="slrm-",suffix=".pt",delete=False) as f:
            tmp=Path(f.name)
        try:
            torch.save(payload,tmp)
            os.replace(tmp,filename)
        finally:tmp.unlink(missing_ok=True)

    def load_checkpoint(self,path:str|Path)->int:
        data=torch.load(Path(path),map_location="cpu",weights_only=True)
        if data.get("schema")!=self.schema:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_CHECKPOINT_SCHEMA")
        if data.get("dataset_manifest_sha256")!=self.manifest_sha256:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_CHECKPOINT_CORPUS_DRIFT")
        if (
            data.get("architecture_id")!=self.architecture_id
            or data.get("architecture_digest")!=self.architecture_sha256
        ):
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_CHECKPOINT_ARCHITECTURE_DRIFT")
        if data.get("teacher_registry_sha256")!=self.registry_sha256:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_CHECKPOINT_RENDER_TRUTH_DRIFT")
        if data.get("original_source_registry_sha256")!=self.original_observed_ray_registry_sha256:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_CHECKPOINT_ORIGINAL_SOURCE_DRIFT")
        if data.get("objective_policy_sha256")!=self.policy_sha256:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_CHECKPOINT_OBJECTIVE_POLICY_DRIFT")
        if (
            data.get("stage3_raster_backend_identity")!=self.stage3_raster_backend_id
            or data.get("stage3_raster_device_type")!=self.stage3_raster_device_type
        ):
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_CHECKPOINT_STAGE3_RASTER_DRIFT")
        self._assert_optimizer_ownership()
        if data.get("optimizer_ownership_binding_sha256")!=self.optimizer_ownership.binding_sha256:
            raise ValueError("RSS_VNEXT_REALSAS_SLRM_CHECKPOINT_OPTIMIZER_OWNERSHIP_DRIFT")
        self.model.load_state_dict(data["model"],strict=True)
        self.optimizer.load_state_dict(data["optimizer"])
        self.global_step=int(data["global_step"])
        torch.set_rng_state(data["torch_cpu_rng"])
        if torch.cuda.is_available() and data.get("torch_cuda_rng"):
            torch.cuda.set_rng_state_all(data["torch_cuda_rng"])
        return int(data["sampler_cursor"])


__all__=["RealSaSSLRMBatchV1","RealSaSSLRMTrainingLossWeightsV1",
    "RealSaSSLRMTrainerV1","REALSAS_SIX_VIEW_TRAINING_PROFILE",
    "RESEARCH_ONE_VIEW_TRAINING_PROFILE","V8_SHARED_H_PROFILE"]
