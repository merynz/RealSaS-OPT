from __future__ import annotations

"""RealSaS-owned 1/6-view neural scene construction, separate from original rays.

The older product camera/SourceObservation ABI intentionally stays EXACTLY
two real calibrated FRONT/BACK images; it must never be populated from a
diffusion model. This module instead handles:
  - one *canonical reference* RGB/A image (single-view research baseline), or
  - six RGB/A images from a multi-view diffusion model (six-view neural reconstruction input).
The common IRIS 3D triplane and existing geometry/Graphics/semantic heads
are reused, not duplicated. An input produced by diffusion is a hypothesis.

Six generated views require actual original-source memory of the declared
count. Raw CAS dispatch and exact task release qualification are separate.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any
import torch
from torch import Tensor
from .unified_character_model import RSSvNextUnifiedCharacterModel

CANONICAL_REFERENCE="REALSAS_SINGLE_CANONICAL_REFERENCE_PREDICTION"
SIX_VIEW_PRIOR="REALSAS_SIX_PREDICTED_RGB_VIEWS"
ONE_MEASURED_SOURCE="REALSAS_SINGLE_MEASURED_SOURCE_CAMERA"
_SIX_AZIMUTH=(-90,-45,0,45,90,180)
NATIVE_SINGLE_GENERATION_ABI="RealSaS.RSSvNext.NativeSingleReferenceConstruction.v1"
NATIVE_B_TO_H_POLICY="NATIVE_B_LEVEL0_NAMED_VIEW_REORDER_RGB_TRANSPORT_V1"
H_VIEW_NAMES=("left","front_left","front","front_right","right","back")
from .realsas_camera_basis_policy_v1 import (
    LEGACY_CAMERA_BASIS_V1,NATIVE_CAMERA_BASIS_V1,require_conditioning_camera_basis_v1)


@dataclass(frozen=True)
class NativeStageBConditioningBankV1:
    """Generated, explicitly indexed RGB/encoded-normal bank and virtual cameras.

    Camera rows use native image order. Their physical interpretation must
    be independently qualified. Normal RGB is an image-token modality.
    """
    rgb: Tensor
    normal_rgb: Tensor
    virtual_cameras: Tensor
    camera_frame_evidence_sha256: str
    level: int=0
    camera_basis_policy: str=LEGACY_CAMERA_BASIS_V1


def _transport_native_stage_b_level_v1(bank:NativeStageBConditioningBankV1):
    from .realsas_native_stage_b_reference_v1 import VIEWS
    if type(bank) is not NativeStageBConditioningBankV1 or type(bank.level) is not int or not 0<=bank.level<3:
        raise ValueError("RSS_VNEXT_NATIVE_B_LEVEL_DOMAIN")
    rgb,n,cam=bank.rgb,bank.normal_rgb,bank.virtual_cameras
    if (not all(isinstance(x,Tensor) for x in (rgb,n,cam))
        or rgb.ndim!=5 or rgb.shape[:3]!=(1,6,3) or n.shape!=rgb.shape
        or rgb.shape[-2]!=rgb.shape[-1] or not 14<=rgb.shape[-1]<=2048
        or cam.shape!=(1,6,13) or rgb.dtype!=torch.float32
        or n.dtype!=rgb.dtype or cam.dtype!=rgb.dtype
        or n.device!=rgb.device or cam.device!=rgb.device
        or not all(bool(torch.isfinite(x).all()) for x in (rgb,n,cam))
        or any(not bool(((x>=0)&(x<=1)).all()) for x in (rgb,n))
        or not _hash(bank.camera_frame_evidence_sha256)):
        raise ValueError("RSS_VNEXT_NATIVE_B_H_BANK_DOMAIN")
    if bank.camera_basis_policy==NATIVE_CAMERA_BASIS_V1:
        require_conditioning_camera_basis_v1(cam,policy=bank.camera_basis_policy,view_order=VIEWS)
    elif bank.camera_basis_policy!=LEGACY_CAMERA_BASIS_V1:
        raise ValueError("RSS_VNEXT_NATIVE_B_H_CAMERA_POLICY")
    # Label permutation only. Do not manufacture camera geometry.
    index=[VIEWS.index(name) for name in H_VIEW_NAMES]
    rgb=rgb[:,index].contiguous();n=n[:,index].contiguous();cam=cam[:,index].contiguous()
    # Constant transport channel preserves RGB through the RGBA encoder.
    # It is NOT silhouette, opacity, support, ray, or material evidence.
    rgba=torch.cat((rgb,torch.ones_like(rgb[:,:,:1])),dim=2)
    return rgba,cam,(2*n-1).contiguous()


def native_stage_b_to_shared_conditioning_v1(bank:NativeStageBConditioningBankV1):
    # Preserve the established full-actor-only H contract. A generated
    # removal bank cannot silently become the full actor.
    if type(bank) is not NativeStageBConditioningBankV1 or type(bank.level) is not int or bank.level!=0:
        raise ValueError("RSS_VNEXT_NATIVE_B_H_LEVEL0_REQUIRED")
    return _transport_native_stage_b_level_v1(bank)


@dataclass(frozen=True)
class NativeStageBTransportedLevelV1:
    level: int
    level_name: str
    rgba: Tensor
    cameras: Tensor
    normals: Tensor
    camera_frame_evidence_sha256: str
    camera_basis_policy: str=LEGACY_CAMERA_BASIS_V1

    def tensors(self):
        return self.rgba,self.cameras,self.normals


def transport_native_stage_b_levels_v1(banks):
    from .factory_reference_layer_bank_v1 import NATIVE_FACE_LEVELS
    if (type(banks) is not tuple or len(banks)!=len(NATIVE_FACE_LEVELS)
            or any(type(b) is not NativeStageBConditioningBankV1 or type(b.level) is not int
                   or b.level!=i for i,b in enumerate(banks))):
        raise ValueError("RSS_VNEXT_NATIVE_B_ORDERED_LEVELS_REQUIRED")
    if any(b.camera_frame_evidence_sha256!=banks[0].camera_frame_evidence_sha256
           or b.camera_basis_policy!=banks[0].camera_basis_policy
           or not torch.equal(b.virtual_cameras,banks[0].virtual_cameras) for b in banks[1:]):
        raise ValueError("RSS_VNEXT_NATIVE_B_LEVEL_CAMERA_DRIFT")
    return tuple(NativeStageBTransportedLevelV1(b.level,NATIVE_FACE_LEVELS[b.level],
                    *_transport_native_stage_b_level_v1(b),b.camera_frame_evidence_sha256,b.camera_basis_policy) for b in banks)


def native_stage_b_level_receipts_v1(levels):
    from .factory_reference_layer_bank_v1 import NATIVE_FACE_LEVELS
    from .material_record_condition_v1 import tensor_pin_v1
    if (type(levels) is not tuple or len(levels)!=len(NATIVE_FACE_LEVELS)
            or any(type(b) is not NativeStageBTransportedLevelV1 or type(b.level) is not int
                   or b.level!=i or b.level_name!=NATIVE_FACE_LEVELS[i] for i,b in enumerate(levels))):
        raise ValueError("RSS_VNEXT_NATIVE_B_ORDERED_LEVELS_REQUIRED")
    return [dict(level=b.level,level_name=b.level_name,authority="GENERATED_PRIOR_NOT_SOURCE",
                 conditions_shared_H=b.level==0,camera_frame_evidence_sha256=b.camera_frame_evidence_sha256,
                 **({"camera_basis_policy":b.camera_basis_policy} if b.camera_basis_policy!=LEGACY_CAMERA_BASIS_V1 else {}),
                 rgba_sha256=tensor_pin_v1(b.rgba),camera_sha256=tensor_pin_v1(b.cameras),
                 normal_sha256=tensor_pin_v1(b.normals)) for b in levels]


@dataclass(frozen=True)
class RealSaSSceneConditioningV1:
    scene_triplanes: Tensor
    source_binding_sha256: str
    scene_conditioning_authority: str
    conditioning_view_count: int
    original_observed_view_count: int
    source_camera_calibration_minted: bool
    generated_views_became_source_observation: bool
    scene_geometry_is_source_truth: bool
    conditioning_images_are_3d_teacher_targets: bool
    generated_multiview_checkpoint_sha256: str | None
    semantic_image_tokens: Tensor


def _hash(value: str) -> bool:
    return type(value) is str and len(value)==64 and all(x in "0123456789abcdef" for x in value)


def native_single_generation_binding_v1(*,stage_a_checkpoint_sha256:str,
        stage_b_checkpoint_sha256:str,source_binding_sha256:str,pose_program_sha256:str,
        reference_pose_policy="SOURCE_ARBITRARY_POSE_TO_CANONICAL_A_POSE_V1")->str:
    """Exact native task pair + canonical pose program, not a source proof."""
    from .reference_pose_policy_v8 import reference_pose_policy_fields_v8
    fields=dict(schema=NATIVE_SINGLE_GENERATION_ABI,original_observation_count=1,
        **reference_pose_policy_fields_v8(reference_pose_policy),
        stage_a_checkpoint_sha256=stage_a_checkpoint_sha256,
        stage_b_checkpoint_sha256=stage_b_checkpoint_sha256,
        source_binding_sha256=source_binding_sha256,pose_program_sha256=pose_program_sha256)
    if (not all(_hash(v) for k,v in fields.items() if k.endswith("_sha256"))
        or stage_a_checkpoint_sha256==stage_b_checkpoint_sha256):
        raise ValueError("RSS_VNEXT_NATIVE_SINGLE_GENERATION_BINDING_DOMAIN")
    return sha256(json.dumps(fields,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def encode_realsas_conditioning_into_shared_H_v1(
    model: RSSvNextUnifiedCharacterModel, *,
    conditioning_rgba: Tensor, conditioning_cameras: Tensor,
    source_binding_sha256: str,
    original_observed_view_count: int,
    conditioning_authority: str,
    generating_checkpoint_sha256: str | None = None,
    conditioning_normals: Tensor | None = None,
    original_source_tokens: Tensor | None = None,
    original_source_xy: Tensor | None = None,
    conditioning_camera_policy: str = LEGACY_CAMERA_BASIS_V1,
) -> RealSaSSceneConditioningV1:
    """One canonical view or six aligned diffusion-generated views -> H(x).

    No field becomes original source observations and no generated camera
    receives calibrated-observation authority. The six-view format mirrors
    the six-view generative reconstruction arrangement; generated normals stay a separate
    refinement prior, not six additional "source views".
    """
    if (
        type(model) is not RSSvNextUnifiedCharacterModel
        or not _hash(source_binding_sha256)
        or type(original_observed_view_count) is not int
        or original_observed_view_count not in (1,2)
        or conditioning_rgba.ndim!=5
        or conditioning_rgba.shape[1] not in (1,6)
        or conditioning_rgba.shape[2]!=4
    ):
        raise ValueError("RSS_VNEXT_REALSAS_CONDITIONING_SOURCE_OR_VIEW_DOMAIN")
    b,v,_,h,w=conditioning_rgba.shape
    if (
        b<1 or b>8 or max(h,w)>2048 or min(h,w)<14
        or conditioning_cameras.shape!=(b,v,13)
        or conditioning_cameras.device!=conditioning_rgba.device
        or conditioning_cameras.dtype!=conditioning_rgba.dtype
        or not bool(torch.isfinite(conditioning_rgba).all())
        or not bool(torch.isfinite(conditioning_cameras).all())
        or bool((conditioning_rgba<0).any() or (conditioning_rgba>1).any())
        or bool((conditioning_cameras[:,:,12]<=0).any())
    ):
        raise ValueError("RSS_VNEXT_REALSAS_CONDITIONING_IMAGE_OR_CAMERA_DOMAIN")
    require_conditioning_camera_basis_v1(conditioning_cameras,
        policy=conditioning_camera_policy,view_order=H_VIEW_NAMES)
    if v==6:
        if (
            conditioning_authority != SIX_VIEW_PRIOR
            or not _hash(generating_checkpoint_sha256)
        ):
            raise ValueError("RSS_VNEXT_REALSAS_SIX_VIEWS_MUST_BE_GENERATED_PRIOR")
        cameras=conditioning_cameras
        axes=torch.stack((cameras[:,:,3:6],cameras[:,:,6:9],cameras[:,:,9:12]),dim=-2)
        gram=axes@axes.transpose(-1,-2)
        eye=torch.eye(3,device=axes.device,dtype=axes.dtype)
        if (
            not bool(torch.allclose(gram,eye,atol=1.e-3,rtol=0))
            or not bool(torch.allclose(cameras[:,:,6:9],cameras[:,0:1,6:9].expand(-1,v,-1),atol=1.e-3,rtol=0))
            or not bool(torch.allclose(cameras[:,:,12],cameras[:,0:1,12].expand(-1,v),atol=1.e-3,rtol=0))
        ):
            raise ValueError("RSS_VNEXT_REALSAS_SIX_VIEW_ORTHOGRAPHIC_ALIGNMENT")
        # Reject six repeated cameras: equivalent to source duplication,
        # not a multi-view reconstruction input.
        for i in range(v):
            for j in range(i+1,v):
                if bool(torch.allclose(cameras[:,i,9:12],cameras[:,j,9:12],atol=.001,rtol=0)):
                    raise ValueError("RSS_VNEXT_REALSAS_DUPLICATE_PREDICTED_CAMERA")
    elif (
        conditioning_authority not in (CANONICAL_REFERENCE,ONE_MEASURED_SOURCE)
        or (conditioning_authority==ONE_MEASURED_SOURCE and (
            generating_checkpoint_sha256 is not None or original_observed_view_count!=1
        ))
        or (conditioning_authority==CANONICAL_REFERENCE and not _hash(generating_checkpoint_sha256))
    ):
        raise ValueError("RSS_VNEXT_REALSAS_ONE_VIEW_PROVENANCE_INVALID")

    if not hasattr(model.vision,"forward_variable_views"):
        raise ValueError("RSS_VNEXT_REALSAS_BACKBONE_HAS_NO_VARIABLE_VIEW_ADAPTER")
    # IMPORTANT: encode_observations() only accepts 2 ORIGINAL views.
    # This bypass does not change those original rays or their cameras.
    tokens,xy=model.vision.forward_variable_views(conditioning_rgba)
    if conditioning_normals is not None:
        if (
            v != 6 or conditioning_normals.shape != (b, v, 3, h, w)
            or not bool(torch.isfinite(conditioning_normals).all())
            or bool(((conditioning_normals < -1.0001) | (conditioning_normals > 1.0001)).any())
        ):
            raise ValueError("RSS_VNEXT_PREDICTED_NORMAL_CONDITIONING_INVALID")
        normal_rgb = (conditioning_normals + 1.) * .5
        normal_rgba = torch.cat((normal_rgb, conditioning_rgba[:, :, 3:4]), dim=2)
        normal_tokens, normal_xy = model.vision.forward_variable_views(normal_rgba)
        if normal_tokens.shape != tokens.shape or not torch.equal(normal_xy,xy):
            raise ValueError("RSS_VNEXT_NORMAL_RGB_PATCH_GRID_DRIFT")
        tokens = tokens + model.normal_condition_proj(normal_tokens)
    early=model.early_semantics.forward_variable_views(tokens)
    source_fields = (original_source_tokens, original_source_xy)
    source_supplied = any(value is not None for value in source_fields)
    source_required = (
        v == 6 and conditioning_authority == SIX_VIEW_PRIOR
    )
    if (
        source_supplied != source_required
        or (source_required and any(value is None for value in source_fields))
    ):
        raise ValueError("RSS_VNEXT_GENERATED_SCENE_ORIGINAL_SOURCE_MEMORY_REQUIRED")
    if source_required:
        if (
            original_source_tokens.ndim != 4
            or original_source_tokens.shape[:2] != (b, original_observed_view_count)
            or original_source_tokens.shape[-1] != model.cfg.iris.image_token_dim
            or original_source_xy.shape != (*original_source_tokens.shape[:3], 2)
            or any(value.device != tokens.device for value in source_fields)
        ):
            raise ValueError("RSS_VNEXT_GENERATED_SCENE_ORIGINAL_SOURCE_MEMORY_DOMAIN")
        planes = model.iris.encode_scene_with_original_sources(
            early.conditioned_image_tokens, xy, conditioning_cameras,
            original_source_tokens, original_source_xy,
        )
    else:
        planes=model.iris.encode_scene(
            early.conditioned_image_tokens,xy,conditioning_cameras,
        )
    if planes.ndim!=5 or planes.shape[:2]!=(b,3):
        raise ValueError("RSS_VNEXT_REALSAS_SHARED_SCENE_CARRIER_SHAPE")
    return RealSaSSceneConditioningV1(
        scene_triplanes=planes,
        source_binding_sha256=source_binding_sha256,
        scene_conditioning_authority=conditioning_authority,
        conditioning_view_count=v,
        original_observed_view_count=original_observed_view_count,
        source_camera_calibration_minted=False,
        generated_views_became_source_observation=False,
        scene_geometry_is_source_truth=False,
        conditioning_images_are_3d_teacher_targets=False,
        generated_multiview_checkpoint_sha256=generating_checkpoint_sha256,
        semantic_image_tokens=early.conditioned_image_tokens,
    )


__all__=[
    "CANONICAL_REFERENCE","SIX_VIEW_PRIOR","ONE_MEASURED_SOURCE",
    "RealSaSSceneConditioningV1","encode_realsas_conditioning_into_shared_H_v1",
    "NativeStageBConditioningBankV1","native_stage_b_to_shared_conditioning_v1","NATIVE_B_TO_H_POLICY",
]
