from __future__ import annotations

"""Product-seeded E1..E5 parameter and gradient ownership contract.

Unlike the legacy RSSvNextStructuralTrainingPhaseContractV1, this contract
supports the active seeded M* product objective. Each phase constructs a NEW
optimizer after parameter activation; stale optimizer moments cannot cross a
curriculum transition. Vision and the independently fitted MIRA FSQ codec
are never accidentally unfrozen.
"""

from dataclasses import dataclass, asdict
from hashlib import sha256
from typing import Any
import json
import torch
from torch import nn
from torch.optim import Optimizer

from .training_optimizer_ownership_v1 import (
    qualify_rss_vnext_optimizer_ownership_v1,
)

SCHEMA="RealSaS.RSSvNext.ProductSeededPhaseOwnership.v1"
PREFIX_SCHEMA="RealSaS.RSSvNext.ProductSeededPhaseOwnership.NativePrefix.v1"
NATIVE_MIRA_SCHEMA="RealSaS.RSSvNext.ProductSeededPhaseOwnership.NativeMira.v1"
PREFIX_STAGES=frozenset(("MSTAR_GEOMETRY_BOOTSTRAP","IRIS_GEOMETRY_SLR_GRAPHICS"))
NATIVE_PREFIX_OWNERS=("axis.","control_cross.","control_norm.")
NATIVE_MIRA_OWNERS=("mira.","surface_mechanics_context.")
NATIVE_MIRA_OPTIONAL_OWNERS=("humanoid_semantic_auxiliary.",)
PREFIXES_GEOMETRY=(
    "iris.","tessa_seeded_head.","surface_refine.",
    "udf.","sign_logit.","component_udf.",
    "semantic_structure.",  # component slots are a geometry owner in E1
    "deformation_quality.","fc_surface_position.",
    "fc_surface_incidence.","fc_face_geometry.",
)
PREFIXES_SEMANTIC_GRAPHICS=(
    "early_semantics.","normal_condition_proj.",
    "semantic_evidence_to_memory.","presentation_role_head.",
    "presentation_roles_to_memory.","semantic.",
    "semantic_to_memory.","region_graph_to_memory.","relation.",
    "graphics.","graphics_material_opacity.","graphics_to_memory.","presentation.",
    "constructed_view_renderer.","affordance.","affordance_to_memory.",
)
PREFIXES_MECHANICS=(
    "axis.","mira.","mesh_face_to_control.",
    "control_cross.","control_norm.","surface_mechanics_context.",
    "anchor_face_correspondence.","open_pin_vertex.","articulation_prior.",
    # Humanoid structural context owners. These are AXIS/MIRA
    # binding-phase parameters, NOT arbitrary frozen classifier readouts.
    "humanoid_body_aligner.","body_aligned_xyz_to_control.",
    "humanoid_semantic_auxiliary.","humanoid_auxiliary_joint_owner.",
    "humanoid_label_aware_grounding.",
)
PREFIXES_POSED=("dynamic_refine.",)
# Compatibility policy preserves the historical D decoder freeze.
# Production humanoid E3-E5 deliberately adapts the downstream spatial
# decoder to live mechanics H while preserving the FSQ encoder/codebook.
PROTECTED=("vision.","mira.codec.","mira.spatial_decoder.")
ADAPTIVE_SPATIAL_PROTECTED=("vision.","mira.codec.")
ADAPTIVE_SPATIAL_STAGES=frozenset({
    "AXIS_MIRA_MSTAR_BINDING","SOURCE_POSED_CONSEQUENCE","FULL_SHARED_H_FINETUNE",
})
PHASES={
    "MSTAR_GEOMETRY_BOOTSTRAP":PREFIXES_GEOMETRY,
    "IRIS_GEOMETRY_SLR_GRAPHICS":
        PREFIXES_GEOMETRY+PREFIXES_SEMANTIC_GRAPHICS,
    "AXIS_MIRA_MSTAR_BINDING":
        PREFIXES_GEOMETRY+PREFIXES_SEMANTIC_GRAPHICS+PREFIXES_MECHANICS,
    "SOURCE_POSED_CONSEQUENCE":
        PREFIXES_GEOMETRY+PREFIXES_SEMANTIC_GRAPHICS+
        PREFIXES_MECHANICS+PREFIXES_POSED,
    "FULL_SHARED_H_FINETUNE":
        PREFIXES_GEOMETRY+PREFIXES_SEMANTIC_GRAPHICS+
        PREFIXES_MECHANICS+PREFIXES_POSED+("tessa.","mesh_bridge."),
}
STAGE_REQUIRED_GRADIENTS={
    "MSTAR_GEOMETRY_BOOTSTRAP":("iris.","tessa_seeded_head."),
    "IRIS_GEOMETRY_SLR_GRAPHICS":(
        "iris.","tessa_seeded_head.","graphics.",
    ),
    "AXIS_MIRA_MSTAR_BINDING":(
        "iris.","tessa_seeded_head.","axis.","mira.",
    ),
    "SOURCE_POSED_CONSEQUENCE":(
        "iris.","tessa_seeded_head.","axis.","mira.",
    ),
    "FULL_SHARED_H_FINETUNE":(
        "iris.","tessa_seeded_head.","axis.","mira.","graphics.",
    ),
}


@dataclass(frozen=True)
class ProductSeededPhaseOwnerPolicyV1:
    stage:str
    allowed_prefixes:tuple[str,...]
    required_gradient_prefixes:tuple[str,...]
    protected_prefixes:tuple[str,...]=PROTECTED
    schema:str=SCHEMA
    base_color_enabled:bool=False

    @classmethod
    def standard(cls,stage:str,*,adapt_spatial_decoder:bool=False,
                 native_axis_prefix:bool=False,native_mira:bool=False,
                 base_color_enabled:bool=False)->"ProductSeededPhaseOwnerPolicyV1":
        if stage not in PHASES:
            raise ValueError("RSS_VNEXT_PRODUCT_PHASE_STAGE_UNRECOGNIZED")
        if type(adapt_spatial_decoder) is not bool or (
            adapt_spatial_decoder and stage not in ADAPTIVE_SPATIAL_STAGES
        ):
            raise ValueError("RSS_VNEXT_PRODUCT_PHASE_SPATIAL_ADAPTATION_STAGE")
        if type(native_axis_prefix) is not bool or (native_axis_prefix and (
            stage not in PREFIX_STAGES or adapt_spatial_decoder)):
            raise ValueError("RSS_VNEXT_NATIVE_PREFIX_OWNER_STAGE")
        if type(native_mira) is not bool or (native_mira and not native_axis_prefix):
            raise ValueError("RSS_VNEXT_NATIVE_MIRA_OWNER_STAGE")
        if type(base_color_enabled) is not bool or (base_color_enabled and stage=="MSTAR_GEOMETRY_BOOTSTRAP"):
            raise ValueError("RSS_VNEXT_BASE_COLOR_OWNER_STAGE")
        allowed=PHASES[stage]+(("graphics_base_color.",) if base_color_enabled else ())
        if native_mira:
            return cls(stage,allowed+NATIVE_PREFIX_OWNERS+NATIVE_MIRA_OWNERS+NATIVE_MIRA_OPTIONAL_OWNERS,
                       STAGE_REQUIRED_GRADIENTS[stage]+NATIVE_PREFIX_OWNERS+NATIVE_MIRA_OWNERS,
                       PROTECTED,NATIVE_MIRA_SCHEMA,base_color_enabled)
        if native_axis_prefix:
            return cls(stage,allowed+NATIVE_PREFIX_OWNERS,
                       STAGE_REQUIRED_GRADIENTS[stage]+NATIVE_PREFIX_OWNERS,
                       PROTECTED,PREFIX_SCHEMA,base_color_enabled)
        if adapt_spatial_decoder:
            return cls(stage,allowed,
                       STAGE_REQUIRED_GRADIENTS[stage]+("mira.spatial_decoder.",),
                       ADAPTIVE_SPATIAL_PROTECTED,SCHEMA,base_color_enabled)
        return cls(stage,allowed,STAGE_REQUIRED_GRADIENTS[stage],base_color_enabled=base_color_enabled)

    def validate(self)->None:
        adaptive=self.protected_prefixes==ADAPTIVE_SPATIAL_PROTECTED
        expected=STAGE_REQUIRED_GRADIENTS.get(self.stage,())+(
            ("mira.spatial_decoder.",) if adaptive else ()
        )
        native_mira=self.schema==NATIVE_MIRA_SCHEMA
        prefix=self.schema in (PREFIX_SCHEMA,NATIVE_MIRA_SCHEMA)
        expected_allowed=PHASES.get(self.stage,())+(("graphics_base_color.",) if self.base_color_enabled else ())
        if prefix:
            expected+=NATIVE_PREFIX_OWNERS
            expected_allowed+=NATIVE_PREFIX_OWNERS
        if native_mira:
            expected+=NATIVE_MIRA_OWNERS
            expected_allowed+=NATIVE_MIRA_OWNERS+NATIVE_MIRA_OPTIONAL_OWNERS
        if (
            self.schema not in (SCHEMA,PREFIX_SCHEMA,NATIVE_MIRA_SCHEMA) or self.stage not in PHASES
            or type(self.base_color_enabled) is not bool
            or (self.base_color_enabled and self.stage=="MSTAR_GEOMETRY_BOOTSTRAP")
            or (prefix and (self.stage not in PREFIX_STAGES or adaptive))
            or type(self.allowed_prefixes) is not tuple
            or type(self.required_gradient_prefixes) is not tuple
            or type(self.protected_prefixes) is not tuple
            or not self.allowed_prefixes
            or self.protected_prefixes not in (PROTECTED,ADAPTIVE_SPATIAL_PROTECTED)
            or (adaptive and self.stage not in ADAPTIVE_SPATIAL_STAGES)
            or len(set(self.allowed_prefixes))!=len(self.allowed_prefixes)
            or len(set(self.required_gradient_prefixes))
                !=len(self.required_gradient_prefixes)
            or self.allowed_prefixes!=expected_allowed
            or self.required_gradient_prefixes!=expected
            or any(not isinstance(p,str) or not p.endswith(".")
                   for p in (*self.allowed_prefixes,
                             *self.required_gradient_prefixes))
        ):
            raise ValueError("RSS_VNEXT_PRODUCT_PHASE_OWNER_POLICY_INVALID")

    @property
    def digest(self)->str:
        self.validate()
        payload=asdict(self)
        if not self.base_color_enabled:payload.pop("base_color_enabled")
        return sha256(json.dumps(payload,sort_keys=True,
                                 separators=(",",":")).encode()).hexdigest()

    def _authorized(self,name:str)->bool:
        return (
            any(name.startswith(p) for p in self.allowed_prefixes)
            and not any(name.startswith(p) for p in self.protected_prefixes)
        )

    def activate_before_optimizer_v1(self,model:nn.Module)->tuple[str,...]:
        """Load prior phase state, then call this, then construct a fresh optimizer.

        Explicitly changes requires_grad; NEVER invoke with an already-live
        optimizer. The stage runner must verify a weights-only handoff first.
        """
        self.validate()
        if not isinstance(model,nn.Module):
            raise TypeError("RSS_VNEXT_PRODUCT_PHASE_MODEL_INVALID")
        named=list(model.named_parameters())
        if not named:
            raise ValueError("RSS_VNEXT_PRODUCT_PHASE_EMPTY_MODEL")
        owned={name for name,_ in named if self._authorized(name)}
        if not owned or any(
            not any(n.startswith(prefix) for n in owned)
            for prefix in self.required_gradient_prefixes
        ):
            raise ValueError("RSS_VNEXT_PRODUCT_PHASE_REQUIRED_OWNER_NOT_PRESENT")
        for name,parameter in named:
            parameter.requires_grad_(name in owned)
            parameter.grad=None
        self.assert_active_trainable_owners(model)
        return tuple(name for name,_ in named if name in owned)

    def assert_active_trainable_owners(self,model:nn.Module)->None:
        self.validate()
        if not isinstance(model,nn.Module):
            raise TypeError("RSS_VNEXT_PRODUCT_PHASE_MODEL_INVALID")
        live={n for n,p in model.named_parameters() if p.requires_grad}
        if not live:
            raise ValueError("RSS_VNEXT_PRODUCT_PHASE_NO_ACTIVE_OWNERS")
        if self.base_color_enabled and not any(n.startswith("graphics_base_color.") for n in live):
            raise ValueError("RSS_VNEXT_PRODUCT_PHASE_BASE_COLOR_OWNER_NOT_TRAINABLE")
        if any(not self._authorized(n) for n in live):
            raise ValueError("RSS_VNEXT_PRODUCT_PHASE_UNAUTHORIZED_TRAINABLE_OWNER")
        if any(
            not any(n.startswith(prefix) for n in live)
            for prefix in self.required_gradient_prefixes
        ):
            raise ValueError("RSS_VNEXT_PRODUCT_PHASE_REQUIRED_OWNER_NOT_TRAINABLE")

    def assert_qualified_optimizer(self,model:nn.Module,optimizer:Optimizer)->str:
        self.assert_active_trainable_owners(model)
        binding=qualify_rss_vnext_optimizer_ownership_v1(model,optimizer)
        if optimizer.state:
            raise ValueError("RSS_VNEXT_PRODUCT_PHASE_OPTIMIZER_MOMENTS_NOT_FRESH")
        return binding.binding_sha256

    def expected_gradient_prefixes_for_product_result_v1(
        self,result,*,sparse:bool,
    )->tuple[str,...]:
        """Loss-only sparse gradient obligations, never a parameter freeze."""
        self.validate()
        if type(sparse) is not bool:
            raise TypeError("RSS_VNEXT_PRODUCT_PHASE_SPARSE_FLAG_INVALID")
        native_active=getattr(result,"native_mira_independent_loss",None) is not None
        if native_active and self.schema!=NATIVE_MIRA_SCHEMA:
            raise RuntimeError("RSS_VNEXT_NATIVE_MIRA_OWNER_UNAUTHORIZED")
        if getattr(result,"component_recovery_reason",""):
            if self.stage!="MSTAR_GEOMETRY_BOOTSTRAP" or getattr(result,"seeded_tessa_loss",None) is not None:
                raise RuntimeError("RSS_VNEXT_PRODUCT_PHASE_COMPONENT_RECOVERY_DOMAIN")
            return ("iris.",)+(
                NATIVE_PREFIX_OWNERS if getattr(result,"native_axis_prefix_loss",None) is not None else ())+(
                NATIVE_MIRA_OWNERS if native_active else ())
        if self.schema in (PREFIX_SCHEMA,NATIVE_MIRA_SCHEMA):
            # Every opt-in early batch has an admitted native prefix.
            # A rejected/missing teacher cannot silently become geometry-only.
            if getattr(result,"native_axis_prefix_loss",None) is None:
                raise RuntimeError("RSS_VNEXT_NATIVE_PREFIX_OWNER_LOSS_REQUIRED")
            required=tuple(p for p in self.required_gradient_prefixes
                           if native_active or p not in NATIVE_MIRA_OWNERS)
            if not sparse:
                return required
            graphics=any(getattr(result,k,None) is not None for k in (
                "graphics_source_rgb_loss","realsas_joint_slrm_loss",
                "product_mstar_pose_raster_loss"))
            return tuple(p for p in required
                         if p!="graphics." or graphics)
        if not sparse:
            return self.required_gradient_prefixes
        parts=getattr(result,"product_axis_mira_parts",None) or {}
        axis=getattr(result,"product_axis_mira_loss",None) is not None
        mira=any(parts.get(key) is not None for key in (
            "skin","source_skin_kl","source_r3_skin","chain_skin","hard_skin","posed","dynamic",
        ))
        graphics=any(
            getattr(result,key,None) is not None for key in (
                "graphics_source_rgb_loss",
                "realsas_joint_slrm_loss",
                "product_mstar_pose_raster_loss",
            )
        )
        exclusions=set()
        if not axis:
            exclusions.add("axis.")
        if not mira:
            exclusions.update(("mira.","mira.spatial_decoder."))
        if not graphics:
            exclusions.add("graphics.")
        expected=tuple(
            p for p in self.required_gradient_prefixes if p not in exclusions
        )
        if not expected:
            raise RuntimeError("RSS_VNEXT_PRODUCT_PHASE_SPARSE_NO_GEOMETRY_OWNER")
        return expected


    def assert_gradient_owners_after_backward(
        self,model:nn.Module,*,
        expected_prefixes:tuple[str,...]|None=None,
    )->None:
        """Expect gradients only for independently admitted batch objectives.

        The optimizer/stage-owned parameter SET remains unchanged: E3-E5
        still train the single carrier. A sparse asset with no qualified
        source skin cannot be required to produce MIRA gradient; otherwise
        UNKNOWN teacher fields silently force false training failures.
        Requested prefixes must be a strict source-qualified subset of the
        stage's immutable policy, not arbitrary names supplied by callers.
        """
        expected=(
            self.required_gradient_prefixes
            if expected_prefixes is None else expected_prefixes
        )
        if (
            type(expected) is not tuple or not expected
            or len(set(expected))!=len(expected)
            or not set(expected).issubset(self.required_gradient_prefixes)
        ):
            raise ValueError("RSS_VNEXT_PRODUCT_PHASE_SPARSE_GRADIENT_DOMAIN")
        self.assert_active_trainable_owners(model)
        for prefix in expected:
            live=[p.grad for n,p in model.named_parameters()
                  if n.startswith(prefix) and p.requires_grad]
            if not any(grad is not None for grad in live):
                raise RuntimeError(
                    "RSS_VNEXT_PRODUCT_PHASE_EXPECTED_GRADIENT_MISSING:"+prefix
                )
            if any(
                grad is not None
                and (grad.is_sparse or not bool(torch.isfinite(grad).all()))
                for grad in live
            ):
                raise RuntimeError(
                    "RSS_VNEXT_PRODUCT_PHASE_GRADIENT_NONFINITE:"+prefix
                )


__all__=[
    "SCHEMA","PREFIX_SCHEMA","PREFIX_STAGES","NATIVE_PREFIX_OWNERS",
    "PHASES","PROTECTED","STAGE_REQUIRED_GRADIENTS",
    "ProductSeededPhaseOwnerPolicyV1",
]
