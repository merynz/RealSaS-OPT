from __future__ import annotations

"""RSS.vNext: shared neural character computation graph (proposal-only).

All experts read the SAME live scene state. This is not a serial set of
independent scene interpreters. The bounded Compiler, not this model, alone
qualifies canonical mesh and component identities, rig, skin and runtime-control authority. Editable drawables are NOT a learned or released product unit.

FRONT/BACK are the ONLY source observations. Auxiliary 6/8 latent hypotheses
are explicitly predicted and are never appended to the observed image bank.
"""

import math
from dataclasses import replace
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from models.iris.vnext.scene_core_v1 import IRISVNextSceneCoreV1
from models.iris.vnext.coordinate_contract_v1 import (
    TRIPLANE_ADDRESS_CHANNELS_V1, triplane_addressed_scene_tokens_v1,
)
from models.tessa.v31.model_v31 import TESSAStructuralizerV31
from models.axis.rig_program_model_v6 import (
    AXISRigProgramModelV6,
    AXISSequenceV6,
    RigTokenKindV6,
)
from models.mira.skin_fsq_codec_v6 import MIRASkinFSQCodecV6, MIRASkinFSQCodecConfig
from models.tessa.v2.generation_v2 import TESSAGrammarStateV2
from .animation_ready_mesh import (
    RSSvNextAnimationReadyMesh, RSSvNextStructuralMeshCandidate,
    _normals_indexed,
)
from .tessa_incremental_decode_v1 import decode_next_token_v1
from .attachment_face_correspondence_v1 import RSSvNextSocketFaceCorrespondenceHeadV1
from .product_open_pin_vertex_head_v1 import OpenPinVertexHeadV1
from .dynamic_refinement import RSSvNextDynamicRefinement, RSSvNextDynamicRefinementConfig
from .semantic_structure import RSSvNextGenericRegionStructure
from .early_semantic_field import RSSvNextEarlySemanticField
from .source_ray_evidence import sample_front_back_source_rays
from .skin_query_field import RSSvNextJointSkinQueryField
from .multiview_construction import (
    canonical_novel_camera_ring, RSSvNextViewFieldRenderer,
)
from .semantic_geometry_prior import (
    RSSvNextSemanticLayerSpec, semantic_equivalent_signed_field,
)
from .component_conditioned_udf_v1 import RSSvNextComponentConditionedUDFV1
from .surface_topology_context_v1 import iris_surface_incidence_v1
from .surface_mechanics_context_v1 import RSSvNextSurfaceMechanicsContextV1
from .layered_iris_seed_v1 import make_layered_iris_seed_v1
from .product_hybrid_open_seed_v1 import (
    ProductHybridOpenM0PolicyV1, propose_product_hybrid_open_m0_v1,
)
from .tessa_seeded_surface_v1 import (
    TESSASeededSurfaceV1, tessa_seed_from_flexicubes_v1,
    tessa_adaptive_split_edges_v1,
)
from .flexicubes_surface_evidence import (
    RSSvNextFlexiCubesEvidenceBridge,
    RSSvNextFlexiCubesSurfaceEvidence,
)
from .motion_aware_topology_learning import (
    RSSvNextMotionCourt, RSSvNextTopologyPreferenceConfig,
    RSSvNextTopologyPreferenceResult,
    topology_candidate_log_probs, source_relative_topology_preference_loss,
)

from .contracts import RSSvNextConfig, RSSvNextOutput, RSSvNextSceneState


class RSSvNextFrozenDINOv2(nn.Module):
    """Frozen DINOv2 ViT-L/14 + four registers, with two original source views.

    The source 1024px RGBA observations are NEVER modified or reclassified as
    synthetic views. Just as StdGEN decouples high-res generation from S-LRM
    encoding, the frozen ViT receives a deterministic 448px white-matted
    image while downstream source observations remain full-resolution.
    Three-stage training and inference use the same adapter and interpolation.
    """

    architecture_id = "RSS.vNext.Vision.DINOv2-L14-Reg4.TwoView.448.v1"
    feature_dim = 1024
    patch_size = 14
    num_register_tokens = 4
    vision_side = 448
    token_count = (vision_side // patch_size) ** 2

    def __init__(self, model_path: str, *, expected_dim: int = 1024) -> None:
        super().__init__()
        if expected_dim != self.feature_dim or not isinstance(model_path, str) or not model_path.strip():
            raise ValueError("RSS_VNEXT_LARGE_REGISTERED_VISION_CONFIG_INVALID")
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise RuntimeError("RSS_VNEXT_TRANSFORMERS_REQUIRED") from exc
        # Never fetch from the network or silently initialize a random model.
        self.backbone = AutoModel.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False,
        )
        cfg = self.backbone.config
        expected = {
            "model_type": "dinov2_with_registers",
            "hidden_size": 1024,
            "patch_size": 14,
            "num_register_tokens": 4,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "num_channels": 3,
        }
        if any(getattr(cfg, key, None) != value for key, value in expected.items()):
            raise RuntimeError("RSS_VNEXT_LARGE_REGISTERED_BACKBONE_ARCHITECTURE_DRIFT")
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None],
            persistent=False,
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None],
            persistent=False,
        )
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.expected_dim = self.feature_dim

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, rgba: Tensor) -> tuple[Tensor, Tensor]:
        if rgba.ndim != 5 or rgba.shape[1:3] != (2, 4):
            raise ValueError("RSS_VNEXT_DINO_EXPECTS_TWO_RGBA")
        return self.forward_variable_views(rgba)

    def forward_variable_views(self, rgba: Tensor) -> tuple[Tensor, Tensor]:
        if rgba.ndim != 5 or rgba.shape[1] not in (1, 2, 6) or rgba.shape[2] != 4:
            raise ValueError("RSS_VNEXT_REALSAS_DINO_EXPECT_ONE_TWO_OR_SIX_RGBA")
        if (
            not torch.is_floating_point(rgba) or not bool(torch.isfinite(rgba).all())
            or bool(((rgba < 0) | (rgba > 1)).any())
        ):
            raise ValueError("RSS_VNEXT_DINO_RGBA_NUMERIC_INVALID")
        b, v, _, h, w = rgba.shape
        if h < 64 or w < 64 or h != w:
            raise ValueError("RSS_VNEXT_DINO_SQUARE_SOURCE_REQUIRED")
        # White-matte at native resolution, THEN downsample: preserves alpha
        # edges without bleeding transparent RGB into the visible image.
        rgb, alpha = rgba[:, :, :3], rgba[:, :, 3:4]
        matted = rgb * alpha + (1.0 - alpha)
        source = matted.reshape(b * v, 3, h, w)
        if h != self.vision_side:
            source = F.interpolate(
                source, size=(self.vision_side, self.vision_side),
                mode="bicubic", align_corners=False, antialias=True,
            ).clamp_(0.0, 1.0)
        x = (source - self.mean) / self.std
        with torch.no_grad():
            hidden = self.backbone(pixel_values=x).last_hidden_state
        n = self.token_count
        # HF DINOv2-with-registers order is CLS, four register tokens, patches.
        if hidden.shape != (b * v, 1 + self.num_register_tokens + n, self.feature_dim):
            raise RuntimeError("RSS_VNEXT_DINO_REGISTER_PATCH_TOKEN_COUNT_DRIFT")
        patches = hidden[:, 1 + self.num_register_tokens:]
        xy = _xy_grid(
            self.vision_side // self.patch_size,
            self.vision_side // self.patch_size,
            rgba.device, rgba.dtype,
        )
        return (
            patches.reshape(b, v, n, self.feature_dim),
            xy[None, None].expand(b, v, -1, -1),
        )

def _xy_grid(h: int, w: int, device, dtype) -> Tensor:
    yy = (torch.arange(h, device=device, dtype=dtype) + 0.5) * (2.0 / h) - 1
    xx = (torch.arange(w, device=device, dtype=dtype) + 0.5) * (2.0 / w) - 1
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    return torch.stack((gx, gy), dim=-1).reshape(h * w, 2)


class RSSvNextPatchEncoderForTests(nn.Module):
    """Small trainable smoke-test encoder; NOT a validated product backbone."""

    def __init__(self, output_dim: int = 32, patch_size: int = 4):
        super().__init__()
        self.patch = nn.Conv2d(4, output_dim, kernel_size=patch_size, stride=patch_size)
        self.patch_size = patch_size

    def forward(self, rgba: Tensor) -> tuple[Tensor, Tensor]:
        if rgba.ndim != 5 or rgba.shape[1:3] != (2,4):
            raise ValueError("RSS_VNEXT_TEST_PATCH_INPUT_INVALID")
        return self.forward_variable_views(rgba)

    def forward_variable_views(self, rgba: Tensor) -> tuple[Tensor, Tensor]:
        if rgba.ndim != 5 or rgba.shape[1] not in (1,2,6) or rgba.shape[2] != 4:
            raise ValueError("RSS_VNEXT_REALSAS_PATCH_VIEW_COUNT_INVALID")
        b, v, c, h, w = rgba.shape
        if h % self.patch_size or w % self.patch_size:
            raise ValueError("RSS_VNEXT_TEST_PATCH_INPUT_INVALID")
        x = self.patch(rgba.reshape(b * v, c, h, w))
        hp, wp = x.shape[-2:]
        tokens = x.flatten(2).transpose(1, 2).reshape(b, v, hp * wp, -1)
        return tokens, _xy_grid(hp, wp, rgba.device, rgba.dtype)[None, None].expand(b, v, -1, -1)


class RSSvNextAuxiliaryViewLatents(nn.Module):
    """Predicted latent hypotheses, never an additional source-image view."""

    def __init__(self, input_dim: int, count: int, heads: int):
        super().__init__()
        if count not in (4, 6):
            raise ValueError("RSS_VNEXT_AUX_LATENT_COUNT_INVALID")
        self.queries = nn.Parameter(torch.randn(count, input_dim) / math.sqrt(input_dim))
        self.attn = nn.MultiheadAttention(input_dim, heads, batch_first=True)
        self.target_camera_embed = nn.Sequential(
            nn.LayerNorm(13), nn.Linear(13, input_dim),
        )
        self.norm = nn.LayerNorm(input_dim)
        self.uncertainty = nn.Linear(input_dim, 1)

    def forward(
        self, observed_tokens: Tensor, target_cameras: Tensor,
    ) -> tuple[Tensor, Tensor]:
        b, v, t, d = observed_tokens.shape
        if v != 2:
            raise ValueError("RSS_VNEXT_AUX_REQUIRES_TWO_OBSERVATIONS")
        if target_cameras.shape != (b, self.queries.shape[0], 13):
            raise ValueError("RSS_VNEXT_AUX_TARGET_CAMERA_REQUIRED")
        source = observed_tokens.reshape(b, 2 * t, d)
        # Each latent is camera-conditioned. Predicted latents never become
        # observed images or privileged rays.
        q = self.queries[None].expand(b, -1, -1) + self.target_camera_embed(
            target_cameras,
        )
        out, _ = self.attn(q, source, source, need_weights=False)
        latents = self.norm(q + out)
        return latents, self.uncertainty(latents).clamp(-8, 4)


from .sparse_skin_support_v1 import sparse_skin_support_v1
from .hierarchical_skin_field_v1 import (
    RSSvNextLearnedChainMixtureV1, axis_joint_group_ids_v1,
)
from .humanoid_reciprocal_skin_v1 import (
    HumanoidReciprocalChainBoneSkinV1,
    axis_joint_geometry_v1,
    surface_bone_segment_geodesic_v1,
    surface_bone_geodesic_for_policy_v1,
    axis_joint_rest_from_sequence_v1,
    ExactGeodesicReplayWorkspaceV1,
)
from .humanoid_semantic_auxiliary_v1 import HumanoidAuxiliarySemanticFieldV1
from .humanoid_auxiliary_joint_owner_v1 import HumanoidAuxiliaryJointOwnerHeadV1
from .humanoid_label_aware_grounding_v1 import HumanoidLabelAwareAuxiliaryGrounderV1
from .humanoid_body_template_alignment_v1 import (
    HumanoidBodyTemplateAlignerV1, HumanoidBodyTemplateV1,
)


class RSSvNextSkinCoupler(nn.Module):
    """Differentiable causal *hard* FSQ tokens coupled to local surface H.

    Joint and SkinCode positions are read from the SAME AXIS causal sequence.
    For predicting a skin code, use logits at the PRECEDING token position:
    consuming the label at its own input position would leak teacher codes.
    """

    def __init__(self, cfg: RSSvNextConfig):
        super().__init__()
        self.cfg = cfg
        self.codec = MIRASkinFSQCodecV6(MIRASkinFSQCodecConfig(
            vertex_feature_dim=cfg.iris.local_feature_dim + 3,
            joint_feature_dim=cfg.control_hidden_dim,
            hidden_dim=cfg.skin_hidden_dim,
            tokens_per_joint=cfg.skin_tokens_per_joint,
            levels=cfg.skin_fsq_levels,
        ))
        from .experts.mira.native_dual_relation_v1 import NativeDualRelationV1
        self.native_dual_relation = (NativeDualRelationV1(cfg.iris.local_feature_dim,
            cfg.control_hidden_dim, chunk=min(cfg.skin_query_chunk,256))
            if cfg.skin_decoder_mode == "NATIVE_DUAL_RELATION_V1" else None)
        vocab = self.codec.quantizer.vocab_size
        with torch.no_grad():
            book = self.codec.quantizer.token_ids_to_codes(torch.arange(vocab))
        self.register_buffer("codebook", book, persistent=False)
        self.spatial_decoder = RSSvNextJointSkinQueryField(
            vertex_feature_dim=cfg.iris.local_feature_dim,
            joint_feature_dim=cfg.control_hidden_dim,
            code_dim=self.codec.config.latent_dim,
            tokens_per_joint=cfg.skin_tokens_per_joint,
            hidden_dim=cfg.skin_hidden_dim,
            heads=cfg.skin_query_heads,
            max_query_chunk=cfg.skin_query_chunk,
        )
        self.chain_mixture = (
            RSSvNextLearnedChainMixtureV1(
                vertex_feature_dim=cfg.iris.local_feature_dim+3,
                joint_feature_dim=cfg.control_hidden_dim,
                hidden_dim=cfg.skin_hidden_dim,
            ) if cfg.skin_group_mixture_policy
            == "AXIS_CAUSAL_CHAIN_LEARNED_MIXTURE_V1" else None
        )
        from .hierarchical_skeleton_encoder_v1 import HierarchicalSkeletonEncoderV1
        self.skeleton_context = (
            HierarchicalSkeletonEncoderV1(cfg.control_hidden_dim,
                allow_forest=cfg.material_domain_policy=="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8")
            if cfg.skeleton_context_policy == "JOINT_CHAIN_PART_V1" else None
        )
        reciprocal_skin = (
            HumanoidReciprocalChainBoneSkinV1(
                vertex_feature_dim=cfg.iris.local_feature_dim+3,
                joint_feature_dim=cfg.control_hidden_dim,
                hidden_dim=cfg.skin_hidden_dim,
                coarse_rounds=4,fine_rounds=8,
                chunk=cfg.skin_query_chunk,
            ) if cfg.uses_reciprocal_skin else None
        )
        # Preserve exact archived parameter keys only for historical configurations.
        if cfg.skin_group_mixture_policy == "HUMANOID_TAILORRIG_RECIPROCAL_GEODESIC_V1":
            self.add_module("tailorrig_hierarchical", reciprocal_skin)
        else:
            self.add_module("reciprocal_skin", reciprocal_skin)

    def native_dual_fit_v1(self, context, xyz, joints, pivots, parents, source_skin,
                          indices, values, mass):
        """Actual native owner. Source W enters the encoder and loss only."""
        if self.native_dual_relation is None:
            raise ValueError("MIRA_NATIVE_DUAL_POLICY_REQUIRED")
        from .mira_sparse_source_fsq_v1 import sparse_source_influence_fsq_latents_v1
        if (source_skin.shape!=(context.shape[1],joints.shape[1]) or indices.shape!=values.shape
                or indices.shape[0]!=context.shape[1] or indices.dtype!=torch.long
                or bool(((indices<0)|(indices>=joints.shape[1])).any())):
            raise ValueError("MIRA_NATIVE_DUAL_SOURCE_ADDRESS")
        # Exact same native W drives FSQ and dual encoding; never accept
        # independently reordered or inconsistent sparse supervision.
        reconstructed=torch.zeros_like(source_skin).scatter_add_(1,indices,values.to(source_skin))
        if not torch.equal(reconstructed,source_skin):
            raise ValueError("MIRA_NATIVE_DUAL_SOURCE_WEIGHT_DRIFT")
        latent=sparse_source_influence_fsq_latents_v1(self.codec,indices[None],values[None],
            torch.cat((context,xyz),-1),joints,surface_vertex_mass=mass)
        codes,ids,hard=self.codec.quantizer(latent)
        quant=F.mse_loss(torch.tanh(latent),hard.detach())
        return self.native_dual_relation.fit(context[0],xyz[0],joints[0],pivots,
            parents,codes[0],source_skin,ids,quant)

    def decode_native_dual_skin_v1(self, context, xyz, joints, pivots, parents,
                                  token_ids, vertex_latent, joint_latent):
        """Source-free replay on the exact indexed native address domain."""
        if self.native_dual_relation is None:
            raise ValueError("MIRA_NATIVE_DUAL_POLICY_REQUIRED")
        if (token_ids.dtype!=torch.long or token_ids.shape!=(len(joints),4)
                or bool(((token_ids<0)|(token_ids>=len(self.codebook))).any())):
            raise ValueError("MIRA_NATIVE_DUAL_TOKEN_ADDRESS")
        codes=self.codec.quantizer.token_ids_to_codes(token_ids).to(joints)
        return self.native_dual_relation.replay(context,xyz,joints,pivots,parents,
            codes,vertex_latent,joint_latent)

    @property
    def hierarchical_skin(self):
        return self._modules.get("reciprocal_skin", self._modules.get("tailorrig_hierarchical"))


    def _skin_group_weights_v1(
        self, *, joint_logits: Tensor,
        vertex_features: Tensor, joint_features: Tensor,
        joint_group_ids: Tensor, vertex_xyz: Tensor,
        faces: Tensor | None, joint_xyz: Tensor | None,
        joint_parents: tuple[int,...] | None,
        geodesic_workspace: ExactGeodesicReplayWorkspaceV1 | None = None,
    ) -> Tensor:
        if self.native_dual_relation is not None:
            raise ValueError("MIRA_NATIVE_DUAL_LEGACY_GROUP_ROUTE_FORBIDDEN")
        if self.cfg.skin_group_mixture_policy=="AXIS_CAUSAL_CHAIN_LEARNED_MIXTURE_V1":
            if self.chain_mixture is None:
                raise RuntimeError("RSS_VNEXT_MIRA_CHAIN_MIXTURE_MISSING")
            return self.chain_mixture(
                joint_logits=joint_logits,
                vertex_features=vertex_features,
                joint_features=joint_features,
                joint_group_ids=joint_group_ids,
            )
        if (
            self.hierarchical_skin is None or faces is None
            or joint_xyz is None or joint_parents is None
            or joint_xyz.shape!=(joint_logits.shape[1],3)
        ):
            raise ValueError("RSS_VNEXT_RECIPROCAL_MSTAR_GEODESIC_INPUT_REQUIRED")
        allow_forest=self.cfg.material_domain_policy=="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
        if geodesic_workspace is None:
            geodesic,components=surface_bone_geodesic_for_policy_v1(
                policy=self.cfg.surface_geodesic_policy,vertex_xyz=vertex_xyz,faces=faces,joint_xyz=joint_xyz,
                joint_parents=joint_parents,return_component_ids=True,allow_forest=allow_forest,
            )
        else:
            if type(geodesic_workspace) is not ExactGeodesicReplayWorkspaceV1:
                raise TypeError("RSS_VNEXT_MIRA_GEODESIC_WORKSPACE_TYPE")
            geodesic,components=geodesic_workspace.evaluate(
                policy=self.cfg.surface_geodesic_policy,vertex_xyz=vertex_xyz,faces=faces,joint_xyz=joint_xyz,
                joint_parents=joint_parents,allow_forest=allow_forest,
            )
        from .skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
        surface_mass=tessa_vertex_surface_mass_v1(vertex_xyz[None],faces)[0]
        if self.skeleton_context is not None:
            # Raw causal joint hidden states stay unchanged for FSQ, DynamicRefine
            # and exported replay. Both decoder paths apply this same context once.
            joint_features=self.skeleton_context(joint_features[None],joint_parents,joint_group_ids)[0]
        return self.hierarchical_skin(
            joint_logits=joint_logits,
            vertex_features=vertex_features,
            joint_features=joint_features,
            joint_group_ids=joint_group_ids,
            bone_geodesic=geodesic,
            vertex_component_ids=components,vertex_mass=surface_mass,
        )

    def forward(
        self,
        local_features: Tensor,
        vertex_xyz: Tensor,
        axis_hidden: Tensor,
        skin_code_logits: Tensor,
        sequence: AXISSequenceV6,
        *,
        vertex_normals: Tensor | None = None,
        faces: Tensor | None = None,
        return_dense_weights: bool = False,
        geodesic_workspace: ExactGeodesicReplayWorkspaceV1 | None = None,
        use_emitted_skin_codes: bool = False,
        canonical_adapter=None,
    ) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.native_dual_relation is not None:
            raise ValueError("MIRA_NATIVE_DUAL_GENERATED_LATENT_ABI_PENDING")
        # Teacher forcing must predict code IDs; an independent rollout
        # must decode the IDs actually emitted by the deployed generator.
        if type(use_emitted_skin_codes) is not bool:
            raise ValueError("RSS_VNEXT_SKIN_EMITTED_CODE_POLICY")
        if type(return_dense_weights) is not bool:
            raise ValueError("RSS_VNEXT_MIRA_DENSE_LOSS_POLICY_INVALID")
        if local_features.shape[:2] != vertex_xyz.shape[:2]:
            raise ValueError("RSS_VNEXT_SKIN_VERTEX_DOMAIN_DRIFT")
        if axis_hidden.shape[:2] != sequence.kind_ids.shape:
            raise ValueError("RSS_VNEXT_SKIN_CONTROL_DOMAIN_DRIFT")
        b, n, _ = local_features.shape
        joint_rows = []
        code_rows = []
        emitted_code_rows = []
        t = self.cfg.skin_tokens_per_joint
        for bi in range(b):
            kinds = sequence.kind_ids[bi]
            valid = sequence.attention_mask[bi].bool()
            joint_pos = torch.where(valid & (kinds == int(RigTokenKindV6.JOINT)))[0]
            skin_pos = torch.where(valid & (kinds == int(RigTokenKindV6.SKIN_CODE)))[0]
            j = int(joint_pos.numel())
            if j < 1 or int(skin_pos.numel()) != j * t or bool((skin_pos == 0).any()):
                raise ValueError("RSS_VNEXT_SKIN_CAUSAL_GRAMMAR_INCOMPLETE")
            if bool((joint_pos == 0).any()):
                raise ValueError("RSS_VNEXT_SKIN_JOINT_PREDICTION_POSITION_INVALID")
            # Predict each joint from the preceding causal state, never the
            # current ground-truth joint embedding.
            joint_rows.append(axis_hidden[bi, joint_pos - 1])
            # Prediction at k-1 targets code at k: never use current GT token.
            code_rows.append(skin_code_logits[bi, skin_pos - 1].reshape(j, t, -1))
            if use_emitted_skin_codes:
                ids=sequence.skin_code_ids[bi,skin_pos].reshape(j,t)
                if (ids.dtype!=torch.long or ids.device!=skin_code_logits.device
                    or bool(((ids<0)|(ids>=self.codebook.shape[0])).any())):
                    raise ValueError("RSS_VNEXT_SKIN_EMITTED_CODE_ADDRESS")
                emitted_code_rows.append(ids)

        max_j = max(x.shape[0] for x in joint_rows)
        if self.hierarchical_skin is not None:
            from .humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
            # Reject oversize actual joint/vertex domains BEFORE spatial
            # pair query allocates dense logits, not after in Dijkstra.
            for row in joint_rows:
                qualify_humanoid_skin_capacity_v1(
                    vertex_count=n,joint_count=int(row.shape[0]),
                )
        weight_rows = []
        dense_rows = []
        mask_rows = []
        vfeat = torch.cat((local_features, vertex_xyz), dim=-1)
        vertex_state = (
            self.codec.vertex_decode(vfeat)
            if self.cfg.skin_decoder_mode == "DOT_PRODUCT_BASELINE" else None
        )
        for bi, (jstate, codes) in enumerate(zip(joint_rows, code_rows)):
            # Soft expected codes are NOT the product's actual discrete IDs.
            # In teacher forcing, use the student's causal argmax, never
            # the GT code payload. In free-running inference/rollout, the
            # generated event stream is authoritative for candidate IDs:
            # a full-prefix rescore (dropout/KV rounding) cannot change it.
            probabilities = torch.softmax(codes.float(), dim=-1)
            soft_codes = probabilities @ self.codebook.float()
            hard_ids = (emitted_code_rows[bi] if use_emitted_skin_codes
                        else codes.argmax(dim=-1))
            hard_codes = self.codebook[hard_ids]
            # Forward is exactly hard_codes; d/dlogits flows through
            # soft_codes. This avoids a soft train / hard release gap.
            hard_ste = (
                hard_codes + (soft_codes - soft_codes.detach())
            ).to(dtype=jstate.dtype)
            if self.cfg.skin_decoder_mode == "POINT_QUERY_CROSS_ATTENTION":
                mask = torch.ones(
                    (1, jstate.shape[0]), device=jstate.device, dtype=torch.bool,
                )
                queried = self.spatial_decoder(
                    local_features[bi:bi+1], vertex_xyz[bi:bi+1],
                    jstate[None],
                    hard_ste.reshape(
                        1, jstate.shape[0], self.cfg.skin_tokens_per_joint,
                        self.codec.config.latent_dim,
                    ),
                    mask,
                    vertex_normals=(
                        None if vertex_normals is None
                        else vertex_normals[bi:bi+1]
                    ),
                    return_weights=False,
                )
                logits = queried.unnormalized_logits[0]
            else:
                assert vertex_state is not None
                joint_state = (
                    self.codec.joint_decode(jstate)
                    + self.codec.code_decode(hard_ste.flatten(1))
                )
                logits = torch.matmul(
                    vertex_state[bi], joint_state.transpose(0, 1),
                ) / math.sqrt(self.codec.config.hidden_dim)
                logits = logits + self.codec.bias_head(joint_state).flatten()[None, :]
            # Independently learned group gate: NOT a chain-sum loss over
            # existing flat skin. Source-only chain teacher is not a feature;
            # the exact AXIS causal CHAIN events are the sole group address.
            joint_group_ids=axis_joint_group_ids_v1(sequence,batch_index=bi)
            source_joint_xyz=None
            source_joint_parents=None
            if self.hierarchical_skin is not None:
                source_joint_xyz,source_joint_parents=(
                    axis_joint_rest_from_sequence_v1(
                        sequence,self.cfg.axis_config(),batch_index=bi,
                    )
                )
            if canonical_adapter is not None and source_joint_xyz is not None:
                from .material_canonical_frame_v1 import CanonicalGridAdapterV1
                if not isinstance(canonical_adapter,CanonicalGridAdapterV1) or b!=1:
                    raise ValueError("MATERIAL_GENERATED_MIRA_ADAPTER_DOMAIN")
                if bool((source_joint_xyz.abs()>1+1e-9).any()):
                    raise ValueError("MATERIAL_GENERATED_MIRA_GRID_SUPPORT_HOLD")
                source_joint_xyz=canonical_adapter.to_anatomical(source_joint_xyz).to(vertex_xyz)
            weights=self._skin_group_weights_v1(
                joint_logits=logits,
                vertex_features=vfeat[bi],
                joint_features=jstate,
                joint_group_ids=joint_group_ids,
                vertex_xyz=vertex_xyz[bi],
                faces=faces,
                joint_xyz=source_joint_xyz,
                joint_parents=source_joint_parents,
                geodesic_workspace=geodesic_workspace,
            )
            # Source KL is measured on the continuous distribution before
            # sparse hard export. Never calculate KL on a hard zero-influence
            # row and silently remove source-positive gradient support.
            if return_dense_weights:
                dense_rows.append(F.pad(
                    weights,(0,max_j-jstate.shape[0]),
                ))
            # Training forward is sparse EXACTLY as the product hard decoder.
            # Surrogate backward keeps missing source-positive joints trainable.
            weights=sparse_skin_support_v1(
                weights,
                max_influences=self.cfg.skin_max_influences,
                straight_through=True,
            )
            weight_rows.append(F.pad(weights, (0, max_j - jstate.shape[0])))
            mask_rows.append(torch.arange(max_j, device=jstate.device) < jstate.shape[0])
        joint_rows_padded = [
            F.pad(x, (0, 0, 0, max_j - x.shape[0])) for x in joint_rows
        ]
        output=(
            torch.stack(weight_rows),
            torch.stack(mask_rows),
            torch.stack(joint_rows_padded),
        )
        if return_dense_weights:
            return (*output,torch.stack(dense_rows))
        return output

    def decode_discrete_skin_v1(
        self,
        local_features: Tensor,
        vertex_xyz: Tensor,
        joint_hidden: Tensor,
        skin_code_ids: Tensor,
        *,
        vertex_normals: Tensor | None = None,
        joint_group_ids: Tensor | None = None,
        faces: Tensor | None = None,
        joint_xyz: Tensor | None = None,
        joint_parents: Tensor | None = None,
        geodesic_workspace: ExactGeodesicReplayWorkspaceV1 | None = None,
    ) -> Tensor:
        """Replay the EXACT generated FSQ IDs with the embedded MIRA decoder.

        This is a separate executable candidate from the differentiable
        expected-code training path. It is not a parity claim, a source truth
        or canonical Skin authority. The decoded array has exact mesh-vertex
        and causal joint order; the unified checkpoint owns the decoder.
        """
        if self.native_dual_relation is not None:
            raise ValueError("MIRA_NATIVE_DUAL_LEGACY_FSQ_ONLY_REPLAY_FORBIDDEN")
        if local_features.ndim != 3:
            raise ValueError("RSS_VNEXT_DISCRETE_SKIN_VERTEX_RANK")
        b, v, h = local_features.shape
        if (
            vertex_xyz.shape != (b, v, 3)
            or h != self.cfg.iris.local_feature_dim
            or joint_hidden.ndim != 3
            or joint_hidden.shape[0] != b
            or joint_hidden.shape[2] != self.cfg.control_hidden_dim
            or not b or not v or not joint_hidden.shape[1]
        ):
            raise ValueError("RSS_VNEXT_DISCRETE_SKIN_DOMAIN_DRIFT")
        j = joint_hidden.shape[1]
        if self.hierarchical_skin is not None:
            from .humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
            qualify_humanoid_skin_capacity_v1(vertex_count=v,joint_count=j)
        if (
            skin_code_ids.dtype != torch.long
            or skin_code_ids.shape != (b, j, self.cfg.skin_tokens_per_joint)
        ):
            raise ValueError("RSS_VNEXT_DISCRETE_SKIN_CODE_ADDRESS_DRIFT")
        if vertex_normals is not None and vertex_normals.shape != vertex_xyz.shape:
            raise ValueError("RSS_VNEXT_DISCRETE_SKIN_NORMAL_ADDRESS_DRIFT")
        if joint_group_ids is not None and (
            not isinstance(joint_group_ids,Tensor)
            or joint_group_ids.shape != (b,j)
            or joint_group_ids.dtype != torch.long
            or joint_group_ids.device != joint_hidden.device
            or bool((joint_group_ids < -1).any())
        ):
            raise ValueError("RSS_VNEXT_DISCRETE_SKIN_GROUP_ADDRESS_DRIFT")
        # Standalone research callers may omit causal CHAIN evidence.
        # The production replay court supplies IDs from serialized events.
        if joint_group_ids is None:
            joint_group_ids=torch.full(
                (b,j),-1,device=joint_hidden.device,dtype=torch.long,
            )
        tensors = (local_features, vertex_xyz, joint_hidden)
        if vertex_normals is not None:
            tensors += (vertex_normals,)
        if (
            len({x.device for x in tensors + (skin_code_ids,)}) != 1
            or len({x.dtype for x in tensors}) != 1
            or not all(bool(torch.isfinite(x).all()) for x in tensors)
        ):
            raise ValueError("RSS_VNEXT_DISCRETE_SKIN_NONFINITE_OR_DEVICE_DRIFT")
        # The quantizer checks token bounds; no clamping, re-encoding or
        # interpolation of discrete IDs is permitted at the Compiler boundary.
        codes = self.codec.quantizer.token_ids_to_codes(skin_code_ids).to(
            dtype=joint_hidden.dtype,
        )
        if self.cfg.skin_decoder_mode == "POINT_QUERY_CROSS_ATTENTION":
            if vertex_normals is None:
                raise ValueError("RSS_VNEXT_DISCRETE_SKIN_INDEXED_NORMALS_REQUIRED")
            mask = torch.ones((b, j), dtype=torch.bool, device=joint_hidden.device)
            logits = self.spatial_decoder(
                local_features, vertex_xyz, joint_hidden, codes, mask,
                vertex_normals=vertex_normals,return_weights=False,
            ).unnormalized_logits
        else:
            logits = self.codec.decode_code_logits_v1(
                codes,
                torch.cat((local_features, vertex_xyz), dim=-1),
                joint_hidden,
            )
        if self.hierarchical_skin is not None and (
            faces is None or joint_xyz is None or joint_parents is None
            or faces.ndim!=2 or faces.shape[-1]!=3
            or faces.dtype!=torch.long
            or joint_xyz.shape!=(b,j,3)
            or joint_parents.shape!=(b,j)
            or joint_parents.dtype!=torch.long
        ):
            raise ValueError("RSS_VNEXT_RECIPROCAL_REPLAY_JOINT_FACE_ABI")
        weights=torch.stack([
            self._skin_group_weights_v1(
                joint_logits=logits[bi],
                vertex_features=torch.cat(
                    (local_features[bi],vertex_xyz[bi]),dim=-1,
                ),
                joint_features=joint_hidden[bi],
                joint_group_ids=joint_group_ids[bi],
                vertex_xyz=vertex_xyz[bi],
                faces=faces,
                joint_xyz=(
                    None if joint_xyz is None else joint_xyz[bi]
                ),
                joint_parents=(
                    None if joint_parents is None else tuple(
                        int(x) for x in joint_parents[bi].tolist()
                    )
                ),
                geodesic_workspace=geodesic_workspace,
            ) for bi in range(b)
        ])
        # No dense softmax escapes into Compiler: same deterministic support
        # on source-teacher and embedded FSQ replay. Training hard-skin loss
        # still backpropagates into the spatial decoder via the STE branch.
        weights=sparse_skin_support_v1(
            weights,
            max_influences=self.cfg.skin_max_influences,
            straight_through=self.training and torch.is_grad_enabled(),
        )
        if (
            weights.shape != (b, v, j)
            or not bool(torch.isfinite(weights).all())
            or not bool(torch.allclose(
                weights.sum(dim=-1), torch.ones_like(weights[..., 0]),
                rtol=0.0, atol=1.e-5,
            ))
        ):
            raise RuntimeError("RSS_VNEXT_DISCRETE_SKIN_DECODER_RESULT_INVALID")
        return weights


class RSSvNextUnifiedCharacterModel(nn.Module):
    """One shared carrier and differentiably coupled expert computation graph."""

    architecture_id = "RSS.vNext.UnifiedCharacterCompiler.v1"

    @classmethod
    def new_busted_product_v2(
        cls, *, vision_encoder: nn.Module,
        config: RSSvNextConfig | None = None,
    ) -> "RSSvNextUnifiedCharacterModel":
        """Instantiate the actual unified TAMB/AXIS/MIRA product model.

        Historical checkpoints still load by their exact recorded config.
        A new product cannot silently select a generic SkinTokens model.
        """
        from .busted_humanoid_taxonomy_v2 import make_broad_humanoid_config_v2
        chosen = (
            RSSvNextConfig.for_busted_product_v2()
            if config is None else config
        )
        if chosen != make_broad_humanoid_config_v2(chosen):
            raise ValueError("BUSTED_PRODUCT_V2_UNIFIED_ARCHITECTURE_REQUIRED")
        return cls(chosen, vision_encoder=vision_encoder)

    def __init__(self, cfg: RSSvNextConfig, *, vision_encoder: nn.Module):
        super().__init__()
        cfg.validate()
        if vision_encoder is None:
            raise ValueError("RSS_VNEXT_IMAGE_ENCODER_REQUIRED")
        self.cfg = cfg
        self.vision = vision_encoder
        self.iris = IRISVNextSceneCoreV1(cfg.iris)
        h = cfg.iris.local_feature_dim
        # Semantic evidence is inferred BEFORE the 3D triplane is constructed;
        # learned priors act residually on image tokens, not as a replacement.
        self.early_semantics = RSSvNextEarlySemanticField(
            cfg.iris.image_token_dim, h, cfg.semantic_evidence_channels,
        )
        # Predicted normal maps inform 3D scene construction jointly with
        # predicted RGB; zero initialization preserves the legacy baseline.
        self.normal_condition_proj = nn.Linear(
            cfg.iris.image_token_dim, cfg.iris.image_token_dim, bias=False,
        )
        nn.init.zeros_(self.normal_condition_proj.weight)
        self.semantic_evidence_to_memory = nn.Linear(cfg.semantic_evidence_channels, h)
        # Shared semantic probabilities originate in H(x): same spatial
        # carrier for SDF, RGB/graphics, structural mesh and mechanics.
        self.presentation_role_head = nn.Sequential(
            nn.LayerNorm(h), nn.Linear(h, cfg.semantic_role_schema().count),
        )
        self.render_membership_head = (
            nn.Sequential(nn.LayerNorm(h),nn.Linear(h,3))
            if cfg.material_domain_policy=="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8" else None
        )
        self.presentation_roles_to_memory = nn.Linear(
            cfg.semantic_role_schema().count, h, bias=False,
        )
        self.udf = nn.Linear(h, 1)  # global nearest-surface distance; NOT cloth-specific
        # One H(x), exchangeable native-component hypotheses. Distinct from
        # semantic role: covering/body can contain OPEN and CLOSED components.
        self.component_udf = RSSvNextComponentConditionedUDFV1(
            h,signed_enabled=cfg.component_signed_field_enabled,
        )
        self.sign_logit = nn.Linear(h, 1)  # a proposal, not global-sign qualification
        self.semantic = nn.Linear(h, cfg.region_slots + 1)  # final = UNKNOWN
        self.semantic_structure = RSSvNextGenericRegionStructure(
            h, cfg.region_slots, heads=cfg.iris.attention_heads,
        )
        self.semantic_to_memory = nn.Linear(cfg.region_slots + 1, h)
        # The full directed region graph participates in structural/mechanics
        # conditioning. Pool both INCOMING and OUTGOING relation evidence;
        # the unpooled raw relation logits remain in the common carrier.
        self.region_graph_to_memory = nn.Sequential(
            nn.LayerNorm(6), nn.Linear(6, h), nn.GELU(), nn.Linear(h, h),
        )
        self.affordance = nn.Linear(h, cfg.affordance_classes + 1)
        # Mechanics-first topology: the structural Transformer receives
        # learned deformation-affordance features BEFORE choosing face tokens.
        # These are inferred solely from the same two-image carrier H(x),
        # not from GT joints/skin/poses at student inference.
        self.articulation_prior = nn.Sequential(
            nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(),
            nn.Linear(h, h),
        )
        self.affordance_to_memory = nn.Linear(cfg.affordance_classes + 1, h)
        # RealSaS-inspired queryable appearance field (not observed source truth):
        # RGB logits [0:3], density logit [3], log uncertainty residual [4].
        # The camera-aware view renderer consumes this SAME Graphics field.
        self.graphics = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, cfg.graphics_channels))
        self.graphics_material_opacity = None
        if cfg.surface_material_opacity_enabled:
            self.graphics_material_opacity = nn.Sequential(nn.LayerNorm(h), nn.Linear(h,1))
            # Explicit new checkpoint ABI, initially near opaque, not truth.
            nn.init.zeros_(self.graphics_material_opacity[-1].weight)
            nn.init.constant_(self.graphics_material_opacity[-1].bias, 4.)
        self.presentation = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU())
        self.graphics_to_memory = nn.Linear(cfg.graphics_channels, h, bias=False)
        self.surface_refine = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 3))
        self.deformation_quality = nn.Linear(h, 4)
        self.relation = nn.Sequential(
            nn.LayerNorm(4 * h + 3),
            nn.Linear(4 * h + 3, cfg.relation_width),
            nn.GELU(), nn.Linear(cfg.relation_width, 4),
        )

        self.aux_views: Optional[RSSvNextAuxiliaryViewLatents] = None
        if cfg.constructed_total_views:
            self.aux_views = RSSvNextAuxiliaryViewLatents(
                cfg.iris.image_token_dim, cfg.constructed_total_views - 2,
                cfg.iris.attention_heads,
            )
            self.aux_to_scene = nn.Linear(cfg.iris.image_token_dim, cfg.iris.plane_channels)

        if cfg.material_native_only_graph:
            # The record codec is the V8 topology owner. Do not allocate the
            # unreachable legacy autoregressive decoder or its memory banks.
            self.tessa = nn.Module()
        else:
            self.tessa = TESSAStructuralizerV31(
                scene_input_dim=cfg.iris.plane_channels+TRIPLANE_ADDRESS_CHANNELS_V1,
                surface_input_dim=h,
                presentation_input_dim=h,
                config=cfg.tessa,
            )
        # Material representation belongs to the existing TESSA owner.
        # No copied scene encoder, AXIS or MIRA. Legacy seeded worker is
        # retained during migration, not admitted as the new representation.
        from .material_domain_v1 import MaterialDomainV1
        record_policy=cfg.material_record_policy_v1()
        self.tessa.material_domain=MaterialDomainV1(
            width=h,latent_width=cfg.material_latent_width,heads=cfg.control_heads,
            pool_tokens=cfg.material_pool_tokens,layers=cfg.material_layers,
            axis_width=cfg.tessa.d_model,axis_surface_tokens=cfg.tessa.total_conditioning_tokens,
            role_count=len(cfg.humanoid_body_template_joint_names),
            vertex_cap=cfg.material_vertex_cap,joint_cap=cfg.control_max_pointer_entities,
            plane_channels=cfg.iris.plane_channels,
            native_only_graph=cfg.material_native_only_graph,
            flow_hidden_dim=cfg.material_flow_hidden_dim or None,
            flow_layers=cfg.material_flow_layers or None,
            flow_heads=cfg.material_flow_heads or None,
            cell_mixture_components=cfg.material_cell_mixture_components or 8,
            pose_context_layers=cfg.material_pose_context_layers,
            edit_context_layers=cfg.material_edit_context_layers,
            structure_modes=cfg.material_structure_modes,
            record_policy=record_policy,
            record_code_width=cfg.material_record_code_width if record_policy is not None else None,
            record_image_width=cfg.iris.image_token_dim if record_policy is not None else None,
            record_slr_role_names=(cfg.semantic_role_names
                if cfg.semantic_role_schema_id=="BUSTED.BroadHumanoidSLR.FourHairAccessoryRoles.v8" else None),
        )
        # Structural memory queries all raw local H without a reduced 7D carrier.
        self.control_cross = nn.MultiheadAttention(
            cfg.tessa.d_model, cfg.control_heads, kdim=h, vdim=h, batch_first=True,
        )
        self.control_norm = nn.LayerNorm(cfg.tessa.d_model)
        # AXIS must see TESSA's actual decoded *face incidence*, not just
        # H(x) sampled at mesh vertices. Keep one token for EVERY face; no
        # top-k, pooling across components, or teacher-only topology shortcut.
        # The 13 geometric channels are: centroid (3), oriented normal (3),
        # cyclic-invariant edge lengths (3), component-local offset (3),
        # relative component area (1). All continuous values remain live.
        self.mesh_face_to_control = nn.Sequential(
            nn.LayerNorm(2 * h + 13),
            nn.Linear(2 * h + 13, h),
            nn.GELU(),
            nn.Linear(h, h),
        )
        self.axis = AXISRigProgramModelV6(cfg.axis_config())
        # One independent, checkpoint-bound humanoid BODY/AUX classifier on
        # final M*. Predicted probabilities (not source targets) condition AXIS
        # identically in teacher-forced training and free-running inference.
        # The taxonomy is absent until source-reviewed class truth exists.
        self.humanoid_body_aligner = (
            HumanoidBodyTemplateAlignerV1(
                template=HumanoidBodyTemplateV1(
                    joint_names=cfg.humanoid_body_template_joint_names,
                    parents=cfg.humanoid_body_template_parents,
                    reference_xyz=cfg.humanoid_body_template_reference_xyz,
                    template_sha256=cfg.humanoid_body_template_sha256,
                ),
                vertex_width=h,hidden_width=h,
                heads=cfg.control_heads,hierarchical=cfg.skeleton_context_policy=="JOINT_CHAIN_PART_V1",
            )
            if cfg.humanoid_body_template_joint_names else None
        )
        self.body_aligned_xyz_to_control = (
            nn.Linear(3,h,bias=False)
            if cfg.humanoid_body_template_joint_names else None
        )
        if self.body_aligned_xyz_to_control is not None:
            nn.init.zeros_(self.body_aligned_xyz_to_control.weight)
        self.humanoid_semantic_auxiliary = (
            HumanoidAuxiliarySemanticFieldV1(
                vertex_width=h, hidden_width=h,
                labels=cfg.humanoid_auxiliary_class_labels,
                kinds=cfg.humanoid_auxiliary_class_kinds,
                taxonomy_sha256=cfg.humanoid_auxiliary_taxonomy_sha256,
            ) if cfg.humanoid_auxiliary_class_labels else None
        )
        self.humanoid_label_aware_grounding = (
            HumanoidLabelAwareAuxiliaryGrounderV1(
                hidden_width=h,heads=cfg.control_heads,hierarchical=cfg.skeleton_context_policy=="JOINT_CHAIN_PART_V1",
            ) if self.humanoid_body_aligner is not None
            and self.humanoid_semantic_auxiliary is not None else None
        )
        # The active broad-humanoid product's attachment classifier reads
        # M* components AND the selected four-role SLR head. Retain the old
        # parameter layout for explicit legacy model configurations.
        component_socket=(cfg.attachment_face_conditioning_policy=="COMPONENT_SLR_V2")
        self.anchor_face_correspondence = RSSvNextSocketFaceCorrespondenceHeadV1(
            field_width=h, axis_width=cfg.control_hidden_dim,
            region_slots=cfg.region_slots, hidden_width=cfg.relation_width,
            surface_role_schema_id=(cfg.semantic_role_schema_id if component_socket else None),
            surface_role_count=cfg.semantic_evidence_channels,
            max_faces=131072 if component_socket else 32768,
        )
        self.open_pin_vertex = OpenPinVertexHeadV1(
            field_width=h, axis_width=cfg.control_hidden_dim,
            hidden_width=cfg.relation_width,
        )
        self.mira = RSSvNextSkinCoupler(cfg)
        from .busted_humanoid_taxonomy_v2 import uses_factorized_joint_functions_v8
        self.humanoid_auxiliary_joint_owner = (
            HumanoidAuxiliaryJointOwnerHeadV1(
                joint_width=cfg.control_hidden_dim,category_width=h,
                function_enabled=uses_factorized_joint_functions_v8(cfg),
                auxiliary_category_mask=tuple(
                    kind=="AUXILIARY"
                    for kind in cfg.humanoid_auxiliary_class_kinds
                ),
            ) if "AUXILIARY" in cfg.humanoid_auxiliary_class_kinds
            else None
        )
        self.mesh_bridge = RSSvNextAnimationReadyMesh(self.iris, cfg.tessa)
        # TESSA learns per-vertex local density and a bounded continuous
        # correction, not an unrelated independent full-mesh token stream.
        self.tessa_seeded_head = nn.Sequential(
            nn.LayerNorm(h + 3),
            nn.Linear(h + 3, h), nn.GELU(), nn.Linear(h, 4),
        )
        nn.init.zeros_(self.tessa_seeded_head[-1].weight)
        nn.init.zeros_(self.tessa_seeded_head[-1].bias)
        # Preserve original full-width H for AXIS and add SAME-face/component
        # contextual H for MIRA. Zero-residual initialized => no silent change
        # to old codec at boot; new weights require new checkpoint identity.
        self.surface_mechanics_context = RSSvNextSurfaceMechanicsContextV1(
            carrier_dim=h,
            role_count=cfg.semantic_role_schema().count,
            region_count=cfg.region_slots + 1,
            affordance_count=cfg.affordance_classes + 1,
        )
        # FlexiCubes is a DIFFERENTIABLE SURFACE WITNESS for the structural
        # Transformer, not its final geometry/topology owner. It reuses IRIS H.
        self.fc_surface_bridge = RSSvNextFlexiCubesEvidenceBridge(
            self.iris,
            resolution=cfg.iris.extraction_training_resolution,
            inference_resolution=cfg.iris.extraction_inference_resolution,
            refinement_resolution=cfg.iris.extraction_refinement_resolution,
            inference_max_cubes=1500000,
            inference_max_output_vertices=cfg.iris.extraction_inference_max_vertices,
            field_query_chunk=cfg.iris.extraction_field_query_chunk,
            cube_query_chunk=cfg.iris.extraction_cube_query_chunk,
            surface_query_chunk=cfg.iris.extraction_surface_query_chunk,
            maximum_extraction_delta=cfg.iris.maximum_extraction_delta,
        )
        self.fc_surface_position = nn.Linear(3, h, bias=False)
        # Predicted FlexiCubes face incidence is part of TESSA conditioning,
        # never a second canonical topology or a source teacher shortcut.
        self.fc_surface_incidence = nn.Sequential(
            nn.LayerNorm(8), nn.Linear(8, h, bias=False),
        )
        self.fc_face_geometry = nn.Sequential(
            nn.LayerNorm(10), nn.Linear(10, h, bias=False),
        )
        # Deliberate EXPERIMENTAL alternative, not RealSaS's upstream
        # multiclass diffusion. It renders from the SAME 2-source Z/H.
        self.constructed_view_renderer = RSSvNextViewFieldRenderer(
            h, hidden_dim=max(h, 32),
            ray_samples=16 if cfg.iris.scene_layers <= 1 else 48,
            ray_chunk=128,
        )
        self.dynamic_refine = RSSvNextDynamicRefinement(
            RSSvNextDynamicRefinementConfig(
                carrier_dim=cfg.iris.local_feature_dim,
                joint_dim=cfg.control_hidden_dim,
                width=cfg.relation_width,
                layers=3,
            )
        )
        # The probe grid is deterministic apparatus, not a floating model
        # buffer: model.to(bfloat16) must not round its physical addresses.

    @staticmethod
    def _make_query_grid(side: int) -> Tensor:
        axis = torch.linspace(-1, 1, side, dtype=torch.float32, device="cpu")
        xx, yy, zz = torch.meshgrid(axis, axis, axis, indexing="ij")
        return torch.stack((xx, yy, zz), dim=-1).reshape(1, -1, 3)

    def _observed_pixel_tokens_without_camera(self, rgba: Tensor):
        """Encode actual original pixels, without inferred camera or pose."""
        if rgba.ndim != 5 or rgba.shape[1] not in (1,2) or rgba.shape[2] != 4:
            raise ValueError("RSS_VNEXT_ORIGINAL_RGBA_VIEW_COUNT")
        if not torch.is_floating_point(rgba) or not bool(torch.isfinite(rgba).all()):
            raise ValueError("RSS_VNEXT_SOURCE_RGBA_NUMERIC")
        if bool((rgba < 0).any() or (rgba > 1).any()):
            raise ValueError("RSS_VNEXT_SOURCE_RGBA_RANGE")
        b,v = rgba.shape[:2]
        # One actual observation; do not duplicate it to fit a pair ABI.
        tokens, token_xy = (self.vision.forward_variable_views(rgba)
                            if v==1 else self.vision(rgba))
        if tokens.ndim != 4 or tokens.shape[:2] != (b, v) or tokens.shape[-1] != self.cfg.iris.image_token_dim:
            raise ValueError("RSS_VNEXT_VISION_TOKEN_CONTRACT")
        if token_xy.shape != (*tokens.shape[:3], 2):
            raise ValueError("RSS_VNEXT_VISION_XY_CONTRACT")
        early=(self.early_semantics.forward_variable_views(tokens) if v==1 else self.early_semantics(tokens))
        if v==1:
            early.authority="SINGLE_ORIGINAL_SOURCE_SEMANTIC_PREDICTION"
        return tokens, token_xy, early

    def _original_source_tokens(self, rgba: Tensor, camera_features: Tensor):
        if rgba.ndim != 5 or rgba.shape[1] != 2 or rgba.shape[2] != 4:
            raise ValueError("RSS_VNEXT_ONLY_TWO_SOURCE_RGBA_VIEWS")
        if not isinstance(camera_features, Tensor) or camera_features.shape != (
            rgba.shape[0], 2, self.cfg.iris.camera_feature_dim,
        ):
            raise ValueError("RSS_VNEXT_FRONT_BACK_CAMERA_SHAPE")
        if not bool(torch.isfinite(camera_features).all()):
            raise ValueError("RSS_VNEXT_CAMERA_NUMERIC")
        return self._observed_pixel_tokens_without_camera(rgba)

    def _assemble_scene_from_planes(
        self, *, rgba: Tensor, camera_features: Tensor | None, source_tokens: Tensor,
        source_early, planes: Tensor, novel_ring=None,
        authority: str = "DIRECT_OBSERVED_TWO_VIEWS",
        generation_checkpoint_sha256: str = "",
        generated_view_count: int = 0,
    ) -> RSSvNextSceneState:
        """Single H(x) construction consumed by training and product inference."""
        b = rgba.shape[0]
        # Generate the canonical endpoint grid before transferring it. Do
        # not cast physical addresses to the carrier activation dtype.
        # This preserves the historic FP32 grid even after a model dtype cast.
        coord_dtype = torch.float64 if planes.dtype == torch.float64 else torch.float32
        xyz = self._make_query_grid(self.cfg.query_grid_side).to(
            device=planes.device, dtype=coord_dtype,
        ).expand(b, -1, -1)
        local = self.iris.query(planes, xyz)
        h = local["H"]
        local = {
            **local,
            "unsigned_distance": F.softplus(self.udf(h)).squeeze(-1),
            "sign_logit": self.sign_logit(h).squeeze(-1),
        }
        use_typed_relations=(
            self.cfg.typed_region_relation_policy=="RESEARCH_SOURCE_QUALIFIED"
        )
        regions = self.semantic_structure(
            h, compute_typed_relations=use_typed_relations,
        )
        presentation_logits = self.presentation_role_head(h)
        relation_valid = regions.relation_valid_mask.unsqueeze(-1)
        relation_values = regions.relation_logits.masked_fill(~relation_valid, 0.0)
        outgoing_count = relation_valid.sum(dim=2).clamp_min(1)
        incoming_count = relation_valid.sum(dim=1).clamp_min(1)
        outgoing = relation_values.sum(dim=2) / outgoing_count
        incoming = relation_values.sum(dim=1) / incoming_count
        # Anonymous source regions still inform topology and AXIS, but
        # untrained drawable/cut/contact affinities never condition Mechanics.
        relation_tokens = (
            regions.region_slots
            + self.region_graph_to_memory(torch.cat((outgoing, incoming), dim=-1))
            if use_typed_relations else regions.region_slots
        )
        return RSSvNextSceneState(
            observed_rgba=rgba,
            camera_features=camera_features,
            source_view_authority=(
                ("SOURCE_OBSERVED_FRONT", "SOURCE_OBSERVED_BACK")
                if camera_features is not None else
                tuple(f"SOURCE_OBSERVED_UNCALIBRATED_{i}" for i in range(rgba.shape[1]))
            ),
            source_camera_authority=(
                "ADMITTED_SOURCE_CAMERA_13D" if camera_features is not None
                else "UNKNOWN_NO_ORIGINAL_CAMERA_PROJECTION"
            ),
            observed_image_tokens=source_tokens,
            conditioned_image_tokens=source_early.conditioned_image_tokens,
            source_semantic_patch_logits=source_early.source_patch_logits,
            source_semantic_log_uncertainty=source_early.source_evidence_uncertainty,
            constructed_camera_features=(
                None if novel_ring is None else novel_ring.novel_cameras
            ),
            constructed_camera_angles=(
                None if novel_ring is None else novel_ring.novel_angles_rad
            ),
            scene_triplanes=planes,
            query_xyz=xyz,
            local_features=h,
            geometry=local,
            semantic_logits=self.semantic(h) + regions.membership_logits,
            semantic_evidence_logits=self.early_semantics.query_field(h),
            presentation_role_logits=presentation_logits,
            presentation_role_probabilities=torch.softmax(presentation_logits, dim=-1),
            affordance_logits=self.affordance(h),
            graphics_logits=self.graphics(h),
            region_slot_features=regions.region_slots,
            region_relation_tokens=relation_tokens,
            region_relation_logits=regions.relation_logits,
            region_relation_valid_mask=regions.relation_valid_mask,
            scene_conditioning_authority=authority,
            generating_checkpoint_sha256=generation_checkpoint_sha256,
            generated_view_count=generated_view_count,
        )

    def encode_observations(
        self, rgba: Tensor, camera_features: Tensor,
    ) -> tuple[RSSvNextSceneState, Tensor | None, Tensor | None]:
        tokens, token_xy, early = self._original_source_tokens(rgba, camera_features)
        planes = self.iris.encode_scene(
            early.conditioned_image_tokens, token_xy, camera_features,
        )
        aux = aux_unc = None
        novel_ring = None
        if self.aux_views is not None:
            novel_ring = canonical_novel_camera_ring(
                camera_features, self.cfg.constructed_total_views,
            )
            aux, aux_unc = self.aux_views(tokens, novel_ring.novel_cameras)
        state = self._assemble_scene_from_planes(
            rgba=rgba, camera_features=camera_features,
            source_tokens=tokens, source_early=early,
            planes=planes, novel_ring=novel_ring,
        )
        return state, aux, aux_unc

    def encode_generated_multiview(
        self, observed_rgba: Tensor, original_camera_features: Tensor | None,
        *, generated_rgba: Tensor, generated_cameras: Tensor,
        generation_checkpoint_sha256: str, source_binding_sha256: str,
        generated_normals: Tensor,
        conditioning_camera_policy: str = "LEGACY_VIRTUAL_POSITIVE_DET_13D_V1",
    ) -> RSSvNextSceneState:
        """Canonicalized six-view construction, not six original observations.

        The same scene H(x) and expert heads are used on both training and
        inference. No generated pixel overwrites either of the original views.
        """
        if self.aux_views is not None:
            raise ValueError("RSS_VNEXT_TWO_COMPETING_MULTIVIEW_CONSTRUCTORS")
        if original_camera_features is None:
            tokens, source_xy, early = self._observed_pixel_tokens_without_camera(
                observed_rgba,
            )
        else:
            tokens, source_xy, early = self._original_source_tokens(
                observed_rgba, original_camera_features,
            )
        from .realsas_scene_conditioning_v1 import (
            encode_realsas_conditioning_into_shared_H_v1,
            SIX_VIEW_PRIOR,
        )
        generated = encode_realsas_conditioning_into_shared_H_v1(
            self,
            conditioning_rgba=generated_rgba,
            conditioning_cameras=generated_cameras,
            conditioning_normals=generated_normals,
            source_binding_sha256=source_binding_sha256,
            original_observed_view_count=observed_rgba.shape[1],
            conditioning_authority=SIX_VIEW_PRIOR,
            generating_checkpoint_sha256=generation_checkpoint_sha256,
            # Source pixels reach the SAME trainable H(x) as generated views.
            # Their patch coordinates are only image-local; no camera pose
            # or original 3D source-ray authority is inferred here.
            original_source_tokens=early.conditioned_image_tokens,
            original_source_xy=source_xy,
            conditioning_camera_policy=conditioning_camera_policy,
        )
        return self._assemble_scene_from_planes(
            rgba=observed_rgba, camera_features=original_camera_features,
            source_tokens=tokens, source_early=early,
            planes=generated.scene_triplanes,
            authority="GENERATED_SIX_VIEW_SHARED_SCENE",
            generation_checkpoint_sha256=generation_checkpoint_sha256,
            generated_view_count=6,
        )

    def construct_novel_views(
        self,
        state: RSSvNextSceneState,
        *,
        height: int,
        width: int,
        method: str,
    ):
        """Explicit non-RealSaS experimental path, never a source observation.

        Source-parity pre-reconstruction multi-view diffusion remains a
        separate research gate. This late Z/H renderer is an ablation only.
        """
        if method != "EXPERIMENTAL_POST_SCENE_H_RENDER":
            raise ValueError("RSS_VNEXT_MV_METHOD_NOT_IMPLEMENTED_OR_UNDECLARED")
        if state.constructed_camera_features is None:
            raise ValueError("RSS_VNEXT_MV_MUST_CONFIGURE_TOTAL_VIEW_COUNT")
        ring = canonical_novel_camera_ring(
            state.camera_features, self.cfg.constructed_total_views,
        )
        if not torch.equal(ring.novel_cameras, state.constructed_camera_features):
            raise ValueError("RSS_VNEXT_MV_CAMERA_STATE_DRIFT")
        return self.constructed_view_renderer(
            iris=self.iris, scene_triplanes=state.scene_triplanes,
            ring=ring, height=height, width=width,
            graphics_field=self.graphics,
        )

    def _structural_memory(
        self, state: RSSvNextSceneState, auxiliary: Tensor | None,
        flexicubes: RSSvNextFlexiCubesSurfaceEvidence | None = None,
    ) -> Tensor:
        planes = state.scene_triplanes
        scene_src = triplane_addressed_scene_tokens_v1(planes)
        if auxiliary is not None:
            # Auxiliary view latents have no physical plane address. The
            # all-zero plane-id sentinel distinguishes them from every cell;
            # do not invent a location or mark them as measured observations.
            aux=self.aux_to_scene(auxiliary)
            aux=torch.cat((aux,aux.new_zeros((*aux.shape[:-1],TRIPLANE_ADDRESS_CHANNELS_V1))),dim=-1)
            scene_src = torch.cat((scene_src,aux),dim=1)
        surface_evidence = (
            state.local_features
            + self.articulation_prior(state.local_features)
            + self.affordance_to_memory(state.affordance_logits)
            + self.semantic_to_memory(state.semantic_logits)
            + self.semantic_evidence_to_memory(state.semantic_evidence_logits)
            + self.presentation_roles_to_memory(state.presentation_role_probabilities)
        )
        # Append region+relation tokens in the structural expert's surface
        # stream rather than discarding their identities after classification.
        surface_source = torch.cat(
            (surface_evidence, state.region_relation_tokens), dim=1,
        )
        if flexicubes is not None:
            if surface_source.shape[0] != 1:
                raise ValueError("RSS_VNEXT_FC_BONE_SCENE_BATCH_ONE_ONLY")
            # Cap attention tokens deterministically, without detaching the
            # underlying differentiable 3D surface or its local H(x).
            n = flexicubes.local_features.shape[1]
            cap = min(256, n)
            ix = torch.linspace(
                0, n - 1, cap, device=surface_source.device,
            ).long()
            vertex_incidence, face_geometry = iris_surface_incidence_v1(
                flexicubes.xyz, flexicubes.faces,
            )
            witness_features = (
                flexicubes.local_features[:, ix]
                + self.fc_surface_position(flexicubes.xyz[:, ix])
                + self.fc_surface_incidence(vertex_incidence[:, ix])
                + self.articulation_prior(flexicubes.local_features[:, ix])
                + self.presentation_roles_to_memory(
                    torch.softmax(flexicubes.presentation_role_logits[:, ix], dim=-1),
                )
            )
            # TESSA also receives explicit triangle tokens, using the actual
            # predicted face indices (not only xyz point samples). A bounded
            # deterministic subset controls memory while preserving gradients
            # to IRIS geometry, local H and semantic appearance.
            nf = flexicubes.faces.shape[0]
            fi = torch.linspace(
                0, nf - 1, min(256, nf), device=surface_source.device,
            ).long()
            face_ids = flexicubes.faces[fi]
            face_tokens = (
                flexicubes.local_features[:, face_ids].mean(dim=2)
                + self.fc_face_geometry(face_geometry[:, fi])
                + self.fc_surface_position(face_geometry[:, fi, :3])
            )
            surface_source = torch.cat(
                (surface_source, witness_features, face_tokens), dim=1,
            )
        if self.cfg.material_native_only_graph:
            raise ValueError("RSS_VNEXT_LEGACY_TESSA_GRAPH_RETIRED")
        return self.tessa.encode_memory(
            scene_source=scene_src,
            surface_source=surface_source,
            presentation_source=self.presentation(state.local_features) + self.graphics_to_memory(state.graphics_logits),
        )

    def _relation_logits(self, state: RSSvNextSceneState, pair_indices: Tensor | None) -> Tensor | None:
        if pair_indices is not None and self.cfg.typed_region_relation_policy != "RESEARCH_SOURCE_QUALIFIED":
            raise ValueError("RSS_VNEXT_PRODUCT_TYPED_QUERY_RELATIONS_DISABLED")
        if pair_indices is None:
            return None
        b, n, d = state.local_features.shape
        if pair_indices.ndim != 3 or pair_indices.shape[0] != b or pair_indices.shape[-1] != 2:
            raise ValueError("RSS_VNEXT_PAIR_INDEX_SHAPE")
        if pair_indices.shape[1] > self.cfg.max_pair_queries:
            raise ValueError("RSS_VNEXT_PAIR_RESOURCE_GUARD")
        if pair_indices.numel() and (int(pair_indices.min()) < 0 or int(pair_indices.max()) >= n):
            raise ValueError("RSS_VNEXT_PAIR_INDEX_RANGE")
        a = torch.gather(state.local_features, 1, pair_indices[:, :, 0:1].expand(-1, -1, d))
        z = torch.gather(state.local_features, 1, pair_indices[:, :, 1:2].expand(-1, -1, d))
        pa = torch.gather(state.query_xyz, 1, pair_indices[:, :, 0:1].expand(-1, -1, 3))
        pb = torch.gather(state.query_xyz, 1, pair_indices[:, :, 1:2].expand(-1, -1, 3))
        return self.relation(torch.cat((a, z, a - z, a * z, pa - pb), dim=-1))

    def _mesh_face_context(
        self, mesh: RSSvNextStructuralMeshCandidate,
    ) -> Tensor:
        """Face-addressed TESSA topology evidence for AXIS, not source authority.

        Coordinates/H(x) alone cannot distinguish separate components with
        identical vertex samples but different indexed face incidence. Preserve
        every decoded face, respect component boundaries, and keep geometry/H
        gradients live. Face tokens are cyclic-invariant but winding-aware.
        This is a candidate conditioning path, not a canonical rig proof.
        """
        mesh.validate()
        faces = mesh.faces
        vertices = mesh.rest_vertices_iris
        features = mesh.local_features
        if (
            faces.dtype != torch.long
            or mesh.vertex_component_ids.dtype != torch.long
            or mesh.face_component_ids.dtype != torch.long
            or min(int(mesh.vertex_component_ids.min()), int(mesh.face_component_ids.min())) < 0
            or not torch.equal(
                mesh.vertex_component_ids[faces],
                mesh.face_component_ids[:, None].expand(-1, 3),
            )
        ):
            raise ValueError("RSS_VNEXT_CONTROL_MESH_COMPONENT_FACE_IDENTITY")
        if (
            vertices.device != faces.device
            or features.device != faces.device
            or mesh.face_component_ids.device != faces.device
            or mesh.vertex_component_ids.device != faces.device
            or not bool(torch.isfinite(features).all())
        ):
            raise ValueError("RSS_VNEXT_CONTROL_MESH_FEATURE_DOMAIN")
        tri = vertices[0, faces]  # [F,3,3], exact TESSA face order
        edge01 = tri[:, 1] - tri[:, 0]
        edge12 = tri[:, 2] - tri[:, 1]
        edge20 = tri[:, 0] - tri[:, 2]
        cross = torch.cross(edge01, -edge20, dim=-1)
        cross_norm = torch.linalg.vector_norm(cross, dim=-1, keepdim=True)
        if not bool(torch.isfinite(cross_norm).all()) or not bool((cross_norm > 1.e-10).all()):
            raise ValueError("RSS_VNEXT_CONTROL_MESH_DEGENERATE_FACE")
        area = 0.5 * cross_norm
        face_centroid = tri.mean(dim=1)
        face_normal = cross / cross_norm
        edge_lengths = torch.stack((
            torch.linalg.vector_norm(edge01, dim=-1),
            torch.linalg.vector_norm(edge12, dim=-1),
            torch.linalg.vector_norm(edge20, dim=-1),
        ), dim=-1).sort(dim=-1).values
        # Component IDs are non-semantic labels; aggregate using their
        # equivalence classes, not an ID embedding that memorizes slot order.
        _, component_index = torch.unique(
            mesh.face_component_ids, sorted=True, return_inverse=True,
        )
        component_count = int(component_index.max()) + 1
        component_area = area.new_zeros((component_count, 1)).index_add(
            0, component_index, area,
        )
        component_centroid = tri.new_zeros((component_count, 3)).index_add(
            0, component_index, face_centroid * area,
        ) / component_area.clamp_min(1.e-12)
        component_offset = face_centroid - component_centroid[component_index]
        component_fraction = component_area[component_index] / area.sum().clamp_min(1.e-12)
        corner_h = features[0, faces]  # [F,3,H], no detachment
        mean_h = corner_h.mean(dim=1)
        variance_h = (corner_h - mean_h[:, None]).square().mean(dim=1)
        face_input = torch.cat((
            mean_h, variance_h, face_centroid, face_normal,
            edge_lengths, component_offset, component_fraction,
        ), dim=-1)
        return self.mesh_face_to_control(face_input)[None]

    def _surface_conditioning_mass(self, mesh):
        if self.cfg.surface_conditioning_policy == "TOKEN_COUNT_V1":
            return None, None
        from .surface_conditioning_measure_v1 import surface_conditioning_masses_v1
        return surface_conditioning_masses_v1(mesh.rest_vertices_iris,mesh.faces)

    def native_material_objective_v1(self,**kwargs):
        """Stage I: native reconstruction through this model's real experts."""
        from .native_material_training_v1 import native_material_objective_v1
        return native_material_objective_v1(self,**kwargs)

    def material_token_objective_v1(self,**kwargs):
        """Stationary source-code fitting; frozen native feature owners."""
        from .native_material_training_v1 import material_token_objective_v1
        return material_token_objective_v1(self,**kwargs)

    def material_flow_objective_v1(self,**kwargs):
        """Stage II: same-actor source latent, image H, no M* transport."""
        from .native_material_training_v1 import material_flow_objective_v1
        return material_flow_objective_v1(self,**kwargs)

    def material_observation_pose_objective_v1(self,**kwargs):
        """Frozen native replay + original-observation pose bridge training."""
        from .material_observation_pose_v1 import material_observation_pose_objective_v1
        return material_observation_pose_objective_v1(self,**kwargs)

    def material_edit_training_objective_v1(self,**kwargs):
        """Qualified free-generated counterfactual policy training."""
        from .material_edit_training_v1 import material_edit_training_objective_v1
        return material_edit_training_objective_v1(self,**kwargs)

    def record_behavior_edit_objective_v1(self,state,proposal,bootstrap,choices,**kwargs):
        """Independent native/generated trace comparison, research only."""
        from .native_material_training_v1 import record_behavior_edit_objective_v1
        return record_behavior_edit_objective_v1(self,state,proposal,bootstrap,choices,**kwargs)

    def evaluate_record_edit_alternatives_v1(self,state,proposal,bootstrap,choices,**kwargs):
        """Research objective with a fresh actual mechanics rerun per edit."""
        from .native_material_training_v1 import evaluate_record_edit_alternatives_v1
        return evaluate_record_edit_alternatives_v1(self,state,proposal,bootstrap,choices,**kwargs)

    def propose_single_reference_record_v1(self,**kwargs):
        """Explicit V8 single-original inference candidate, not legacy mesh ABI."""
        from .material_single_reference_inference_v1 import propose_single_reference_record_v1
        return propose_single_reference_record_v1(self,**kwargs)

    def finalize_single_reference_record_v1(self,candidate,**kwargs):
        """Teacher-free learned edit path, with fresh mechanical replay."""
        from .material_single_reference_inference_v1 import finalize_single_reference_record_v1
        return finalize_single_reference_record_v1(self,candidate,**kwargs)

    def propose_record_bind_mechanics_v1(self,state,proposal,**kwargs):
        """Explicit research bootstrap; no final mesh or product authority."""
        from .native_material_training_v1 import propose_record_bind_mechanics_v1
        return propose_record_bind_mechanics_v1(self,state,proposal,**kwargs)

    def propose_material_candidate_v1(self,state,**kwargs):
        """Pure-noise explicit topology, real AXIS and MIRA, proposal only."""
        from .native_material_training_v1 import propose_material_candidate_v1
        return propose_material_candidate_v1(self,state,**kwargs)

    def premesh_articulation_context_v1(
        self,state:RSSvNextSceneState,*,
        requested_auxiliary_labels:tuple[str,...]|None=None,
    ):
        """Image-conditioned body/category readout, before mesh assembly.

        UDF supplies a soft quadrature proposal, NOT surface identity,
        solid occupancy or extraction authority. Native joint/role labels
        never enter this forward. The measure is detached as in existing
        surface attention; UDF retains its independently qualified loss.
        """
        if self.humanoid_body_aligner is None and self.humanoid_semantic_auxiliary is None:
            return None,None,None
        n=self.cfg.articulation_probe_side
        # Equal-volume cell centers. Half-cell diagonal is an explicit
        # candidate bandwidth, not a validated optimum. No hard threshold.
        a=(torch.arange(n,device=state.scene_triplanes.device,dtype=torch.float32)+.5)*(2./n)-1.
        xyz=torch.stack(torch.meshgrid(a,a,a,indexing="ij"),-1).reshape(1,-1,3)
        xyz=xyz.expand(state.scene_triplanes.shape[0],-1,-1)
        h=self.iris.query(state.scene_triplanes,xyz)["H"]
        with torch.no_grad(),torch.autocast(device_type=h.device.type,enabled=False):
            udf=F.softplus(self.udf(h.detach().to(self.udf.weight.dtype)).float()).squeeze(-1)
            mass=torch.softmax(-udf/(3.**.5/n),dim=-1)
        if not bool(torch.isfinite(mass).all()):
            raise ValueError("RSS_VNEXT_PREMESH_ARTICULATION_MEASURE")
        alignment=(self.humanoid_body_aligner(
            vertex_xyz=xyz.to(h.dtype),vertex_features=h,vertex_mass=mass,
        ) if self.humanoid_body_aligner is not None else None)
        semantic=(self.humanoid_semantic_auxiliary(
            h,vertex_mass=mass,requested_auxiliary_labels=requested_auxiliary_labels,
        ) if self.humanoid_semantic_auxiliary is not None else None)
        category=None if semantic is None else semantic.category_context
        if self.humanoid_label_aware_grounding is not None:
            if alignment is None or semantic is None or semantic.category_control_mask is None:
                raise RuntimeError("RSS_VNEXT_PREMESH_ARTICULATION_GROUNDING_DOMAIN")
            grounded=self.humanoid_label_aware_grounding(
                mesh_h=h,aligned_body_h=alignment.body_joint_tokens,
                predicted_category_h=category,category_mass=semantic.category_mass,
                category_control_mask=semantic.category_control_mask,vertex_mass=mass,
                body_parents=alignment.parents,
            )
            category=grounded.category_tokens
        return alignment,semantic,category

    def _control_memory(
        self, state: RSSvNextSceneState, structural: Tensor,
        mesh: RSSvNextStructuralMeshCandidate | None = None,
        requested_auxiliary_labels: tuple[str,...] | None = None,
    ) -> Tensor:
        # Same teacher-forced and free-running AXIS pathway: original H(x),
        # region relation identities, exact indexed mesh vertex H(x), and
        # complete component-aware face tokens from TESSA's actual output.
        component_tokens=None
        articulation_tokens=[self.articulation_prior(state.local_features)]
        attention_mass=None
        vertex_mass=None
        if mesh is None:
            context = torch.cat((
                state.local_features, state.region_relation_tokens,
            ), dim=1)
        else:
            face_tokens = self._mesh_face_context(mesh)
            context = torch.cat((
                state.local_features, state.region_relation_tokens,
                mesh.local_features, face_tokens,
            ), dim=1)
            vertex_mass,face_mass=self._surface_conditioning_mass(mesh)
            if vertex_mass is not None:
                # Fixed total budget per sampled family, tied to the scene query count,
                # NOT the live mesh vertex/face count. Other discrete tokens keep unit mass.
                budget=state.local_features.shape[1]
                attention_mass=torch.cat((
                    vertex_mass.new_ones((1,state.local_features.shape[1]+state.region_relation_tokens.shape[1])),
                    vertex_mass*budget,face_mass*budget,
                ),dim=1)
        alignment,_,category_context=self.premesh_articulation_context_v1(
            state,requested_auxiliary_labels=requested_auxiliary_labels,
        )
        if alignment is not None:
            if self.body_aligned_xyz_to_control is None:
                raise RuntimeError("RSS_VNEXT_BODY_ALIGNMENT_PROJECTION_MISSING")
            articulation_tokens.append(alignment.body_joint_tokens
                +self.body_aligned_xyz_to_control(alignment.aligned_joint_xyz))
        if category_context is not None:
            articulation_tokens.append(category_context)
        if (mesh is not None and self.humanoid_semantic_auxiliary is not None
            and self.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"):
            # Instance-specific keys still need explicit surface identity.
            aux_prediction=self.humanoid_semantic_auxiliary(
                mesh.local_features,requested_auxiliary_labels=requested_auxiliary_labels,
                vertex_mass=vertex_mass,
            )
            component_tokens,_,_=self.humanoid_semantic_auxiliary.component_auxiliary_context_v1(
                aux_prediction,mesh.local_features,mesh.vertex_component_ids,
                vertex_mass=vertex_mass,
            )
            articulation_tokens.append(component_tokens)
        if attention_mass is not None:
            tail=context.shape[1]-attention_mass.shape[1]
            if tail<0:
                raise RuntimeError("RSS_VNEXT_CONDITIONING_TOKEN_ADDRESS_DRIFT")
            attention_mass=torch.cat((attention_mass,attention_mass.new_ones((1,tail))),dim=1)
        from .surface_conditioning_measure_v1 import measure_attention_bias_v1
        fused, _ = self.control_cross(
            structural, context, context, need_weights=False,
            attn_mask=measure_attention_bias_v1(attention_mass,structural,context,self.control_cross.num_heads),
        )
        memory=self.control_norm(structural + fused)
        if memory.shape[1]!=self.axis.config.surface_bank_tokens:
            raise ValueError("RSS_VNEXT_AXIS_SURFACE_BANK_COUNT_DRIFT")
        # No shared softmax with structural keys. Exact component/category
        # tail order is preserved for the native CHAIN objective.
        articulation=self.axis.project_articulation_v1(torch.cat(articulation_tokens,dim=1))
        return torch.cat((memory,articulation),dim=1)

    def forward(
        self,
        rgba: Tensor,
        camera_features: Tensor,
        *,
        topology_prefix: Tensor | None = None,
        rig_sequence: AXISSequenceV6 | None = None,
        pair_indices: Tensor | None = None,
        mesh_teacher_tokens: Tensor | None = None,
        flexicubes_extractor=None,
        flexicubes_layer: RSSvNextSemanticLayerSpec | None = None,
        flexicubes_sparse_resolution: tuple[int,int,int] | None = None,
    ) -> RSSvNextOutput:
        # No source 3D mesh, teacher joints, skin, or extra image view is accepted.
        state, auxiliary, aux_unc = self.encode_observations(rgba, camera_features)
        return self._forward_from_state(
            state, auxiliary, aux_unc,
            topology_prefix=topology_prefix, rig_sequence=rig_sequence,
            pair_indices=pair_indices, mesh_teacher_tokens=mesh_teacher_tokens,
            flexicubes_extractor=flexicubes_extractor, flexicubes_layer=flexicubes_layer,
            flexicubes_sparse_resolution=flexicubes_sparse_resolution,
        )

    def _forward_from_state(
        self, state: RSSvNextSceneState, auxiliary: Tensor | None, aux_unc: Tensor | None,
        *, topology_prefix: Tensor | None = None, rig_sequence: AXISSequenceV6 | None = None,
        pair_indices: Tensor | None = None, mesh_teacher_tokens: Tensor | None = None,
        flexicubes_extractor=None, flexicubes_layer: RSSvNextSemanticLayerSpec | None = None,
        flexicubes_sparse_resolution: tuple[int,int,int] | None = None,
    ) -> RSSvNextOutput:
        if self.tessa.material_domain.record_codec is not None:
            raise ValueError("MATERIAL_RECORD_DOWNSTREAM_MIGRATION_REQUIRED")
        surface_witness = None
        if (flexicubes_extractor is None) != (flexicubes_layer is None):
            raise ValueError("RSS_VNEXT_FC_OPERATOR_AND_LAYER_MUST_BE_TOGETHER")
        if flexicubes_extractor is not None:
            surface_witness = self.fc_surface_bridge(
                state.scene_triplanes,
                extractor=flexicubes_extractor,
                role_head=self.presentation_role_head,
                schema=self.cfg.semantic_role_schema(),
                layer=flexicubes_layer,
                field_policy="SIGNED_HYPOTHESIS_ONLY",
                **(
                    {"sparse_product_resolution":flexicubes_sparse_resolution}
                    if flexicubes_sparse_resolution is not None else {}
                ),
            )
        if (
            self.cfg.tessa_surface_requirement == "REQUIRE_SIGNED_IRIS_SURFACE"
            and topology_prefix is not None and surface_witness is None
        ):
            raise ValueError("RSS_VNEXT_TESSA_IRIS_SURFACE_REQUIRED")
        structural_memory = self._structural_memory(
            state, auxiliary, flexicubes=surface_witness,
        )
        topology_logits = None
        if topology_prefix is not None:
            topology_logits = self.tessa.decode_tokens(
                memory=structural_memory, input_ids=topology_prefix,
            ).logits

        mesh = None
        dynamic = None
        if mesh_teacher_tokens is not None:
            # Explicit training-only teacher-forcing: the model inference path
            # neither requires nor accepts privileged source topology.
            if not self.training:
                raise ValueError("RSS_VNEXT_TEACHER_MESH_FORBIDDEN_AT_INFERENCE")
            if state.scene_triplanes.shape[0] != 1:
                raise ValueError("RSS_VNEXT_RAGGED_MESH_BATCH_ONE_ONLY")
            mesh = self.build_mesh_candidate(
                state, mesh_teacher_tokens,
                source_authority="TEACHER_FORCED_TRAINING_ONLY",
            )

        control_logits = skin_weights = joint_mask = anchor_face_candidate = None
        if rig_sequence is not None:
            controls = self.axis(self._control_memory(state, structural_memory, mesh), rig_sequence)
            control_logits = controls
            if mesh is not None:
                anchor_face_candidate = self.anchor_face_correspondence(
                    mesh=mesh, axis_hidden=controls["hidden"],
                    axis_sequence=rig_sequence,
                    region_relation_logits=(
                        state.region_relation_logits
                        if self.cfg.typed_region_relation_policy=="RESEARCH_SOURCE_QUALIFIED"
                        else None
                    ),
                )
            kinds = rig_sequence.kind_ids
            if bool((kinds == int(RigTokenKindV6.SKIN_CODE)).any()):
                feat = state.local_features if mesh is None else mesh.local_features
                xyz = state.query_xyz + state.geometry["extraction_delta"] if mesh is None else mesh.rest_vertices_iris
                skin_weights, joint_mask, joint_states = self.mira(
                    feat, xyz,
                    controls["hidden"], controls["skin_code_logits"], rig_sequence,
                    vertex_normals=None if mesh is None else mesh.normals,
                )
                if mesh is not None:
                    # Same exact mesh vertices and joint order for rest/skin.
                    dynamic = self.dynamic_refine(mesh, skin_weights, joint_states)

        # Continuous scaffold, NOT a canonical mesh (no faces or qualified sign).
        surface = state.query_xyz + state.geometry["extraction_delta"]
        surface = surface + 0.03 * torch.tanh(self.surface_refine(state.local_features))
        return RSSvNextOutput(
            state=state,
            structural_memory=structural_memory,
            structural_logits=topology_logits,
            continuous_surface_proposal=surface,
            structural_quality_logits=self.deformation_quality(state.local_features),
            relation_logits=self._relation_logits(state, pair_indices),
            auxiliary_view_latents=auxiliary,
            auxiliary_view_log_uncertainty=aux_unc,
            control_logits=control_logits,
            skin_weight_proposal=skin_weights,
            skin_joint_valid_mask=joint_mask,
            mesh_candidate=mesh,
            dynamic_mesh_candidate=dynamic,
            anchor_face_candidate=anchor_face_candidate,
            flexicubes_surface_evidence=surface_witness,
        )

    def forward_generated_multiview(
        self, observed_rgba: Tensor, original_camera_features: Tensor | None,
        *, generated_rgba: Tensor, generated_cameras: Tensor,
        generated_normals: Tensor, generation_checkpoint_sha256: str,
        source_binding_sha256: str,
        flexicubes_extractor=None,
        flexicubes_layer: RSSvNextSemanticLayerSpec | None = None,
        flexicubes_sparse_resolution: tuple[int,int,int] | None = None,
    ) -> RSSvNextOutput:
        state = self.encode_generated_multiview(
            observed_rgba, original_camera_features,
            generated_rgba=generated_rgba, generated_cameras=generated_cameras,
            generated_normals=generated_normals,
            generation_checkpoint_sha256=generation_checkpoint_sha256,
            source_binding_sha256=source_binding_sha256,
        )
        return self._forward_from_state(
            state, None, None,
            flexicubes_extractor=flexicubes_extractor,
            flexicubes_layer=flexicubes_layer,
            flexicubes_sparse_resolution=flexicubes_sparse_resolution,
        )

    def query_component_unsigned_distance(
        self,
        state: RSSvNextSceneState,
        points_xyz: Tensor,
        *,
        slot_index: int,
    ) -> Tensor:
        """[B,Q] unsigned distance to ONE predicted component from ONE H(x).

        This is not a certified OPEN component. Its region slot has no
        persistent source identity until independently qualified matching,
        and cannot itself activate DCUDF2 product execution.
        """
        if (
            not isinstance(state,RSSvNextSceneState)
            or points_xyz.ndim!=3 or points_xyz.shape[-1]!=3
            or points_xyz.shape[0]!=state.scene_triplanes.shape[0]
            or points_xyz.device!=state.scene_triplanes.device
            or points_xyz.dtype!=state.scene_triplanes.dtype
        ):
            raise ValueError("RSS_VNEXT_COMPONENT_UDF_SAME_H_QUERY_DOMAIN")
        local=self.iris.query(state.scene_triplanes,points_xyz)
        return self.component_udf.query_slot(
            local["H"],state.region_slot_features,
            slot_index=slot_index,
        )

    def propose_independent_closed_component_seed_v1(self,state,*,extractor,slot_indices):
        """Source-free explicit candidate extraction from predicted CLOSED slots."""
        from .component_signed_surface_seed_v1 import propose_independent_closed_component_seed_v1
        return propose_independent_closed_component_seed_v1(
            model=self,state=state,extractor=extractor,slot_indices=slot_indices,
        )

    def query_component_topology_kind_logits(
        self,state:RSSvNextSceneState,
    ) -> Tensor:
        """[B,R,{CLOSED,OPEN,UNKNOWN}] proposals, not Compiler admission."""
        if not isinstance(state,RSSvNextSceneState):
            raise ValueError("RSS_VNEXT_COMPONENT_UDF_STATE_REQUIRED")
        return self.component_udf.topology_kind_logits(
            state.region_slot_features,
        )

    def query_semantic_equivalent_field(
        self,
        state: RSSvNextSceneState,
        layer: RSSvNextSemanticLayerSpec,
        *,
        signed_domain_qualified: bool,
    ) -> Tensor:
        """RealSaS-family geometry change under an explicit source role layer.

        This method cannot assert a solid from image evidence. An admission
        court must explicitly permit SDF use. Open/UDF meshes use component
        patch representation and must NOT call this signed-field method.
        """
        return semantic_equivalent_signed_field(
            state.geometry["field"],
            state.presentation_role_logits,
            schema=self.cfg.semantic_role_schema(), layer=layer,
            qualified_signed_domain=signed_domain_qualified,
        )

    def motion_aware_structural_objective(
        self,
        rgba: Tensor,
        camera_features: Tensor,
        *,
        candidate_tokens: Tensor,
        qualified_motion_court: RSSvNextMotionCourt,
        preference_config: RSSvNextTopologyPreferenceConfig = RSSvNextTopologyPreferenceConfig(),
    ) -> RSSvNextTopologyPreferenceResult:
        """Train causal face/vertex token choices using measured motion consequences.

        ALL source joint/skin/pose truth enters only `qualified_motion_court`
        as detached supervised costs. It is never used to form input scene Z.
        No post-hoc mesh edits, no privileged images, and no self-awarded PASS.
        """
        if not self.training:
            raise RuntimeError("RSS_VNEXT_MOTION_OBJECTIVE_TRAIN_ONLY")
        state, aux, _ = self.encode_observations(rgba, camera_features)
        memory = self._structural_memory(state, aux)
        logprobs = topology_candidate_log_probs(
            self.tessa, memory, candidate_tokens, config=self.cfg.tessa,
        )
        return source_relative_topology_preference_loss(
            logprobs, candidate_tokens, qualified_motion_court,
            config=preference_config,
        )

    def build_mesh_candidate(
        self,
        state: RSSvNextSceneState,
        topology_token_ids: Tensor | tuple[int, ...],
        *,
        source_authority: str = "LEARNED_PREDICTED_TOPOLOGY",
    ) -> RSSvNextStructuralMeshCandidate:
        mesh = self.mesh_bridge(
            state.scene_triplanes, topology_token_ids,
            refine=self.surface_refine,
            semantics=lambda local_h: (
                self.semantic(local_h)
                + self.semantic_structure.assign(
                    local_h, state.region_slot_features,
                )
            ),
            affordances=self.affordance, graphics=self.graphics,
            quality=self.deformation_quality, udf=self.udf,
            sign_logit=self.sign_logit,
            role_head=self.presentation_role_head,
            role_schema_id=self.cfg.semantic_role_schema_id,
            source_authority=source_authority,
        )
        # Requery immutable source rays instead of compressing all visual
        # evidence into semantic labels or assigning invented hidden textures.
        # Missing original camera means NO source-point projection:
        # generated virtual cameras cannot be relabeled as source rays.
        if state.camera_features is not None:
            mesh.source_ray_evidence = sample_front_back_source_rays(
                state.observed_rgba, state.camera_features,
                mesh.rest_vertices_iris,
            )
        mesh.validate()
        return mesh

    def _humanoid_auxiliary_joint_semantics_v1(
        self, *, state: RSSvNextSceneState,
        axis_hidden: Tensor, rig_sequence: AXISSequenceV6,
        requested_auxiliary_labels: tuple[str,...] | None = None,
    ):
        """Joint-indexed, model-only category proposal; never a socket proof."""
        if self.humanoid_auxiliary_joint_owner is None:
            return None
        if self.humanoid_semantic_auxiliary is None:
            raise RuntimeError("RSS_VNEXT_HUMANOID_CATEGORY_DECODER_MISSING")
        joint_positions=torch.where(
            rig_sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)
        )[0]
        if joint_positions.numel()==0:
            raise ValueError("RSS_VNEXT_HUMANOID_JOINT_OWNER_NO_JOINTS")
        if bool((joint_positions==0).any()):
            raise ValueError("RSS_VNEXT_HUMANOID_OWNER_PREVIOUS_CAUSAL_STATE_REQUIRED")
        _,_,category_context=self.premesh_articulation_context_v1(
            state,requested_auxiliary_labels=requested_auxiliary_labels,
        )
        if category_context is None:
            raise RuntimeError("RSS_VNEXT_HUMANOID_CATEGORY_DECODER_MISSING")
        prediction=self.humanoid_auxiliary_joint_owner(
            joint_hidden=axis_hidden[:,joint_positions-1],
            predicted_category_context=category_context,
        )
        return prediction

    def build_seeded_mechanics_candidate_v1(
        self, state: RSSvNextSceneState, seeded: TESSASeededSurfaceV1,
        *, rig_sequence: AXISSequenceV6 | None = None,
        structural_memory: Tensor | None = None,
        adaptive_refinement: bool = False,
    ) -> dict:
        """Differentiable *single-geometry* learner path for AXIS+MIRA.

        The explicit input must be an IRIS-FlexiCubes indexed surface.
        The Compiler only accepts all candidate evidence AFTER neural work.
        Does not activate legacy full-mesh autoregressive TESSA generation,
        fabricate original camera proof or mint a canonical mesh.
        """
        if not isinstance(seeded, TESSASeededSurfaceV1):
            raise ValueError("RSS_VNEXT_SEEDED_SURFACE_REQUIRED")
        seeded.validate()
        if type(adaptive_refinement) is not bool:
            raise ValueError("RSS_VNEXT_SEEDED_ADAPTIVE_POLICY_TYPE")

        def _metric(surface):
            h = self.iris.query(state.scene_triplanes, surface.xyz)["H"]
            normals = _normals_indexed(surface.xyz, surface.faces)
            return self.tessa_seeded_head(torch.cat((h, normals), dim=-1))

        if adaptive_refinement:
            initial_metric = _metric(seeded)
            seeded = tessa_adaptive_split_edges_v1(
                seeded, importance_logits=initial_metric[..., 0],
                max_added_vertices=min(
                    16384, max(1, seeded.original_vertex_count // 12),
                ),
                length_gate_ratio=1.2,
            )
        tessa_metric = _metric(seeded)
        mesh = self.mesh_bridge.forward_seeded(
            state.scene_triplanes, seeded,
            refine=self.surface_refine, semantics=self.semantic,
            affordances=self.affordance, graphics=self.graphics,
            quality=self.deformation_quality, udf=self.udf,
            sign_logit=self.sign_logit, role_head=self.presentation_role_head,
            role_schema_id=self.cfg.semantic_role_schema_id,
            tessa_refinement=tessa_metric[..., 1:4],
            tessa_metric_logits=tessa_metric[..., 0],
        )
        # Original mesh.local_features remains FULL H(x), no collapse into a
        # Compiler mesh array. The extension sees exact indexed faces,
        # source component partition and semantic/affordance distributions.
        mechanics_h = self.surface_mechanics_context(mesh)
        mesh = replace(mesh, mechanics_local_features=mechanics_h)
        mesh.validate()
        result = {
            "mesh_candidate": mesh,
            "mesh_status": "UNQUALIFIED_SINGLE_SURFACE_CANDIDATE",
            "source_authority": "ONE_IRIS_SURFACE_TESSA_REFINEMENT_CANDIDATE",
            "compiler_admission": False,
        }
        if rig_sequence is None:
            return result
        structural = (
            self._structural_memory(state, None)
            if structural_memory is None else structural_memory
        )
        control = self.axis(
            self._control_memory(state, structural, mesh), rig_sequence,
        )
        result["control_logits"] = control
        aux_ownership=self._humanoid_auxiliary_joint_semantics_v1(
            state=state,axis_hidden=control["hidden"],rig_sequence=rig_sequence,
        )
        if aux_ownership is not None:
            result["auxiliary_joint_category_proposal"]=aux_ownership
            result["auxiliary_joint_category_authority"]=(
                "PREDICTED_ONLY_NOT_ATTACHMENT_OR_PHYSICS_AUTHORITY"
            )
        result["axis_control_conditioning"] = "FULL_RAW_H_PLUS_ALL_INDEXED_FACE_CONTEXT"
        if bool((rig_sequence.kind_ids == int(RigTokenKindV6.SKIN_CODE)).any()):
            weights, joint_valid, joints = self.mira(
                mechanics_h, mesh.rest_vertices_iris,
                control["hidden"], control["skin_code_logits"], rig_sequence,
                vertex_normals=mesh.normals,faces=mesh.faces,
            )
            result["skin_weight_proposal"] = weights
            result["skin_joint_valid_mask"] = joint_valid
            result["dynamic_mesh_candidate"] = self.dynamic_refine(
                mesh, weights, joints,
            )
            # One identical MIRA input for training forward and hard replay.
            n_joints = int(joint_valid[0].sum().item())
            code_positions = rig_sequence.kind_ids[0] == int(
                RigTokenKindV6.SKIN_CODE
            )
            # Hard replay uses MODEL-PREDICTED causal IDs, never teacher labels
            # from the incoming training-only AXISSequenceV6.
            positions = torch.where(code_positions)[0]
            if bool((positions == 0).any()):
                raise RuntimeError("RSS_VNEXT_SEEDED_MIRA_INVALID_CODE_POSITION")
            hard_token_ids = control["skin_code_logits"][
                0, positions - 1,
            ].argmax(dim=-1).reshape(
                1, n_joints, self.cfg.skin_tokens_per_joint,
            )
            decoded = self.mira.decode_discrete_skin_v1(
                mechanics_h, mesh.rest_vertices_iris,
                joints[:, :n_joints], hard_token_ids,
                vertex_normals=mesh.normals,
                joint_group_ids=axis_joint_group_ids_v1(rig_sequence)[None],
                faces=mesh.faces,
                joint_xyz=(
                    axis_joint_rest_from_sequence_v1(
                        rig_sequence,self.cfg.axis_config(),
                    )[0][None]
                    if self.mira.hierarchical_skin is not None else None
                ),
                joint_parents=(
                    torch.tensor(
                        axis_joint_rest_from_sequence_v1(
                            rig_sequence,self.cfg.axis_config(),
                        )[1],dtype=torch.long,device=mechanics_h.device,
                    )[None] if self.mira.hierarchical_skin is not None else None
                ),
            )
            result["discrete_skin_weight_proposal"] = decoded
            if decoded.shape != weights.shape:
                raise RuntimeError("RSS_VNEXT_SEEDED_MIRA_SOFT_HARD_ADDRESS_DRIFT")
        return result

    @torch.no_grad()
    def propose_teacher_free(
        self,
        rgba: Tensor,
        camera_features: Tensor | None,
        *,
        max_topology_tokens: int | None = None,
        generate_controls: bool = False,
        executable_constraint_operators: tuple[str, ...] | None = None,
        generated_rgba: Tensor | None = None,
        generated_cameras: Tensor | None = None,
        generated_normals: Tensor | None = None,
        generation_checkpoint_sha256: str | None = None,
        source_binding_sha256: str | None = None,
        flexicubes_extractor=None,
        flexicubes_layer: RSSvNextSemanticLayerSpec | None = None,
        flexicubes_layers: tuple[RSSvNextSemanticLayerSpec,...] | None = None,
        flexicubes_sparse_resolution: tuple[int,int,int] | None = None,
        hybrid_open_policy: ProductHybridOpenM0PolicyV1 | None = None,
        emit_unqualified_open_pin_research_candidate: bool = False,
        requested_auxiliary_labels: tuple[str,...] | None = None,
    ) -> dict:
        """Free-running constrained topology and mechanical proposal.

        No teacher geometry, rig or additional original views are accepted.
        Invalid/untrained topology remains ABSTAIN; never substitute a fake
        grid mesh to make the pipeline green.
        """
        if self.tessa.material_domain.record_codec is not None:
            raise ValueError("MATERIAL_RECORD_DOWNSTREAM_MIGRATION_REQUIRED")
        if self.training:
            raise RuntimeError("RSS_VNEXT_TEACHER_FREE_REQUIRES_EVAL")
        if requested_auxiliary_labels is not None and (
            type(requested_auxiliary_labels) is not tuple
            or self.humanoid_body_aligner is None
            or self.humanoid_semantic_auxiliary is None
            or not generate_controls
        ):
            raise ValueError("RSS_VNEXT_HUMANOID_AUX_REQUEST_REQUIRES_BODY_AND_AXISMIRA")
        # Default OFF: newly initialized/open-pin-untrained weights must not
        # silently become product-facing candidate evidence. Explicit opt-in
        # below is RESEARCH ONLY, never release or solver admission.
        if (type(emit_unqualified_open_pin_research_candidate) is not bool
            or (emit_unqualified_open_pin_research_candidate and not generate_controls)):
            raise ValueError("RSS_VNEXT_OPEN_PIN_RESEARCH_REQUIRES_CONTROLS")
        if camera_features is None and generate_controls and (
            generated_rgba is None or generated_cameras is None
            or generated_normals is None or generation_checkpoint_sha256 is None
            or source_binding_sha256 is None
        ):
            raise RuntimeError("RSS_VNEXT_RAW_CONTROLS_REQUIRE_PINNED_GENERATED_SCENE")
        if generate_controls and executable_constraint_operators is None:
            raise ValueError("RSS_VNEXT_RIG_REQUIRES_COMPILER_CAPABILITIES")
        if not generate_controls and executable_constraint_operators is not None:
            raise ValueError("RSS_VNEXT_UNUSED_COMPILER_CAPABILITIES")
        if rgba.shape[0] != 1:
            raise ValueError("RSS_VNEXT_MESH_GENERATION_BATCH_ONE_ONLY")
        if self.cfg.tessa_surface_requirement=="REQUIRE_EXPLICIT_MATERIAL":
            # Single material owner, before any old IRIS surface extraction
            # or independent topology token generation. Same H encoder as
            # frozen flow training. No fallback if the material graph fails.
            if (not generate_controls or requested_auxiliary_labels is not None
                or emit_unqualified_open_pin_research_candidate
                or any(v is not None for v in (flexicubes_extractor,flexicubes_layer,
                    flexicubes_layers,flexicubes_sparse_resolution,hybrid_open_policy,
                    max_topology_tokens))):
                raise ValueError("MATERIAL_DISPATCH_LEGACY_OR_UNSUPPORTED_OPTION")
            supplied=(generated_rgba,generated_cameras,generated_normals,
                      generation_checkpoint_sha256,source_binding_sha256)
            if any(v is None for v in supplied):
                raise ValueError("MATERIAL_DISPATCH_PINNED_GENERATED_SCENE_REQUIRED")
            from .native_material_training_v1 import (
                material_dispatch_seed_v1,MATERIAL_DISPATCH_STEPS_V1,MATERIAL_DISPATCH_POLICY_V1,
            )
            seed=material_dispatch_seed_v1(source_binding_sha256,generation_checkpoint_sha256)
            state=self.encode_generated_multiview(
                rgba,camera_features,generated_rgba=generated_rgba,
                generated_cameras=generated_cameras,generated_normals=generated_normals,
                generation_checkpoint_sha256=generation_checkpoint_sha256,
                source_binding_sha256=source_binding_sha256)
            generator=torch.Generator(device=state.local_features.device).manual_seed(seed)
            dispatch=dict(policy=MATERIAL_DISPATCH_POLICY_V1,
                seed=seed,steps=MATERIAL_DISPATCH_STEPS_V1,
                native_source_conditioned=False)
            from .material_domain_v1 import MATERIAL_MESH_ABI_V1
            try:
                result=self.propose_material_candidate_v1(state,
                    steps=MATERIAL_DISPATCH_STEPS_V1,generator=generator,
                    executable_constraint_operators=executable_constraint_operators)
            except ValueError as exc:
                # A learned invalid candidate is an evidence-bearing HOLD.
                # Unexpected runtime/kernel failures still propagate.
                result=dict(state=state,mesh_candidate=None,mesh_status="ABSTAIN",
                    mesh_failure=str(exc),control_status="ABSTAIN_NO_VALID_PREDICTED_MESH",
                    structural_token_proposal=torch.empty((1,0),device=rgba.device,dtype=torch.long),
                    topology_candidate_abi=MATERIAL_MESH_ABI_V1,
                    qualification_status="UNQUALIFIED_NEURAL_PROPOSAL",
                    observed_view_count=rgba.shape[1],auxiliary_view_authority="LEARNED_PREDICTED_ONLY")
            if result.get("topology_candidate_abi")!=MATERIAL_MESH_ABI_V1 or result.get("state") is not state:
                raise RuntimeError("MATERIAL_DISPATCH_RESULT_OWNER_DRIFT")
            result["material_dispatch"]=dispatch
            return result
        if flexicubes_sparse_resolution is not None and (
            flexicubes_extractor is None or flexicubes_layer is None
        ):
            raise ValueError("RSS_VNEXT_SPARSE_FC_REQUIRES_PINNED_LAYER")
        if hybrid_open_policy is not None and (
            type(hybrid_open_policy) is not ProductHybridOpenM0PolicyV1
            or generated_rgba is None or generated_cameras is None
            or generated_normals is None
            or generation_checkpoint_sha256 is None
            or source_binding_sha256 is None
            or flexicubes_extractor is None or flexicubes_layer is None
            or flexicubes_layers is not None
        ):
            raise ValueError("RSS_VNEXT_HYBRID_PRODUCT_GENERATED_SCENE_REQUIRED")
        if flexicubes_layers is not None and (
            not isinstance(flexicubes_layers,tuple)
            or len(flexicubes_layers)<2
            or flexicubes_layer is None
            or flexicubes_layers[0]!=flexicubes_layer
            or flexicubes_extractor is None
        ):
            raise ValueError("RSS_VNEXT_LAYERED_SOURCE_DECLARATION_REQUIRED")
        if (
            self.cfg.tessa_surface_requirement == "REQUIRE_SIGNED_IRIS_SURFACE"
            and (flexicubes_extractor is None or flexicubes_layer is None)
        ):
            raise ValueError("RSS_VNEXT_TESSA_IRIS_SURFACE_REQUIRED")
        auto_components=self.cfg.component_signed_field_enabled
        if auto_components and (
            hybrid_open_policy is not None or flexicubes_layers is not None
            or flexicubes_sparse_resolution is not None
            or flexicubes_extractor is None or generated_rgba is None
        ):
            raise ValueError("RSS_VNEXT_AUTO_COMPONENT_LEGACY_OVERRIDE_FORBIDDEN")
        supplied = (
            generated_rgba, generated_cameras, generated_normals,
            generation_checkpoint_sha256, source_binding_sha256,
        )
        if any(v is not None for v in supplied):
            if any(v is None for v in supplied):
                raise ValueError("RSS_VNEXT_GENERATED_SCENE_INCOMPLETE")
            out = self.forward_generated_multiview(
                rgba, camera_features,
                generated_rgba=generated_rgba, generated_cameras=generated_cameras,
                generated_normals=generated_normals,
                generation_checkpoint_sha256=generation_checkpoint_sha256,
                source_binding_sha256=source_binding_sha256,
                # The automatic inventory does not depend on successful
                # extraction of a global signed shell.
                flexicubes_extractor=None if auto_components else flexicubes_extractor,
                flexicubes_layer=None if auto_components else flexicubes_layer,
                flexicubes_sparse_resolution=flexicubes_sparse_resolution,
            )
        elif camera_features is None:
            raise RuntimeError("RSS_VNEXT_UNCALIBRATED_SOURCE_REQUIRES_GENERATED_MULTIVIEW")
        elif getattr(self, "construction_requires_generated_multiview", False):
            raise RuntimeError("RSS_VNEXT_CHECKPOINT_REQUIRES_CANONICAL_MULTIVIEW")
        else:
            out = self(
                rgba, camera_features,
                flexicubes_extractor=flexicubes_extractor,
                flexicubes_layer=flexicubes_layer,
                flexicubes_sparse_resolution=flexicubes_sparse_resolution,
            )
        if (
            self.cfg.tessa_surface_requirement == "REQUIRE_SIGNED_IRIS_SURFACE"
            and out.flexicubes_surface_evidence is None and not auto_components
        ):
            raise RuntimeError("RSS_VNEXT_TESSA_IRIS_SURFACE_NOT_EXTRACTED")
        # v1 product: IRIS is the only geometry source. Never run the legacy
        # independently autoregressive full-mesh TESSA path when the learned
        # FlexiCubes surface is available. A failed seed is an ABSTAIN,
        # not a fallback to a new unrelated triangle mesh.
        seeded_geometry = auto_components or out.flexicubes_surface_evidence is not None
        ids = torch.tensor([[self.cfg.tessa.BOS]], device=rgba.device, dtype=torch.long)
        mesh = None
        failure = None
        layered = None
        hybrid_proposal = None
        automatic_proposal = None
        if seeded_geometry:
            try:
                if auto_components:
                    from .automatic_component_seed_v1 import propose_automatic_component_seed_v1
                    automatic_proposal=propose_automatic_component_seed_v1(
                        model=self,state=out.state,extractor=flexicubes_extractor,
                    )
                    seed=automatic_proposal.seed
                elif flexicubes_layers is not None:
                    witnesses = [(
                        flexicubes_layers[0],
                        out.flexicubes_surface_evidence,
                    )]
                    # Same already-encoded scene H(x), not new observations
                    # or separately learned geometry heads. Every claimed
                    # layer must independently extract or entire product
                    # correctly ABSTAINS rather than making placeholder cloth.
                    for spec in flexicubes_layers[1:]:
                        witness = self.fc_surface_bridge(
                            out.state.scene_triplanes,
                            extractor=flexicubes_extractor,
                            role_head=self.presentation_role_head,
                            schema=self.cfg.semantic_role_schema(),
                            layer=spec,field_policy="SIGNED_HYPOTHESIS_ONLY",
                            **(
                                {"sparse_product_resolution":flexicubes_sparse_resolution}
                                if flexicubes_sparse_resolution is not None else {}
                            ),
                        )
                        witnesses.append((spec,witness))
                    layered=make_layered_iris_seed_v1(
                        evidence=tuple(witnesses),
                        schema=self.cfg.semantic_role_schema(),
                        scene_triplanes=out.state.scene_triplanes,
                    )
                    seed=layered.seed
                else:
                    seed = tessa_seed_from_flexicubes_v1(
                        witness=out.flexicubes_surface_evidence,
                        scene_triplanes=out.state.scene_triplanes,
                    )
                if hybrid_open_policy is not None:
                    # OPEN slot selection reads only predicted same-H kind
                    # logits. No source teacher/mesh/garment ID participates.
                    hybrid_proposal = propose_product_hybrid_open_m0_v1(
                        model=self, state=out.state,
                        signed_seed=seed, policy=hybrid_open_policy,
                        signed_layer_name=flexicubes_layer.name,
                        signed_presentation_roles=tuple(
                            flexicubes_layer.keep_roles,
                        ),
                    )
                    seed = hybrid_proposal.hybrid.seed
                # A layered candidate cannot inherit global structural
                # memory from ONLY its first shell. Use the full shared
                # scene as the global memory and the final indexed mesh as
                # the per-face AXIS/MIRA context.
                structural_memory = (
                    self._structural_memory(out.state, None)
                    if (auto_components or layered is not None or hybrid_proposal is not None)
                    else out.structural_memory
                )
                candidate = self.build_seeded_mechanics_candidate_v1(
                    out.state, seed, structural_memory=structural_memory,
                    adaptive_refinement=True,
                )
                mesh = candidate["mesh_candidate"]
            except (ValueError, RuntimeError) as exc:
                failure = f"SEEDED_IRIS_TESSA_ABSTAIN:{type(exc).__name__}:{exc}"
        else:
            # Legacy calibrated research checkpoints only. The product release
            # configuration requires an IRIS surface and cannot enter here.
            limit = min(max_topology_tokens or self.cfg.topology_decode_cap,
                        self.cfg.topology_decode_cap)
            if limit < 2:
                raise ValueError("RSS_VNEXT_DECODE_LIMIT_INVALID")
            grammar = TESSAGrammarStateV2()
            incremental = None
            try:
                for _ in range(limit - 1):
                    logits_batch, incremental = decode_next_token_v1(
                        self.tessa, memory=out.structural_memory,
                        token=ids[:, -1:], cache=incremental,
                    )
                    logits = logits_batch[0]
                    allowed = grammar.allowed_token_mask(
                        config=self.cfg.tessa, device=ids.device,
                    )
                    if grammar.current_component_face_count == 0:
                        allowed[:self.cfg.tessa.coordinate_bins] = False
                    if not bool(allowed.any()):
                        failure = "NO_LEGAL_TOPOLOGY_TOKEN"
                        break
                    tok = int(logits.float().masked_fill(
                        ~allowed, float("-inf"),
                    ).argmax().item())
                    grammar.advance(tok, config=self.cfg.tessa)
                    ids = torch.cat((ids, ids.new_tensor([[tok]])), dim=1)
                    if grammar.complete:
                        break
            except (ValueError, RuntimeError) as exc:
                failure = f"TOPOLOGY_SEQUENCE_INVALID:{type(exc).__name__}:{exc}"
            if grammar.complete and failure is None:
                try:
                    mesh = self.build_mesh_candidate(out.state, ids[0])
                except (ValueError, RuntimeError) as exc:
                    failure = f"TOPOLOGY_COURT_REJECTED:{type(exc).__name__}:{exc}"
            else:
                failure = failure or "TOPOLOGY_SEQUENCE_INCOMPLETE"

        result: dict = {
            "state": out.state,
            "structural_token_proposal": ids,
            "mesh_candidate": mesh,
            "mesh_status": "UNQUALIFIED_MESH_CANDIDATE" if mesh is not None else "ABSTAIN",
            "mesh_failure": failure,
            "topology_candidate_abi": (
                "ONE_IRIS_SEEDED_MESH_V1" if seeded_geometry
                else "LEGACY_INDEPENDENT_TESSA_GRAMMAR"
            ),
            "qualification_status": "UNQUALIFIED_NEURAL_PROPOSAL",
            "observed_view_count": 2,
            "auxiliary_view_authority": "LEARNED_PREDICTED_ONLY",
            "semantic_layer_identity_schema": (
                "RealSaS.RSSvNext.SemanticLayerIndexedSurface.v1"
                if (layered is not None or hybrid_proposal is not None)
                   and mesh is not None else None
            ),
            "semantic_layer_names": (
                hybrid_proposal.hybrid.seed.layer_names
                if hybrid_proposal is not None and mesh is not None
                else layered.layer_names
                if layered is not None and mesh is not None else ()
            ),
            "hybrid_open_surface_authority": (
                hybrid_proposal.source_authority
                if hybrid_proposal is not None and mesh is not None else None
            ),
            "hybrid_open_component_surface_kinds": (
                hybrid_proposal.hybrid.component_surface_kinds
                if hybrid_proposal is not None and mesh is not None else ()
            ),
            "hybrid_open_selected_slot_index": (
                hybrid_proposal.predicted_open_slot_index
                if hybrid_proposal is not None and mesh is not None else None
            ),
            "hybrid_open_selected_slot_indices": (
                hybrid_proposal.predicted_open_slot_indices
                if hybrid_proposal is not None and mesh is not None else ()
            ),
            "hybrid_open_slot_component_counts": (
                hybrid_proposal.hybrid.open_component_counts
                if hybrid_proposal is not None and mesh is not None
                   and hasattr(hybrid_proposal.hybrid, "open_component_counts")
                else ()
            ),
            "hybrid_open_candidate_sample_sha256s": (
                hybrid_proposal.hybrid.open_candidate_sample_sha256s
                if hybrid_proposal is not None and mesh is not None
                   and hasattr(hybrid_proposal.hybrid, "open_candidate_sample_sha256s")
                else ()
            ),
            "hybrid_open_candidate_product_qualified": False,
        }
        if automatic_proposal is not None and mesh is not None:
            from .automatic_component_seed_v1 import AUTHORITY
            result["automatic_component_inventory"]={
                "authority":AUTHORITY,
                "slots":automatic_proposal.slots,
                "kinds":automatic_proposal.kinds,
                "field_sha256s":automatic_proposal.field_sha256s,
                "product_admission_claimed":False,
            }
        if generate_controls:
            if mesh is None:
                # A legal failure to generate topology is an ABSTAIN receipt,
                # not an exception that discards the source-bound evidence.
                # Never fabricate a placeholder mesh just to decode controls.
                result["control_status"] = "ABSTAIN_NO_VALID_PREDICTED_MESH"
                return result
            memory = self._control_memory(
                out.state,
                self._structural_memory(out.state, None)
                if (auto_components or layered is not None or hybrid_proposal is not None)
                else out.structural_memory,
                mesh,
                requested_auxiliary_labels=requested_auxiliary_labels,
            )
            body_alignment,_,_=self.premesh_articulation_context_v1(
                out.state,requested_auxiliary_labels=requested_auxiliary_labels,
            )
            if body_alignment is not None:
                result["body_alignment_proposal"] = body_alignment
                result["body_role_policy"] = self.cfg.axis_body_role_policy
            events = self.axis.generate_events(
                memory, tokens_per_joint=self.cfg.skin_tokens_per_joint,
                max_steps=self.cfg.control_max_seq,
                allowed_constraint_operators=executable_constraint_operators,
                emit_mechanical_parts=(
                    self.cfg.emits_mechanical_parts
                ),
                # Legacy models lock the template's JOINT prefix. The V2
                # product conditions on predicted anatomical role tokens,
                # then emits a variable-depth deform rig with JOINT.pointer_b
                # carrying an optional stable role address. No reparenting.
                aligned_body_joint_xyz=(
                    body_alignment.aligned_joint_xyz
                    if body_alignment is not None and
                    self.cfg.axis_body_role_policy=="LOCKED_PREFIX_V1" else None
                ),
                body_template_parents=(
                    body_alignment.parents
                    if body_alignment is not None and
                    self.cfg.axis_body_role_policy=="LOCKED_PREFIX_V1" else None
                ),
                body_role_count=(
                    len(body_alignment.parents)
                    if body_alignment is not None and
                    self.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
                    else 0
                ),
                dynamic_body_role_parents=(
                    body_alignment.parents if body_alignment is not None and
                    self.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
                    else None
                ),
                allow_additional_joints=(
                    self.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
                    or requested_auxiliary_labels is None
                    or len(requested_auxiliary_labels)>0
                ),
            )
            result["control_event_proposal"] = events
            if requested_auxiliary_labels is not None:
                result["requested_auxiliary_labels"] = requested_auxiliary_labels
                result["requested_auxiliary_authority"] = (
                    "ARTIST_CONTROL_NOT_SOURCE_SEMANTIC_TRUTH"
                )
            result["control_status"] = "UNQUALIFIED_AXISMIRA_CONTROL_CANDIDATE"
            seq = AXISSequenceV6.from_events(
                events, device=memory.device,
            )
            component_grounding=(
                self.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
                and self.humanoid_semantic_auxiliary is not None
            )
            control_out = self.axis(
                memory,seq,
                **({"return_causal_hidden":True} if component_grounding else {}),
            )
            if component_grounding:
                from .axis_component_part_attention_v1 import (
                    propose_axis_component_part_addresses_v1,
                )
                active_aux_count=sum(
                    kind=="AUXILIARY" and (
                        requested_auxiliary_labels is None
                        or label in requested_auxiliary_labels
                    ) for label,kind in zip(
                        self.cfg.humanoid_auxiliary_class_labels,
                        self.cfg.humanoid_auxiliary_class_kinds,
                    )
                )
                key_ids=torch.unique(
                    mesh.vertex_component_ids,sorted=True,
                ).repeat_interleave(active_aux_count)
                result["axis_component_part_proposal"]=(
                    propose_axis_component_part_addresses_v1(
                        axis=self.axis,memory=memory,
                        causal_hidden=control_out["causal_hidden"],sequence=seq,
                        component_key_ids=key_ids,
                        vertex_component_ids=mesh.vertex_component_ids,
                    )
                )
            ownership=self._humanoid_auxiliary_joint_semantics_v1(
                state=out.state,axis_hidden=control_out["hidden"],
                rig_sequence=seq,
                requested_auxiliary_labels=requested_auxiliary_labels,
            )
            if ownership is not None:
                result["auxiliary_joint_category_proposal"]=ownership
                result["auxiliary_joint_category_authority"]=(
                    "PREDICTED_ONLY_NOT_ATTACHMENT_OR_PHYSICS_AUTHORITY"
                )
                result["auxiliary_joint_category_taxonomy_sha256"]=(
                    self.cfg.humanoid_auxiliary_taxonomy_sha256
                )
            # Addresses are selected by the same trained network, never a
            # Compiler nearest-face heuristic. NO_FACE remains a valid result.
            result["anchor_face_candidate"] = self.anchor_face_correspondence(
                mesh=mesh, axis_hidden=control_out["hidden"],
                axis_sequence=seq,
                region_relation_logits=(
                    out.state.region_relation_logits
                    if self.cfg.typed_region_relation_policy=="RESEARCH_SOURCE_QUALIFIED"
                    else None
                ),
            )
            if emit_unqualified_open_pin_research_candidate:
                # Explicit diagnostic only. Even a non-empty candidate does
                # not assert trained/calibrated pin support or XPBD authority.
                result["open_pin_vertex_candidate"] = self.open_pin_vertex(
                    mesh=mesh,axis_hidden=control_out["hidden"],axis_sequence=seq,
                )
                result["open_pin_vertex_authority"] = (
                    "UNQUALIFIED_RESEARCH_ONLY_NOT_PRODUCT_RELEASE"
                )
            if bool((seq.kind_ids == int(RigTokenKindV6.SKIN_CODE)).any()):
                mechanics_h = (
                    mesh.mechanics_local_features
                    if mesh.mechanics_local_features is not None
                    else mesh.local_features
                )
                # One proposal-local detached distance workspace. The emitted
                # code forward and independent hard ID decode use identical
                # geometry; the Compiler still recomputes from its own CAS.
                replay_workspace=(ExactGeodesicReplayWorkspaceV1()
                    if self.mira.hierarchical_skin is not None else None)
                weights, joint_valid, joints = self.mira(
                    mechanics_h, mesh.rest_vertices_iris,
                    control_out["hidden"], control_out["skin_code_logits"], seq,
                    vertex_normals=mesh.normals,faces=mesh.faces,
                    use_emitted_skin_codes=True,geodesic_workspace=replay_workspace,
                )
                result["dynamic_mesh_candidate"] = self.dynamic_refine(mesh, weights, joints)
                result["joint_valid_mask"] = joint_valid
                # SkinTokens-style product IDs must be decoded, not substituted
                # with the differentiable expected-code weights above. Preserve
                # BOTH outcomes and exact AXIS hidden joint states for the
                # Compiler's pinned same-checkpoint replay/parity court.
                n_joints = int(joint_valid[0].sum().item())
                code_positions = seq.kind_ids[0] == int(RigTokenKindV6.SKIN_CODE)
                token_ids = seq.skin_code_ids[0, code_positions].reshape(
                    1, n_joints, self.cfg.skin_tokens_per_joint,
                )
                hidden_joints = joints[:, :n_joints]
                geodesic_xyz=None
                geodesic_parents=None
                if self.mira.hierarchical_skin is not None:
                    geodesic_xyz,causal_parents=(
                        axis_joint_rest_from_sequence_v1(
                            seq,self.cfg.axis_config(),
                        )
                    )
                    geodesic_xyz=geodesic_xyz[None]
                    geodesic_parents=torch.tensor(
                        causal_parents,device=seq.kind_ids.device,
                        dtype=torch.long,
                    )[None]
                hard_weights = self.mira.decode_discrete_skin_v1(
                    mechanics_h, mesh.rest_vertices_iris,
                    hidden_joints, token_ids, vertex_normals=mesh.normals,
                    joint_group_ids=axis_joint_group_ids_v1(seq)[None],
                    faces=mesh.faces,
                    joint_xyz=geodesic_xyz,
                    joint_parents=geodesic_parents,
                    geodesic_workspace=replay_workspace,
                )
                if hard_weights.shape != weights.shape:
                    raise RuntimeError("RSS_VNEXT_SKIN_SOFT_DISCRETE_JOINT_DRIFT")
                result["discrete_skin_weight_proposal"] = hard_weights
                result["skin_joint_hidden_states"] = hidden_joints
        return result


__all__ = [
    "RSSvNextFrozenDINOv2", "RSSvNextPatchEncoderForTests",
    "RSSvNextAuxiliaryViewLatents", "RSSvNextSkinCoupler",
    "RSSvNextUnifiedCharacterModel",
]
