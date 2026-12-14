from __future__ import annotations

"""Train the EXACT embedded MIRA FSQ codec used by RSS.vNext product.skin.

A source-native rig/skin codec trained with old 7D/25D CanonicalMesh/Rig
features is NOT the RSS shared-H checkpoint decoder. This source-teacher
bootstrap uses TESSA's *exact* reindexed mesh and preceding causal AXIS joint
states to train model.mira.codec itself, without running another MIRA model.

The DOT_PRODUCT_BASELINE and POINT_QUERY_CROSS_ATTENTION decoders are
separate source-supervised stages over the SAME FSQ teacher encoder, TESSA
mesh and AXIS causal joint memory. The latter explicitly optimizes the
point-query decoder actually exported and replayed at inference.
This module teaches no unknown source pixels, contact, or 2D draw order.
"""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping
import json
import os
import tempfile

import torch
from torch import Tensor
import torch.nn.functional as F

from .animation_ready_mesh import posed_lbs_from_joint_matrices
from .skin_surface_mass_v1 import (
    POOLING_ABI as MIRA_SOURCE_SURFACE_POOLING_ABI,
    tessa_vertex_surface_mass_v1,
)
from .training_source_surface_skin_quadrature_v1 import (
    source_surface_area_skin_loss_v1,
)
from .training_gradient_interference_v1 import (
    RSSvNextGradientCourtPolicyV1,
    audit_rss_vnext_gradient_interference_v1,
)
from .training_optimizer_ownership_v1 import (
    qualify_rss_vnext_optimizer_ownership_v1,
)

from models.axis.rig_program_model_v6 import AXISSequenceV6, RigTokenKindV6
from .contracts import RSSvNextSceneState
from .unified_character_model import RSSvNextUnifiedCharacterModel
from .training_engine import (
    architecture_digest, axis_mesh_teacher_address_digest_v1,
    axis_teacher_sequence_sha256_v6, source_surface_tensor_sha256,
)

from .native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
from .skin_surface_measure_loss_v1 import surface_skin_smooth_l1_v1

SCHEMA = "RealSaS.RSSvNext.EmbeddedMIRASourceCodecTrainer.v8"
NATIVE_DOMAIN="D_QUALIFIED_NATIVE_INDEXED_H_ONLY_BASE_CODEC"
NATIVE_TEACHER="QUALIFIED_SOURCE_NATIVE_INDEXED_DENSE_SKIN_AXIS_JOINT_ORDER"
_TEACHER = "QUALIFIED_SOURCE_MIRA_DENSE_SKIN_TESSA_AXIS_JOINT_REINDEX"


@dataclass(frozen=True)
class RSSvNextEmbeddedMIRACodecBatchV1:
    scene: RSSvNextSceneState
    structural_memory: Tensor
    topology_teacher_tokens: Tensor | None # legacy only; forbidden in native D
    axis_teacher_sequence: AXISSequenceV6
    source_dense_weights: Tensor          # [1,V,J], full source-observed simplex
    source_binding_sha256: str
    source_qualification_key: str
    admission_key: str
    # Optional independent Blender-native POSED source mesh supervision.
    # All are exact source-asset/TESSA-vertex/AXIS-joint aligned teacher data.
    source_rest_vertices: Tensor | None = None        # [1,V,3]
    source_joint_skin_matrices: Tensor | None = None  # [1,P,J,4,4]
    source_posed_vertices: Tensor | None = None       # [1,P,V,3]
    source_pose_vertex_mask: Tensor | None = None     # [1,P,V] bool
    source_pose_admission_key: str = ""
    # Independent source-mesh surface quadrature: never infer area from
    # the student-predicted TESSA mesh rest positions.
    source_area_rest_vertices: Tensor | None = None  # [1,V,3]
    source_area_faces: Tensor | None = None          # [F,3], TESSA reindexed
    source_area_face_mask: Tensor | None = None      # [F] true = observed
    source_area_admission_key: str = ""
    native_face_witness: NativeFaceLayerSamplesV1 | None = None


@dataclass(frozen=True)
class RSSvNextEmbeddedMIRACodecResultV1:
    loss: Tensor
    reconstruction_loss: Tensor
    quantization_loss: Tensor
    token_ids: Tensor
    mesh_address_digest: str
    hard_decoder_replay_max_abs_error: float
    source_pose_deformation_loss: Tensor | None = None
    qualified_pose_vertex_count: int = 0
    hard_token_pose_replay_max_abs_error: float | None = None
    sparse_zero_influence_error: float | None = None
    sparse_nonzero_influence_error: float | None = None
    source_area_skin_loss: Tensor | None = None
    source_area_skin_simplex_kl_loss: Tensor | None = None
    source_sparse_balanced_influence_loss: Tensor | None = None
    qualified_source_area_faces: int = 0
    qualified_source_surface_area: float = 0.
    gradient_interference_report: dict | None = None
    source_qualified: bool = False
    product_skin_qualified: bool = False
    generated_skin_program_qualified: bool = False
    hard_replay_scope: str = "DENSE_FSQ_BASE_DECODER_ONLY_NOT_PRODUCT_HIERARCHICAL_SKIN"
    source_codec_domain: str = "D_QUALIFIED_TOKEN_MESH_BASE_CODEC"


def _hex(v: object) -> bool:
    return type(v) is str and len(v) == 64 and all(
        c in "0123456789abcdef" for c in v
    )


def _digest_json(value: object) -> str:
    return sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


class RSSvNextEmbeddedMIRASourceCodecTrainerV1:
    """Codec-first phase, then freeze and tokenize teacher skin for AXIS.

    The trainer never exposes source weights, source 3D mesh, or AXIS labels to
    inference. Underlying source admission is independently signed by Foundry
    / trusted training launcher, not derived from student predictions.
    """

    def __init__(
        self,
        model: RSSvNextUnifiedCharacterModel,
        optimizer: torch.optim.Optimizer,
        *,
        dataset_manifest_sha256: str,
        trusted_source_skin_registry: Mapping[str, Mapping[str, Any]],
        trusted_source_pose_registry: Mapping[str, Mapping[str, Any]] | None = None,
        pose_consequence_weight: float = 0.,
        trusted_source_area_registry: Mapping[str, Mapping[str, Any]] | None = None,
        source_area_skin_weight: float = 0.,
        source_area_skin_simplex_kl_weight: float = 0.,
        source_sparse_influence_weight: float = 0.,
        gradient_court_policy: RSSvNextGradientCourtPolicyV1 = RSSvNextGradientCourtPolicyV1(),
    ):
        if (
            type(model) is not RSSvNextUnifiedCharacterModel
            or not isinstance(optimizer, torch.optim.Optimizer)
            or not _hex(dataset_manifest_sha256)
            or model.cfg.skin_decoder_mode not in (
                "DOT_PRODUCT_BASELINE", "POINT_QUERY_CROSS_ATTENTION",
            )
            or model.cfg.skin_decoder_mode != model.mira.cfg.skin_decoder_mode
            or model.training
            or not model.mira.codec.training
            or not trusted_source_skin_registry
        ):
            raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_CODEC_TRAINER_POLICY")
        gradient_court_policy.validate()
        # Motion supervision is a distinct source-native family. Its weight
        # is bound to the training checkpoint and NEVER silently enabled by
        # merely receiving motion-shaped arrays from a generated scene.
        if (
            type(pose_consequence_weight) not in (int,float)
            or not __import__("math").isfinite(pose_consequence_weight)
            or pose_consequence_weight<0
        ):
            raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_POSE_LOSS_POLICY")
        if (
            type(source_area_skin_weight) not in (int,float)
            or not __import__("math").isfinite(source_area_skin_weight)
            or source_area_skin_weight<0
        ):
            raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_SOURCE_AREA_POLICY")
        if (
            type(source_area_skin_simplex_kl_weight) not in (int,float)
            or not __import__("math").isfinite(source_area_skin_simplex_kl_weight)
            or source_area_skin_simplex_kl_weight<0
        ):
            raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_SOURCE_AREA_KL_POLICY")
        if (
            type(source_sparse_influence_weight) not in (float,int)
            or not __import__("math").isfinite(source_sparse_influence_weight)
            or source_sparse_influence_weight<0
        ):
            raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_SOURCE_SPARSE_POLICY")
        # Only the deployed decoder and its FSQ encoder are trainable.
        # Point-query mode does NOT optimize a disconnected dot-product
        # decoder; dot mode does NOT train the unused spatial decoder.
        mode = model.cfg.skin_decoder_mode
        encoder_prefixes = (
            "mira.codec.vertex_encode.", "mira.codec.joint_encode.",
            "mira.codec.latent_head.",
        )
        named = tuple(model.named_parameters())
        selected = {
            name for name, _ in named
            if (
                name.startswith("mira.codec.")
                if mode == "DOT_PRODUCT_BASELINE" else
                name.startswith(encoder_prefixes)
                or name.startswith("mira.spatial_decoder.")
            )
        }
        if not selected or {
            name for name, p in named if p.requires_grad
        } != selected:
            raise RuntimeError("RSS_VNEXT_EMBEDDED_MIRA_UPSTREAM_FREEZE_DRIFT")
        optimizer_ids = [
            id(p) for group in optimizer.param_groups for p in group["params"]
        ]
        selected_ids = {
            id(p) for name, p in named if name in selected
        }
        if (
            not selected_ids or len(optimizer_ids)!=len(set(optimizer_ids))
            or set(optimizer_ids)!=selected_ids
        ):
            raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_CODEC_OPTIMIZER_SCOPE_DRIFT")
        self.skin_decoder_mode = mode
        self.native_indexed_domain=bool(model.cfg.component_signed_field_enabled)
        if self.native_indexed_domain and mode!="POINT_QUERY_CROSS_ATTENTION":
            raise ValueError("RSS_VNEXT_NATIVE_D_POINT_QUERY_REQUIRED")
        self._trainable_mira_names = frozenset(selected)
        self.model = model
        self.optimizer = optimizer
        self.dataset_manifest_sha256 = dataset_manifest_sha256
        snapshot = {
            str(k): dict(v) for k,v in trusted_source_skin_registry.items()
        }
        self.trusted_registry = MappingProxyType({
            k: MappingProxyType(v) for k,v in snapshot.items()
        })
        self.registry_sha256 = _digest_json(snapshot)
        pose_snapshot={
            str(k):dict(v) for k,v in (trusted_source_pose_registry or {}).items()
        }
        self.trusted_source_pose_registry=MappingProxyType({
            k:MappingProxyType(v) for k,v in pose_snapshot.items()
        })
        self.pose_registry_sha256=_digest_json(pose_snapshot)
        self.pose_consequence_weight=float(pose_consequence_weight)
        area_snapshot={
            str(k):dict(v) for k,v in (trusted_source_area_registry or {}).items()
        }
        self.trusted_source_area_registry=MappingProxyType({
            k:MappingProxyType(v) for k,v in area_snapshot.items()
        })
        self.area_registry_sha256=_digest_json(area_snapshot)
        self.source_area_skin_weight=float(source_area_skin_weight)
        self.source_area_skin_simplex_kl_weight=float(source_area_skin_simplex_kl_weight)
        self.source_sparse_influence_weight=float(source_sparse_influence_weight)
        self.gradient_court_policy=gradient_court_policy
        self.config_sha256 = architecture_digest(model.cfg)
        # Codec-first uses a stationary upstream scene/mesh/causal-JOINT
        # conditioning distribution. no_grad() alone would NOT prevent
        # dropout or future upstream optimizer updates from moving labels.
        self._frozen_parameter_versions = tuple(
            (name, p._version) for name, p in model.named_parameters()
            if name not in self._trainable_mira_names
        )
        # Any change to an excluded parameter (including the unused decoder)
        # is forbidden during this stationary teacher encoding phase.
        live = {name for name, p in model.named_parameters() if p.requires_grad}
        if live != self._trainable_mira_names:
            raise RuntimeError("RSS_VNEXT_EMBEDDED_MIRA_UPSTREAM_FREEZE_DRIFT")
        self.optimizer_ownership = qualify_rss_vnext_optimizer_ownership_v1(
            model, optimizer,
        )
        self.frozen_upstream_state_sha256 = self._frozen_upstream_sha256()
        self._assert_scope()
        # The handoff policy binds the precise source-teacher supervision,
        # decoder mode and frozen upstream identity. It is not a resume SHA.
        self.phase_objective_policy_sha256 = _digest_json({
            "source_phase_schema": SCHEMA,
            **({"source_codec_domain":NATIVE_DOMAIN}
               if self.native_indexed_domain else {}),
            "skin_decoder_mode": self.skin_decoder_mode,
            "skin_registry_sha256": self.registry_sha256,
            "source_pose_registry_sha256": self.pose_registry_sha256,
            "source_area_registry_sha256": self.area_registry_sha256,
            "pose_consequence_weight": self.pose_consequence_weight,
            "source_area_skin_weight": self.source_area_skin_weight,
            "source_area_skin_simplex_kl_weight": self.source_area_skin_simplex_kl_weight,
            **({"source_sparse_influence_weight": self.source_sparse_influence_weight}
               if self.source_sparse_influence_weight > 0 else {}),
            "gradient_court_policy": asdict(self.gradient_court_policy),
            "source_surface_pooling_abi": MIRA_SOURCE_SURFACE_POOLING_ABI,
            "frozen_upstream_state_sha256": self.frozen_upstream_state_sha256,
            "architecture_digest": self.config_sha256,
        })
        self.step = 0

    def _frozen_upstream_sha256(self) -> str:
        # Full state includes buffers, not only trainable parameters. Hash at
        # stage entry/checkpoint boundaries and periodically during training.
        return _digest_json({
            name: source_surface_tensor_sha256(tensor)
            for name, tensor in self.model.state_dict().items()
            if name not in self._trainable_mira_names
        })

    def _assert_scope(self) -> None:
        model = self.model
        active_module = (
            "mira.codec." if self.skin_decoder_mode == "DOT_PRODUCT_BASELINE"
            else "mira.spatial_decoder."
        )
        if (
            model.training or not model.mira.codec.training
            or (
                model.mira.spatial_decoder.training
                != (self.skin_decoder_mode == "POINT_QUERY_CROSS_ATTENTION")
            )
            or any(
                module.training
                for name, module in model.named_modules()
                if not (
                    name == "mira.codec" or name.startswith("mira.codec.")
                    or (
                        self.skin_decoder_mode == "POINT_QUERY_CROSS_ATTENTION"
                        and (name == "mira.spatial_decoder"
                             or name.startswith(active_module))
                    )
                )
            )
        ):
            raise RuntimeError("RSS_VNEXT_EMBEDDED_MIRA_UPSTREAM_TRAIN_MODE_DRIFT")
        named = tuple(model.named_parameters())
        trainable = {name for name, p in named if p.requires_grad}
        if trainable != self._trainable_mira_names:
            raise RuntimeError("RSS_VNEXT_EMBEDDED_MIRA_UPSTREAM_FREEZE_DRIFT")
        versions = tuple(
            (name, p._version) for name, p in named
            if name not in self._trainable_mira_names
        )
        if versions != self._frozen_parameter_versions:
            raise RuntimeError("RSS_VNEXT_EMBEDDED_MIRA_UPSTREAM_PARAMETER_MUTATED")
        current = qualify_rss_vnext_optimizer_ownership_v1(
            model, self.optimizer,
        )
        if current.binding_sha256 != self.optimizer_ownership.binding_sha256:
            raise RuntimeError("RSS_VNEXT_EMBEDDED_MIRA_OPTIMIZER_PHASE_DRIFT")

    def _assert_frozen_state_identity(self) -> None:
        if self._frozen_upstream_sha256() != self.frozen_upstream_state_sha256:
            raise RuntimeError("RSS_VNEXT_EMBEDDED_MIRA_UPSTREAM_STATE_DRIFT")

    def objective(self, batch: RSSvNextEmbeddedMIRACodecBatchV1):
        model=self.model
        self._assert_scope()
        if (
            type(batch) is not RSSvNextEmbeddedMIRACodecBatchV1
            or not _hex(batch.source_binding_sha256)
            or not batch.source_qualification_key
            or not batch.admission_key
            or type(batch.scene) is not RSSvNextSceneState
            or type(batch.axis_teacher_sequence) is not AXISSequenceV6
            or (self.native_indexed_domain and (
                batch.topology_teacher_tokens is not None
                or type(batch.native_face_witness) is not NativeFaceLayerSamplesV1
            ))
            or (not self.native_indexed_domain and (
                not isinstance(batch.topology_teacher_tokens,Tensor)
                or batch.native_face_witness is not None
            ))
            or not isinstance(batch.source_dense_weights, Tensor)
        ):
            raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_SOURCE_BATCH_ABI")
        state=batch.scene
        if (
            state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
            or state.source_camera_authority!="UNKNOWN_NO_ORIGINAL_CAMERA_PROJECTION"
            or state.camera_features is not None
            or state.generated_view_count!=6
            or not _hex(state.generating_checkpoint_sha256)
            or (not self.native_indexed_domain and (
                batch.topology_teacher_tokens.ndim!=2
                or batch.topology_teacher_tokens.shape[0]!=1
                or batch.topology_teacher_tokens.dtype!=torch.long
            ))
            or batch.structural_memory.ndim!=3
            or batch.structural_memory.shape[0]!=1
            or batch.structural_memory.shape[-1]!=model.cfg.tessa.d_model
        ):
            raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_GENERATED_PRODUCT_SCENE_REQUIRED")
        sequence=batch.axis_teacher_sequence
        sequence.validate(model.axis.config)
        kinds=sequence.kind_ids[0]
        valid=sequence.attention_mask[0].bool()
        joints=torch.where(valid & (kinds==int(RigTokenKindV6.JOINT)))[0]
        skins=torch.where(valid & (kinds==int(RigTokenKindV6.SKIN_CODE)))[0]
        n_joints=int(joints.numel())
        if (
            n_joints<2
            or bool((joints==0).any())
            or len(skins)!=n_joints*model.cfg.skin_tokens_per_joint
            or (len(skins) and int(skins.min())<=int(joints.max()))
        ):
            raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_CAUSAL_JOINT_SKIN_DOMAIN")
        if self.native_indexed_domain:
            from .animation_ready_mesh import _normals_indexed
            from .humanoid_skin_capacity_v1 import qualify_humanoid_skin_capacity_v1
            w=batch.native_face_witness
            pre_receipt=self.trusted_registry.get(batch.admission_key)
            expected_native={
                "admission_status":NATIVE_TEACHER,
                "dataset_manifest_sha256":self.dataset_manifest_sha256,
                "source_qualification_key":batch.source_qualification_key,
                "source_binding_sha256":batch.source_binding_sha256,
                "scene_generator_binding_sha256":state.generating_checkpoint_sha256,
                "source_asset_sha256":w.source_asset_sha256,
                "native_face_witness_sha256":w.receipt_sha256(),
                "axis_teacher_sequence_sha256":axis_teacher_sequence_sha256_v6(sequence),
                "source_dense_weights_sha256":source_surface_tensor_sha256(batch.source_dense_weights),
                "source_rig_joint_reindex_proven":True,
                "full_source_weight_coverage":True,
                "source_rights_independently_verified":True,
                "source_codec_domain":NATIVE_DOMAIN,
                "scene_triplanes_sha256":source_surface_tensor_sha256(state.scene_triplanes),
                "structural_memory_sha256":source_surface_tensor_sha256(batch.structural_memory),
                "codec_source_encoder_pooling_abi":MIRA_SOURCE_SURFACE_POOLING_ABI,
            }
            if pre_receipt is None or any(pre_receipt.get(k)!=v for k,v in expected_native.items()):
                raise ValueError("RSS_VNEXT_NATIVE_D_SOURCE_ADMISSION_DRIFT")
            w.replay()
            if (w.vertices.device!=state.scene_triplanes.device
                or w.vertices.dtype!=state.scene_triplanes.dtype
                or bool((w.vertices.abs()>1.+1.e-5).any())):
                raise ValueError("RSS_VNEXT_NATIVE_D_CANONICAL_DOMAIN")
            qualify_humanoid_skin_capacity_v1(vertex_count=len(w.vertices),joint_count=n_joints)
            with torch.no_grad():
                rest=w.vertices.detach()[None]
                faces=w.faces.detach()
                h=model.iris.query(state.scene_triplanes,rest)["H"]
                normals=_normals_indexed(rest,faces).to(h.dtype)
                component=torch.empty(len(w.vertices),dtype=torch.long,device=faces.device)
                component.scatter_(0,faces.reshape(-1),w.face_component_ids.repeat_interleave(3))
                local=model.surface_mechanics_context.forward_indexed(
                    h=h,xyz=rest,faces=faces,normals=normals,
                    roles=model.presentation_role_head(h),regions=model.semantic(h),
                    afford=model.affordance(h),vertex_component_ids=component,
                    face_component_ids=w.face_component_ids,
                ).detach()
                structural=model._structural_memory(state,None)
                if not torch.equal(structural,batch.structural_memory):
                    raise ValueError("RSS_VNEXT_NATIVE_D_FROZEN_MEMORY_DRIFT")
                memory=model._control_memory(state,structural,None)
                joints_hidden=model.axis(memory,sequence)["hidden"][:,joints-1].detach()
            digest=w.receipt_sha256()
        else:
            # Reject altered topology/AXIS bytes BEFORE student mesh decoding.
            # A forged batch must not invoke a variable-cost grammar from a
            # launcher-unadmitted source tensor.
            pre_receipt=self.trusted_registry.get(batch.admission_key)
            if (
                pre_receipt is None
                or pre_receipt.get("admission_status")!=_TEACHER
                or pre_receipt.get("dataset_manifest_sha256")!=self.dataset_manifest_sha256
                or pre_receipt.get("source_binding_sha256")!=batch.source_binding_sha256
                or pre_receipt.get("source_qualification_key")!=batch.source_qualification_key
                or pre_receipt.get("scene_generator_binding_sha256")!=state.generating_checkpoint_sha256
                or pre_receipt.get("mesh_teacher_tokens_sha256")!=source_surface_tensor_sha256(batch.topology_teacher_tokens)
                or pre_receipt.get("axis_teacher_sequence_sha256")!=axis_teacher_sequence_sha256_v6(sequence)
                or pre_receipt.get("codec_source_encoder_pooling_abi")!=MIRA_SOURCE_SURFACE_POOLING_ABI
            ):
                raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_SOURCE_ADMISSION_DRIFT")
            # Source rig/skin must be reindexed to the SAME discrete TESSA mesh.
            # Student rest refinement is a hypothesis; no source-native topology
            # is smuggled into inference. Detach shared state in codec-first phase.
            with torch.no_grad():
                mesh=model.build_mesh_candidate(
                    state,batch.topology_teacher_tokens[0],
                    source_authority="TEACHER_FORCED_TRAINING_ONLY",
                )
                memory=model._control_memory(state,batch.structural_memory,mesh)
                axis_logits=model.axis(memory,sequence)
                joints_hidden=axis_logits["hidden"][:,joints-1].detach()
                local=mesh.local_features.detach()
                rest=mesh.rest_vertices_iris.detach()
                normals=mesh.normals.detach()
            digest=axis_mesh_teacher_address_digest_v1(mesh)
            faces=mesh.faces
        # Independently observed source skin is a TEACHER, not a parameter
        # to be optimized through the codec's input encoder. Detach before
        # MIRA encode so an autograd-marked input cannot silently learn its
        # own target or source geometry.
        weights=batch.source_dense_weights.detach()
        v=rest.shape[1]
        if (
            weights.shape!=(1,v,n_joints)
            or not torch.is_floating_point(weights)
            or weights.device!=local.device
            or not bool(torch.isfinite(weights).all())
            or bool((weights<0).any()) or bool((weights>1).any())
            or not bool(torch.allclose(
                weights.sum(-1), torch.ones_like(weights[...,0]),
                atol=1e-6,rtol=0.,
            ))
        ):
            raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_SOURCE_WEIGHT_SIMPLEX_DOMAIN")
        if not self.native_indexed_domain:
            expected={
                "admission_status":_TEACHER,
                "dataset_manifest_sha256":self.dataset_manifest_sha256,
                "source_binding_sha256":batch.source_binding_sha256,
                "source_qualification_key":batch.source_qualification_key,
                "scene_generator_binding_sha256":state.generating_checkpoint_sha256,
                "mesh_teacher_tokens_sha256":source_surface_tensor_sha256(batch.topology_teacher_tokens),
                "mesh_teacher_address_digest":digest,
                "axis_teacher_sequence_sha256":axis_teacher_sequence_sha256_v6(sequence),
                "source_dense_weights_sha256":source_surface_tensor_sha256(weights),
                "source_mesh_face_reindex_proven":True,
                "source_rig_joint_reindex_proven":True,
                "full_source_weight_coverage":True,
                "teacher_semantics":"SOURCE_NATIVE_DENSE_SKIN_NOT_INFERRED_WEIGHTS",
                "codec_feature_abi":"IRIS_LOCAL_H_PLUS_REST_XYZ__AXIS_CAUSAL_PRE_JOINT_H",
                "skin_decoder_mode":self.skin_decoder_mode,
                "codec_source_encoder_pooling_abi":MIRA_SOURCE_SURFACE_POOLING_ABI,
            }
            receipt=self.trusted_registry.get(batch.admission_key)
            if receipt is None or any(receipt.get(k)!=v for k,v in expected.items()):
                raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_SOURCE_ADMISSION_DRIFT")
        features=torch.cat((local,rest),dim=-1)
        codec=model.mira.codec
        if (
            features.shape[-1]!=codec.config.vertex_feature_dim
            or joints_hidden.shape[-1]!=codec.config.joint_feature_dim
        ):
            raise RuntimeError("RSS_VNEXT_EMBEDDED_MIRA_PRODUCT_CODEC_FEATURE_ABI")
        # Same frozen TESSA rest-mesh surface quadrature will be used when
        # AXIS regenerates source FSQ labels. Generated geometry affects
        # conditioning only; it does not become independent source truth.
        mass=tessa_vertex_surface_mass_v1(rest,faces)
        if self.skin_decoder_mode == "POINT_QUERY_CROSS_ATTENTION":
            # Source weights are consumed only by the FSQ teacher encoder.
            # The EXACT product point-query decoder sees hard-valued STE
            # codes, every TESSA vertex H/XYZ/normal and causal AXIS joint
            # states. No privileged source weights enter its input.
            ids, codes_ste, quantization_loss = (
                codec.source_ste_tokens_with_quantization_loss_v1(
                    weights, features, joints_hidden, surface_vertex_mass=mass,
                )
            )
            joint_mask = torch.ones(
                (1, n_joints), device=joints_hidden.device, dtype=torch.bool,
            )
            prediction = model.mira.spatial_decoder(
                local, rest, joints_hidden, codes_ste, joint_mask,
                vertex_normals=normals,
            ).weights
            reconstruction_loss = (surface_skin_smooth_l1_v1(prediction,weights,mass)
                                   if self.native_indexed_domain else F.smooth_l1_loss(prediction, weights))
            fit = {
                "token_ids": ids,
                "reconstructed_weights": prediction,
                "reconstruction_loss": reconstruction_loss,
                "quantization_loss": quantization_loss,
                "loss": reconstruction_loss + 0.05 * quantization_loss,
            }
        else:
            fit = codec(
                weights,features,joints_hidden,surface_vertex_mass=mass,
            )
        # D trains the exact embedded *dense base* decoder, before E's
        # causal PART hierarchy and hard support selection. The final
        # product decoder requires M* faces/joints and changes the base
        # distribution, so comparing it to this dense teacher fit is
        # invalid (even without geodesics when J exceeds sparse top-K).
        # Replay actual integer FSQ IDs using the SAME base parameters.
        # Product hierarchical and sparse parity is a separate E court.
        with torch.no_grad():
            if self.skin_decoder_mode=="POINT_QUERY_CROSS_ATTENTION":
                hard_codes=codec.quantizer.token_ids_to_codes(
                    fit["token_ids"],
                ).to(dtype=joints_hidden.dtype)
                hard=model.mira.spatial_decoder(
                    local,rest,joints_hidden,hard_codes,joint_mask,
                    vertex_normals=normals,
                ).weights
            else:
                hard=codec.decode_tokens(
                    fit["token_ids"],features,joints_hidden,
                )
            discrepancy=float((hard-fit["reconstructed_weights"]).abs().max().item())
        if discrepancy>1.e-5:
            raise RuntimeError("RSS_VNEXT_EMBEDDED_MIRA_HARD_RUNTIME_REPLAY_DRIFT")
        source_area_loss=None
        source_area_simplex_kl_loss=None
        area_faces=0
        area_measure=0.
        source_area_fields=(
            batch.source_area_rest_vertices,
            batch.source_area_faces,
            batch.source_area_face_mask,
        )
        area_requested=(
            any(value is not None for value in source_area_fields)
            or bool(batch.source_area_admission_key)
        )
        if (
            area_requested or self.source_area_skin_weight>0
            or self.source_area_skin_simplex_kl_weight>0
        ):
            if (
                self.source_area_skin_weight<=0
                and self.source_area_skin_simplex_kl_weight<=0
            ) or (
                # An admitted independent native SOURCE mesh is mandatory
                # for BOTH surface objectives. A predicted TESSA rest mesh
                # is conditioning, never a source quadrature teacher.
                any(value is None for value in source_area_fields)
                or not batch.source_area_admission_key
            ):
                raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_SOURCE_AREA_INCOMPLETE")
            area_rest,area_index,area_mask=source_area_fields
            if (
                not all(isinstance(t,Tensor) for t in source_area_fields)
                or area_rest.shape!=(1,v,3)
                or area_index.ndim!=2 or area_index.shape[1]!=3
                or area_index.dtype!=torch.long
                or area_mask.shape!=(area_index.shape[0],)
                or area_mask.dtype!=torch.bool
                or area_index.shape!=faces.shape
                or area_index.device!=faces.device
                or not torch.equal(area_index,faces)
                or (self.native_indexed_domain and not torch.equal(area_rest,rest))
                or any(t.device!=weights.device for t in source_area_fields)
            ):
                raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_SOURCE_AREA_FACE_REINDEX_DRIFT")
            row=self.trusted_source_area_registry.get(
                batch.source_area_admission_key
            )
            expected_area={
                "admission_status":("QUALIFIED_SOURCE_NATIVE_INDEXED_SKIN_AREA"
                    if self.native_indexed_domain else "QUALIFIED_SOURCE_TESSA_REINDEXED_SKIN_AREA"),
                "dataset_manifest_sha256":self.dataset_manifest_sha256,
                "source_qualification_key":batch.source_qualification_key,
                "source_binding_sha256":batch.source_binding_sha256,
                "scene_generator_binding_sha256":state.generating_checkpoint_sha256,
                "mesh_teacher_address_digest":digest,
                "source_dense_weights_sha256":source_surface_tensor_sha256(weights),
                "source_rest_vertices_sha256":source_surface_tensor_sha256(area_rest),
                "source_faces_sha256":source_surface_tensor_sha256(area_index),
                "source_face_mask_sha256":source_surface_tensor_sha256(area_mask),
                ("native_indexed_vertices_and_faces_proven" if self.native_indexed_domain
                 else "reindexed_tessa_vertices_and_faces_proven"):True,
                "source_area_authority":"INDEPENDENT_SOURCE_NATIVE_REST_MESH",
                "generated_view_is_source_area_teacher":False,
            }
            if row is None or any(
                row.get(k)!=v for k,v in expected_area.items()
            ):
                raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_SOURCE_AREA_RECEIPT_DRIFT")
            area_measurement=source_surface_area_skin_loss_v1(
                area_rest,area_index,
                fit["reconstructed_weights"],weights,
                source_face_mask=area_mask,
            )
            source_area_loss=area_measurement.loss
            source_area_simplex_kl_loss=area_measurement.simplex_kl_loss
            area_faces=area_measurement.qualified_source_face_count
            area_measure=area_measurement.qualified_source_surface_area

        pose_deform_loss=None
        hard_pose_discrepancy=None
        pose_count=0
        pose_fields=(
            batch.source_rest_vertices,batch.source_joint_skin_matrices,
            batch.source_posed_vertices,batch.source_pose_vertex_mask,
        )
        pose_requested=any(value is not None for value in pose_fields) or bool(
            batch.source_pose_admission_key
        )
        # An asset cannot supply incompatible independent rest geometries
        # to skin-area and posed-LBS teachers in the SAME training batch.
        # A matching mesh-address digest alone binds face indices, not
        # necessarily the continuous source-native vertex positions.
        if (
            area_requested and pose_requested
            and isinstance(batch.source_area_rest_vertices,Tensor)
            and isinstance(batch.source_rest_vertices,Tensor)
            and (
                batch.source_area_rest_vertices.shape!=batch.source_rest_vertices.shape
                or not torch.allclose(
                    batch.source_area_rest_vertices.to(torch.float64),
                    batch.source_rest_vertices.to(torch.float64),
                    atol=1e-6,rtol=0.,
                )
            )
        ):
            raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_SOURCE_REST_FAMILY_CONFLICT")
        if pose_requested or self.pose_consequence_weight>0:
            if (
                self.pose_consequence_weight<=0
                or any(value is None for value in pose_fields)
                or not batch.source_pose_admission_key
            ):
                raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_POSE_SUPERVISION_INCOMPLETE")
            rest_gt,mats_gt,posed_gt,valid_gt=pose_fields
            if (
                not all(isinstance(value,Tensor) for value in pose_fields)
                or rest_gt.shape!=(1,v,3)
                or (self.native_indexed_domain and not torch.equal(rest_gt,rest))
                or mats_gt.ndim!=5
                or mats_gt.shape[0]!=1
                or mats_gt.shape[2:]!=(n_joints,4,4)
                or mats_gt.shape[1]<1
                or mats_gt.shape[1]>64
                or posed_gt.shape!=(1,mats_gt.shape[1],v,3)
                or valid_gt.shape!=(1,mats_gt.shape[1],v)
                or valid_gt.dtype!=torch.bool
                or not bool(valid_gt.any())
                or any(value.device!=weights.device for value in pose_fields)
                or any(not bool(torch.isfinite(value).all())
                       for value in (rest_gt,mats_gt,posed_gt))
                or not bool(torch.allclose(
                    mats_gt[...,3,:],
                    torch.tensor([0.,0.,0.,1.],device=mats_gt.device,dtype=mats_gt.dtype)
                        .expand_as(mats_gt[...,3,:]),
                    atol=1e-5,rtol=0.,
                ))
            ):
                raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_SOURCE_POSE_DOMAIN")
            pose_row=self.trusted_source_pose_registry.get(
                batch.source_pose_admission_key
            )
            expected_pose={
                "admission_status":"QUALIFIED_NATIVE_POSED_LBS_VERTEX_TEACHER",
                "dataset_manifest_sha256":self.dataset_manifest_sha256,
                "source_qualification_key":batch.source_qualification_key,
                "source_binding_sha256":batch.source_binding_sha256,
                "scene_generator_binding_sha256":state.generating_checkpoint_sha256,
                "mesh_teacher_address_digest":digest,
                "axis_teacher_sequence_sha256":axis_teacher_sequence_sha256_v6(sequence),
                "source_rest_vertices_sha256":source_surface_tensor_sha256(rest_gt),
                "source_joint_skin_matrices_sha256":source_surface_tensor_sha256(mats_gt),
                "source_posed_vertices_sha256":source_surface_tensor_sha256(posed_gt),
                "source_pose_vertex_mask_sha256":source_surface_tensor_sha256(valid_gt),
                ("native_indexed_vertices_and_axis_joints" if self.native_indexed_domain
                 else "reindexed_tessa_vertices_and_axis_joints"):True,
                "pose_witness_source":"INDEPENDENT_SOURCE_NATIVE_ANIMATED_MESH",
                "generated_view_is_motion_teacher":False,
            }
            if pose_row is None or any(
                pose_row.get(key)!=value for key,value in expected_pose.items()
            ):
                raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_POSE_RECEIPT_DRIFT")
            # A source-native pose may include cloth, blend-shapes,
            # secondary motion, or non-LBS deformations. Such residuals
            # must NOT be attributed to the MIRA skin codec. Independently
            # replay the ORIGINAL dense skin and source matrices first;
            # refuse to teach effects that the product skin decoder cannot
            # represent. These witnesses are in canonical asset units.
            with torch.no_grad():
                source_lbs=posed_lbs_from_joint_matrices(
                    rest_gt,weights.to(rest_gt.dtype),mats_gt,
                )
                residual=(source_lbs-posed_gt).abs()[
                    valid_gt.unsqueeze(-1).expand_as(posed_gt)
                ]
                teacher_lbs_max=float(residual.max().item())
            if teacher_lbs_max>1e-4:
                raise ValueError(
                    "RSS_VNEXT_EMBEDDED_MIRA_SOURCE_POSE_NOT_LBS_EXPLAINABLE"
                )
            # LBS skin weights are NOT observable if every joint in an
            # animation moves with the same rigid transform. In particular,
            # a single Idle pose cannot teach influence. Require actual
            # per-vertex disagreement between *source* joint transports,
            # and exclude uninformative poses from the codec consequence.
            ones=torch.ones(
                (1,v,1),device=rest_gt.device,dtype=rest_gt.dtype,
            )
            hom=torch.cat((rest_gt,ones),dim=-1)
            transported=torch.einsum(
                "bpjkc,bvc->bpvjk",mats_gt,hom,
            )[..., :3]
            spread=(
                transported.amax(dim=3)-transported.amin(dim=3)
            ).abs().amax(dim=-1)
            informative=valid_gt & (spread>1e-5)
            if not bool(informative.any()):
                raise ValueError(
                    "RSS_VNEXT_EMBEDDED_MIRA_POSE_UNINFORMATIVE_FOR_SKIN"
                )
            predicted_pose=posed_lbs_from_joint_matrices(
                rest_gt,fit["reconstructed_weights"].to(rest_gt.dtype),mats_gt,
            )
            pose_point_errors=F.smooth_l1_loss(
                predicted_pose,posed_gt,reduction="none",
            ).mean(dim=-1)
            pose_deform_loss=pose_point_errors[informative].mean()
            pose_count=int(informative.sum().item())
            with torch.no_grad():
                hard_posed=posed_lbs_from_joint_matrices(
                    rest_gt,hard.to(rest_gt.dtype),mats_gt,
                )
                hard_pose_discrepancy=float(
                    (hard_posed-predicted_pose.detach()).abs().max().item()
                )
            if hard_pose_discrepancy>1.e-5:
                raise RuntimeError("RSS_VNEXT_EMBEDDED_MIRA_POSE_TOKEN_REPLAY_DRIFT")
        # UniRig-style independent zero/nonzero influence balancing.
        # Only independently admitted dense source skin supplies the target.
        # The group means prevent the many true-zero channels from
        # overwhelming tiny but mechanically important nonzero influences.
        sparse_loss=None
        if self.source_sparse_influence_weight>0:
            live_error=(fit["reconstructed_weights"]-weights).abs()
            sparse_zero=weights<1.e-5
            sparse_nonzero=~sparse_zero
            groups=[]
            if bool(sparse_zero.any()):
                groups.append(live_error[sparse_zero].mean())
            if bool(sparse_nonzero.any()):
                groups.append(live_error[sparse_nonzero].mean())
            if not groups:
                raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_NO_QUALIFIED_INFLUENCE")
            sparse_loss=torch.stack(groups).mean()
        with torch.no_grad():
            error=(fit["reconstructed_weights"].detach()-weights).abs()
            zero=weights<1.e-5
            nonzero=~zero
            zero_error=float(error[zero].mean().item()) if bool(zero.any()) else None
            nonzero_error=float(error[nonzero].mean().item()) if bool(nonzero.any()) else None
        return RSSvNextEmbeddedMIRACodecResultV1(
            loss=fit["loss"] + (
                self.pose_consequence_weight*pose_deform_loss
                if pose_deform_loss is not None else 0.
            ) + (
                self.source_area_skin_weight*source_area_loss
                if source_area_loss is not None else 0.
            ) + (
                self.source_area_skin_simplex_kl_weight*source_area_simplex_kl_loss
                if source_area_simplex_kl_loss is not None else 0.
            ) + (
                self.source_sparse_influence_weight*sparse_loss
                if sparse_loss is not None else 0.
            ),reconstruction_loss=fit["reconstruction_loss"],
            quantization_loss=fit["quantization_loss"],token_ids=fit["token_ids"],
            mesh_address_digest=digest,
            hard_decoder_replay_max_abs_error=discrepancy,
            source_pose_deformation_loss=pose_deform_loss,
            qualified_pose_vertex_count=pose_count,
            hard_token_pose_replay_max_abs_error=hard_pose_discrepancy,
            sparse_zero_influence_error=zero_error,
            sparse_nonzero_influence_error=nonzero_error,
            source_sparse_balanced_influence_loss=sparse_loss,
            source_area_skin_loss=source_area_loss,
            source_area_skin_simplex_kl_loss=source_area_simplex_kl_loss,
            qualified_source_area_faces=area_faces,
            qualified_source_surface_area=area_measure,
            source_codec_domain=NATIVE_DOMAIN if self.native_indexed_domain else "D_QUALIFIED_TOKEN_MESH_BASE_CODEC",
        )

    def _audit_codec_task_gradients(self, result: RSSvNextEmbeddedMIRACodecResultV1) -> dict:
        # Exact admitted objective decomposition, never the already summed
        # fit.loss plus its component losses (would double-count gradients).
        families={
            "source_dense_weights":(result.reconstruction_loss,1.),
            "fsq_quantization":(result.quantization_loss,.05),
        }
        if result.source_pose_deformation_loss is not None:
            families["source_native_posed_LBS"]=(
                result.source_pose_deformation_loss,self.pose_consequence_weight,
            )
        if (
            result.source_area_skin_loss is not None
            and self.source_area_skin_weight>0
        ):
            families["source_area_skin"]=(
                result.source_area_skin_loss,self.source_area_skin_weight,
            )
        if (
            result.source_area_skin_simplex_kl_loss is not None
            and self.source_area_skin_simplex_kl_weight>0
        ):
            families["source_area_skin_simplex_kl"]=(
                result.source_area_skin_simplex_kl_loss,
                self.source_area_skin_simplex_kl_weight,
            )
        if result.source_sparse_balanced_influence_loss is not None:
            families["source_sparse_balanced_influence"]=(
                result.source_sparse_balanced_influence_loss,
                self.source_sparse_influence_weight,
            )
        report=audit_rss_vnext_gradient_interference_v1(
            named_parameters=tuple(
                (name,param)
                for name,param in self.model.named_parameters()
                if name in self._trainable_mira_names
            ),
            loss_terms=families,policy=self.gradient_court_policy,
        )
        report["codec_stage_step_before_update"]=self.step
        report["dataset_manifest_sha256"]=self.dataset_manifest_sha256
        report["source_registries_sha256"]={
            "skin":self.registry_sha256,
            "pose":self.pose_registry_sha256,
            "area":self.area_registry_sha256,
        }
        return report

    def assert_pilot_batch_source_asset_v1(
        self, batch: RSSvNextEmbeddedMIRACodecBatchV1,
        expected_source_asset_sha256: str,
    ) -> None:
        """D codec must never learn a VAL batch hidden in a TRAIN envelope."""
        receipt = self.trusted_registry.get(getattr(batch, "admission_key", None))
        if (
            not _hex(expected_source_asset_sha256)
            or receipt is None
            or receipt.get("source_asset_sha256") != expected_source_asset_sha256
            or receipt.get("dataset_manifest_sha256") != self.dataset_manifest_sha256
        ):
            raise RuntimeError("RSS_VNEXT_MIRA_PILOT_BATCH_ASSET_IDENTITY_DRIFT")

    def train_step(self, batch: RSSvNextEmbeddedMIRACodecBatchV1):
        self._assert_scope()
        if self.step % 128 == 0:
            self._assert_frozen_state_identity()
        for name, parameter in self.model.named_parameters():
            if name not in self._trainable_mira_names:
                parameter.grad = None
        self.optimizer.zero_grad(set_to_none=True)
        result=self.objective(batch)
        if (
            self.gradient_court_policy.every_n_steps>0
            and self.step%self.gradient_court_policy.every_n_steps==0
        ):
            result=replace(result,gradient_interference_report=(
                self._audit_codec_task_gradients(result)
            ))
        result.loss.backward()
        # The deployed point-query decoder is an essential D-stage owner,
        # not an optional auxiliary head. Detect an unconnected trainable
        # branch BEFORE any AdamW moment or model update is allowed.
        required=("mira.codec.",)
        if self.skin_decoder_mode=="POINT_QUERY_CROSS_ATTENTION":
            required+=("mira.spatial_decoder.",)
        for prefix in required:
            grads=[
                p.grad for name,p in self.model.named_parameters()
                if name in self._trainable_mira_names
                and name.startswith(prefix)
            ]
            if not grads or not any(g is not None for g in grads):
                raise RuntimeError(
                    "RSS_VNEXT_MIRA_CODEC_REQUIRED_TRAINABLE_GRADIENT_MISSING:"
                    +prefix
                )
            if any(
                g is not None
                and (g.is_sparse or not bool(torch.isfinite(g).all()))
                for g in grads
            ):
                raise RuntimeError(
                    "RSS_VNEXT_MIRA_CODEC_REQUIRED_TRAINABLE_GRADIENT_NONFINITE:"
                    +prefix
                )
        torch.nn.utils.clip_grad_norm_(
            (p for name, p in self.model.named_parameters()
             if name in self._trainable_mira_names),
            1.,error_if_nonfinite=True,
        )
        self.optimizer.step()
        self.step+=1
        return result

    def export_phase_handoff(self, path: str | Path):
        """Transfer THIS model's embedded, source-trained codec, not an external VAE.

        The structural phase owns its own optimizer and source registries.
        Only actual trained steps may be exported. No stage has permission
        to label the exported skin as teacher-free ProductProof.
        """
        from .training_phase_handoff_v1 import (
            export_rss_vnext_training_phase_handoff_v1,
        )
        self._assert_scope()
        self._assert_frozen_state_identity()
        return export_rss_vnext_training_phase_handoff_v1(
            path, model=self.model,
            source_kind="MIRA_CODEC", target_kind="STRUCTURAL",
            source_global_step=self.step,
            dataset_manifest_sha256=self.dataset_manifest_sha256,
            source_objective_policy_sha256=self.phase_objective_policy_sha256,
            source_optimizer_binding_sha256=self.optimizer_ownership.binding_sha256,
            architecture_id=self.model.architecture_id,
            architecture_digest=self.config_sha256,
        )

    def save_checkpoint(self, path: str | Path) -> None:
        """Resume codec-first source training, not export a ProductRelease."""
        self._assert_scope()
        self._assert_frozen_state_identity()
        target=Path(path)
        target.parent.mkdir(parents=True,exist_ok=True)
        payload={
            "schema":SCHEMA,
            "skin_decoder_mode":self.skin_decoder_mode,
            "trainable_parameter_names":sorted(self._trainable_mira_names),
            "dataset_manifest_sha256":self.dataset_manifest_sha256,
            "registry_sha256":self.registry_sha256,
            "pose_registry_sha256":self.pose_registry_sha256,
            "pose_consequence_weight":self.pose_consequence_weight,
            "area_registry_sha256":self.area_registry_sha256,
            "source_area_skin_weight":self.source_area_skin_weight,
            "source_area_skin_simplex_kl_weight":self.source_area_skin_simplex_kl_weight,
            "source_sparse_influence_weight":self.source_sparse_influence_weight,
            "gradient_court_policy":asdict(self.gradient_court_policy),
            "model_config_sha256":self.config_sha256,
            "codec_source_encoder_pooling_abi":MIRA_SOURCE_SURFACE_POOLING_ABI,
            "frozen_upstream_state_sha256":self.frozen_upstream_state_sha256,
            "optimizer_ownership_sha256":self.optimizer_ownership.binding_sha256,
            "step":self.step,
            "codec_state_dict":self.model.mira.codec.state_dict(),
            "spatial_decoder_state_dict":(
                self.model.mira.spatial_decoder.state_dict()
                if self.skin_decoder_mode == "POINT_QUERY_CROSS_ATTENTION"
                else {}
            ),
            "optimizer":self.optimizer.state_dict(),
            "torch_cpu_rng":torch.get_rng_state(),
            "torch_cuda_rng":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "cuda_device_count":torch.cuda.device_count() if torch.cuda.is_available() else 0,
        }
        with tempfile.NamedTemporaryFile(
            dir=target.parent,prefix="miracodec-",suffix=".pt",delete=False,
        ) as stream:
            tmp=Path(stream.name)
        try:
            torch.save(payload,tmp)
            os.replace(tmp,target)
        finally:
            tmp.unlink(missing_ok=True)

    def load_checkpoint(self, path: str | Path) -> None:
        self._assert_scope()
        self._assert_frozen_state_identity()
        payload=torch.load(Path(path),map_location="cpu",weights_only=True)
        if (
            payload.get("schema")!=SCHEMA
            or payload.get("skin_decoder_mode")!=self.skin_decoder_mode
            or payload.get("trainable_parameter_names")!=sorted(self._trainable_mira_names)
            or payload.get("dataset_manifest_sha256")!=self.dataset_manifest_sha256
            or payload.get("registry_sha256")!=self.registry_sha256
            or payload.get("pose_registry_sha256")!=self.pose_registry_sha256
            or payload.get("pose_consequence_weight")!=self.pose_consequence_weight
            or payload.get("area_registry_sha256")!=self.area_registry_sha256
            or payload.get("source_area_skin_weight")!=self.source_area_skin_weight
            or payload.get("source_area_skin_simplex_kl_weight")!=self.source_area_skin_simplex_kl_weight
            or payload.get("source_sparse_influence_weight",0.)!=self.source_sparse_influence_weight
            or payload.get("gradient_court_policy")!=asdict(self.gradient_court_policy)
            or payload.get("model_config_sha256")!=self.config_sha256
            or payload.get("codec_source_encoder_pooling_abi")!=MIRA_SOURCE_SURFACE_POOLING_ABI
            or payload.get("frozen_upstream_state_sha256")!=self.frozen_upstream_state_sha256
            or payload.get("optimizer_ownership_sha256")!=self.optimizer_ownership.binding_sha256
            or type(payload.get("step")) is not int or payload["step"]<0
            or payload.get("cuda_device_count")!=(torch.cuda.device_count() if torch.cuda.is_available() else 0)
            or not isinstance(payload.get("torch_cuda_rng"),list)
        ):
            raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_SOURCE_CODEC_RESUME_DRIFT")
        if self.skin_decoder_mode == "POINT_QUERY_CROSS_ATTENTION":
            if not isinstance(payload.get("spatial_decoder_state_dict"), dict):
                raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_SOURCE_CODEC_RESUME_DRIFT")
        elif payload.get("spatial_decoder_state_dict") != {}:
            raise ValueError("RSS_VNEXT_EMBEDDED_MIRA_SOURCE_CODEC_RESUME_DRIFT")
        self.model.mira.codec.load_state_dict(payload["codec_state_dict"],strict=True)
        if self.skin_decoder_mode == "POINT_QUERY_CROSS_ATTENTION":
            self.model.mira.spatial_decoder.load_state_dict(
                payload["spatial_decoder_state_dict"], strict=True,
            )
        # load_state_dict increments PyTorch Parameter._version even for the
        # byte-identical frozen DOT decoder that shares the FSQ codec. Verify
        # ALL non-trainable state bytes against the original frozen snapshot
        # before rebinding version counters after this controlled restore.
        self._assert_frozen_state_identity()
        self._frozen_parameter_versions = tuple(
            (name, p._version) for name, p in self.model.named_parameters()
            if name not in self._trainable_mira_names
        )
        self.optimizer.load_state_dict(payload["optimizer"])
        self.step=payload["step"]
        torch.set_rng_state(payload["torch_cpu_rng"])
        if torch.cuda.is_available() and payload["torch_cuda_rng"]:
            torch.cuda.set_rng_state_all(payload["torch_cuda_rng"])


__all__ = [
    "RSSvNextEmbeddedMIRACodecBatchV1",
    "RSSvNextEmbeddedMIRACodecResultV1",
    "RSSvNextEmbeddedMIRASourceCodecTrainerV1",
]
