from __future__ import annotations

"""RSS.vNext neural execution contracts.

One model, specialized trainable experts. Two observed views only.
This code creates *proposals*. Canonical geometry, controller and drawable
authority remain with the bounded, source-grounded Compiler.
"""
from dataclasses import dataclass, field

import torch

from models.iris.vnext.contracts_v1 import IRISVNextConfigV1
from models.tessa.v3.config_v3 import TESSAStructuralizerConfigV3
from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6
from .semantic_geometry_prior import RSSvNextSemanticRoleSchema
from .humanoid_semantic_auxiliary_v1 import humanoid_taxonomy_sha256_v1
from .humanoid_body_template_alignment_v1 import template_identity_v1


@dataclass(frozen=True)
class RSSvNextConfig:
    iris: IRISVNextConfigV1 = field(default_factory=IRISVNextConfigV1)
    tessa: TESSAStructuralizerConfigV3 = field(default_factory=TESSAStructuralizerConfigV3)
    # Checkpoint-bound construction selection. REQUIRE_EXPLICIT_MATERIAL
    # selects the indexed native material graph; legacy signed/token paths
    # remain explicit historical checkpoint/research policies during cutover.
    tessa_surface_requirement: str = "REQUIRE_SIGNED_IRIS_SURFACE"

    # This is the actual product observation contract. No external 8-view path.
    observed_views: int = 2
    # In product six-generated-view reconstruction, the original source
    # patch tokens MUST reach the same H(x) decoder without invented cameras.
    # A checkpoint without this field is a different, incompatible graph.
    original_source_direct_h_conditioning: bool = True
    # Total observations + predictions (NOT count of added images):
    # 0=disabled; 6=>2 source+4 predictions; 8=>2 source+6 predictions.
    constructed_total_views: int = 0
    query_grid_side: int = 8  # geometry probes, not source/teacher mesh vertices
    region_slots: int = 32   # anonymous region hypotheses; unknown explicitly represented
    component_signed_field_enabled: bool = False  # explicit independent CLOSED slot SDF ABI
    # Explicit renderer-trainable 2D/3D presentation roles, NOT morphology or rig.
    # Same four role order as RealSaS is the baseline; six requires six real
    # source-renderable role definitions and a new schema ID.
    semantic_role_names: tuple[str, ...] = (
        "secondary_form", "focal_detail", "primary_form", "outer_covering",
    )
    semantic_role_schema_id: str = "RSS.vNext.SemanticPresentationRoles.FourWayResearch.v1"
    semantic_evidence_channels: int = 4  # must agree with above schema
    affordance_classes: int = 9
    graphics_channels: int = 5  # explicit RGB logits (3) + density + uncertainty
    surface_material_opacity_enabled: bool = False  # separate H projection; not volume density
    relation_width: int = 256
    # Product never consumes drawable/cut/attachment affinities without
    # separately admitted intervention teachers. Research retains the head.
    typed_region_relation_policy: str = "PRODUCT_NO_TYPED_RELATIONS"
    attachment_face_conditioning_policy: str = "FACE_ONLY_V1"
    control_hidden_dim: int = 384
    control_layers: int = 8
    axis_conditioning_policy: str = "LAYERWISE_SURFACE_ARTICULATION_CAUSAL_MASS_PRESERVING_V2"
    articulation_probe_side: int = 16  # soft premesh support, not extraction
    # Actor-local material codec and jointly conditioned exchangeable flow.
    # Separate capacity from retired token-stream mesh grammar, no truncation.
    material_domain_policy: str = "EXPLICIT_INDEXED_MATERIAL_FULL_CARRIER_V12"
    material_latent_width: int = 32
    material_pool_tokens: int = 32
    material_layers: int = 3
    material_vertex_cap: int = 131072
    # Disabled legacy defaults; record trials must explicitly bind every parameter.
    material_record_cell_origin: tuple[float,float,float] = (-1.,-1.,-1.)
    material_record_cell_spacing: float = 0.
    material_record_max_vertices: int = 0
    material_record_code_width: int = 0
    # Historical defaults preserve exact old checkpoint layout. The native
    # capacity preset explicitly selects the single record-only owner graph.
    material_native_only_graph: bool = False
    material_flow_hidden_dim: int = 0
    material_flow_layers: int = 0
    material_flow_heads: int = 0
    material_cell_mixture_components: int = 0
    material_pose_context_layers: int = 0
    material_edit_context_layers: int = 0
    material_structure_modes: int = 0
    material_slr_policy: str = "E2_DIRECT_SUPERVISION"
    material_native_local_trs_readout: bool = False
    material_native_graph_readout_policy: str = "CAUSAL_JOINT_V1"
    control_heads: int = 8
    # Pieta has 495 native joint slots: 495 JOINT + 495 FRAME + 4*495 FSQ
    # tokens plus grammar sections require at least 2978 event slots. 2048
    # silently blocked that real-source architecture before training.
    # This is representational headroom, NOT validated full-sequence GPU fit.
    control_max_seq: int = 4096
    # AXIS parent/chain pointers must address any admitted native joint slot.
    # Previous AXIS default 256 would CLAMP source pointer 494 to 256.
    control_max_pointer_entities: int = 1024
    # Disabled by default until source-qualified dense-rig curriculum is selected.
    axis_dense_joint_structure_boost: float = 0.
    axis_dense_joint_threshold: int = 64
    # Old checkpoints force a body-joint prefix. V2 provides predicted
    # anatomical role addresses on JOINT.pointer_b; intermediary joints
    # remain free to vary in number and never need Compiler reparenting.
    axis_body_role_policy: str = "LOCKED_PREFIX_V1"
    surface_conditioning_policy: str = "TOKEN_COUNT_V1"
    skeleton_context_policy: str = "LOCAL_JOINT_V1"
    # Candidate solver is explicitly selected until real-rig cost/parity admission.
    surface_geodesic_policy: str = "VERTEX_EDGE_V1"
    material_address_policy: str = "GEOMETRIC_NEAREST_V1"
    max_pair_queries: int = 2048
    skin_tokens_per_joint: int = 4
    skin_fsq_levels: tuple[int, ...] = (5, 5, 5, 5)
    skin_hidden_dim: int = 256
    # Research ablation: old dot product vs per-vertex attention to all
    # predicted causal SkinTokens. Select by qualified unseen data, not hype.
    skin_decoder_mode: str = "DOT_PRODUCT_BASELINE"
    skin_query_heads: int = 8
    skin_query_chunk: int = 1024
    # Learned MIRA weights must have exact zero support before LBS, FSQ
    # replay, Compiler and .rss export. 41 is the existing strict Go cap;
    # the product default K=8 is a baseline to be tuned on held-out rigs,
    # not a claim that every source rig has eight necessary influences.
    skin_max_influences: int = 8
    skin_support_policy: str = "STABLE_CAUSAL_TOPK_STRAIGHT_THROUGH_V1"
    # MIRA source-qualified 2-stage skin: P(group|vertex) * P(joint|group,vertex).
    # Unknown/unclaimed joints form an explicit fallback group; never infer a
    # semantic class from source bone names or arbitrary chain IDs.
    skin_group_mixture_policy: str = "AXIS_CAUSAL_CHAIN_LEARNED_MIXTURE_V1"
    # Humanoid-only optional MIRA production candidate: 4 rounds reciprocal
    # vertex-chain, 8 rounds reciprocal vertex-bone, plus a deterministic
    # mesh-edge surface geodesic derived from the SAME final Mstar and AXIS.
    # No feature-ready/product-release claim; needs source-qualified fitting.
    # Explicitly enable only in a checkpoint trained with a separately
    # qualified mechanical-part membership receipt. Until then each chain
    # remains distinct; no claim that a shared root implies a whole wing.
    axis_mechanical_part_policy: str = "DEFER_UNTIL_SOURCE_QUALIFIED_V1"
    # V1 humanoid core plus *arbitrary auxiliary attachments/anatomy*.
    # Labels are only populated after real independent source review.
    # Absent taxonomy leaves older checkpoints/functional behavior untouched.
    humanoid_auxiliary_class_labels: tuple[str, ...] = ()
    humanoid_auxiliary_class_kinds: tuple[str, ...] = ()
    humanoid_auxiliary_taxonomy_sha256: str = ""
    # Template may be an artist-approved standard preset or an authored
    # humanoid body skeleton, versioned with the immutable model release.
    # Empty = older token-only AXIS behavior. Non-empty preserves body
    # parent topology while permitting arbitrary auxiliary joint growth.
    humanoid_body_template_joint_names: tuple[str,...] = ()
    humanoid_body_template_parents: tuple[int,...] = ()
    humanoid_body_template_reference_xyz: tuple[tuple[float,float,float],...] = ()
    humanoid_body_template_sha256: str = ""
    # 128 tokens cap encoded only a handful of triangles and was a
    # proof-of-wiring configuration, not a generic product mesh capacity.
    # Incremental V3.1 decoding permits a bounded larger hypothesis; this is
    # still NOT evidence that a full high-poly topology can be generated.
    topology_decode_cap: int = 4096

    @property
    def uses_reciprocal_skin(self) -> bool:
        return self.skin_group_mixture_policy in (
            "HUMANOID_RECIPROCAL_GEODESIC_V1",
            "HUMANOID_TAILORRIG_RECIPROCAL_GEODESIC_V1",  # historical checkpoint ABI
        )

    def material_record_policy_v1(self):
        """Explicit checkpoint-bound native trial. No default patch capacity."""
        import math
        fields=(self.material_record_cell_origin,self.material_record_cell_spacing,
                self.material_record_max_vertices,self.material_record_code_width)
        if (type(fields[0]) is not tuple or len(fields[0])!=3
            or any(type(x) not in (float,int) or not math.isfinite(x) for x in fields[0])
            or type(fields[1]) not in (float,int) or not math.isfinite(fields[1])
            or type(fields[2]) is not int or type(fields[3]) is not int):
            raise ValueError("RSS_VNEXT_MATERIAL_RECORD_CONFIG")
        if self.material_domain_policy=="EXPLICIT_INDEXED_MATERIAL_FULL_CARRIER_V12":
            if fields!=((-1.,-1.,-1.),0.,0,0):
                raise ValueError("RSS_VNEXT_MATERIAL_RECORD_DISABLED_FIELDS")
            return None
        if (self.material_domain_policy not in ("ADAPTIVE_RECORD_NATIVE_TRIAL_V7",
                                               "ADAPTIVE_RECORD_CANONICAL_NATIVE_V8")
            or self.tessa_surface_requirement!="OPTIONAL_RESEARCH"
            or fields[1]<=0 or not 1<=fields[2]<=self.material_vertex_cap
            or not 1<=fields[3]<=4096):
            raise ValueError("RSS_VNEXT_MATERIAL_RECORD_TRIAL_CONFIG")
        from .material_record_address_v1 import MaterialRecordPolicyV1
        policy=MaterialRecordPolicyV1(fields[0],fields[1],fields[2],
            "ANATOMICAL_REFERENCE_V1" if self.material_domain_policy=="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            else "SOURCE_BIND_V1")
        policy.validate()
        return policy

    def validate(self) -> None:
        self.iris.validate()
        self.tessa.validate()
        if type(self.component_signed_field_enabled) is not bool:
            raise ValueError("RSS_VNEXT_COMPONENT_SIGNED_FIELD_CONFIG")
        if self.typed_region_relation_policy not in (
            "PRODUCT_NO_TYPED_RELATIONS", "RESEARCH_SOURCE_QUALIFIED",
        ):
            raise ValueError("RSS_VNEXT_TYPED_RELATION_POLICY_INVALID")
        if self.tessa_surface_requirement not in (
            "REQUIRE_SIGNED_IRIS_SURFACE", "OPTIONAL_RESEARCH",
            "REQUIRE_EXPLICIT_MATERIAL",
        ):
            raise ValueError("RSS_VNEXT_TESSA_SURFACE_POLICY_INVALID")
        if (self.tessa_surface_requirement=="REQUIRE_EXPLICIT_MATERIAL"
            and self.humanoid_body_template_joint_names
            and self.axis_body_role_policy!="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"):
            raise ValueError("MATERIAL_DYNAMIC_BODY_ROLE_POLICY_REQUIRED")
        self.semantic_role_schema().validate()
        if (
            self.humanoid_auxiliary_class_labels
            or self.humanoid_auxiliary_class_kinds
            or self.humanoid_auxiliary_taxonomy_sha256
        ):
            digest = humanoid_taxonomy_sha256_v1(
                self.humanoid_auxiliary_class_labels,
                self.humanoid_auxiliary_class_kinds,
            )
            if self.humanoid_auxiliary_taxonomy_sha256 != digest:
                raise ValueError("RSS_VNEXT_HUMANOID_AUX_TAXONOMY_HASH_DRIFT")
        if (
            self.humanoid_body_template_joint_names
            or self.humanoid_body_template_parents
            or self.humanoid_body_template_reference_xyz
            or self.humanoid_body_template_sha256
        ):
            digest=template_identity_v1(
                self.humanoid_body_template_joint_names,
                self.humanoid_body_template_parents,
                self.humanoid_body_template_reference_xyz,
            )
            if digest != self.humanoid_body_template_sha256:
                raise ValueError("RSS_VNEXT_HUMANOID_BODY_TEMPLATE_HASH_DRIFT")
        if type(self.surface_material_opacity_enabled) is not bool:
            raise ValueError("RSS_VNEXT_SURFACE_MATERIAL_OPACITY_POLICY")
        if self.graphics_channels != 5:
            raise ValueError("RSS_VNEXT_GRAPHICS_FIELD_REQUIRES_FIVE_TYPED_CHANNELS")
        if self.semantic_evidence_channels != len(self.semantic_role_names):
            raise ValueError("RSS_VNEXT_SEMANTIC_ROLE_FIELD_WIDTH_DRIFT")
        if self.observed_views != 2:
            raise ValueError("RSS_VNEXT_REQUIRES_EXACTLY_FRONT_BACK")
        if self.original_source_direct_h_conditioning is not True:
            raise ValueError("RSS_VNEXT_DIRECT_ORIGINAL_SOURCE_H_REQUIRED")
        if self.constructed_total_views not in (0, 6, 8):
            raise ValueError("RSS_VNEXT_TOTAL_VIEW_COUNT_INVALID")
        if not (2 <= self.query_grid_side <= 32):
            raise ValueError("RSS_VNEXT_QUERY_GRID_SIZE_INVALID")
        if min(
            self.region_slots, self.semantic_evidence_channels,
            self.affordance_classes, self.graphics_channels,
            self.relation_width, self.control_hidden_dim, self.control_layers,
            self.control_heads, self.control_max_seq, self.control_max_pointer_entities, self.max_pair_queries,
            self.skin_tokens_per_joint, self.skin_hidden_dim, self.topology_decode_cap,
        ) <= 0:
            raise ValueError("RSS_VNEXT_DIMENSION_INVALID")
        if self.control_hidden_dim % self.control_heads:
            raise ValueError("RSS_VNEXT_CONTROL_HEAD_DIVISIBILITY")
        if (self.control_max_seq > 16384
                or self.control_max_pointer_entities > 4096):
            raise ValueError("RSS_VNEXT_AXIS_CAUSAL_CAPACITY_POLICY")
        if (
            type(self.axis_dense_joint_structure_boost) not in (int,float)
            or not 0 <= self.axis_dense_joint_structure_boost <= 3.
            or type(self.axis_dense_joint_threshold) is not int
            or not 2 <= self.axis_dense_joint_threshold <= 4096
        ):
            raise ValueError("RSS_VNEXT_AXIS_DENSE_CURRICULUM_POLICY_INVALID")
        if self.material_address_policy not in ("GEOMETRIC_NEAREST_V1","QMAS_GEOMETRIC_GATE_V1"):
            raise ValueError("RSS_VNEXT_MATERIAL_ADDRESS_POLICY_INVALID")
        if self.surface_geodesic_policy not in ("VERTEX_EDGE_V1", "TRIANGLE_STEINER_V2"):
            raise ValueError("RSS_VNEXT_SURFACE_GEODESIC_POLICY_INVALID")
        if self.surface_geodesic_policy != "VERTEX_EDGE_V1" and not self.uses_reciprocal_skin:
            raise ValueError("RSS_VNEXT_GEODESIC_REQUIRES_RECIPROCAL_SKIN")
        if self.skeleton_context_policy not in ("LOCAL_JOINT_V1", "JOINT_CHAIN_PART_V1"):
            raise ValueError("RSS_VNEXT_SKELETON_CONTEXT_POLICY_INVALID")
        if self.skeleton_context_policy == "JOINT_CHAIN_PART_V1" and not self.uses_reciprocal_skin:
            raise ValueError("RSS_VNEXT_SKELETON_CONTEXT_REQUIRES_RECIPROCAL_SKIN")
        if self.surface_conditioning_policy not in ("TOKEN_COUNT_V1", "SURFACE_MEASURE_V1"):
            raise ValueError("RSS_VNEXT_SURFACE_CONDITIONING_POLICY_INVALID")
        if (self.material_domain_policy not in ("EXPLICIT_INDEXED_MATERIAL_FULL_CARRIER_V12",
                                                "ADAPTIVE_RECORD_NATIVE_TRIAL_V7",
                                                "ADAPTIVE_RECORD_CANONICAL_NATIVE_V8")
            or type(self.material_latent_width) is not int or not 4<=self.material_latent_width<=128
            or type(self.material_pool_tokens) is not int or not 2<=self.material_pool_tokens<=128
            or type(self.material_layers) is not int or not 1<=self.material_layers<=12
            or type(self.material_vertex_cap) is not int or not 3<=self.material_vertex_cap<=262144
            or self.iris.local_feature_dim%self.control_heads):
            raise ValueError("RSS_VNEXT_MATERIAL_DOMAIN_CONFIG")
        self.material_record_policy_v1()
        if (type(self.material_native_local_trs_readout) is not bool or
                (self.material_native_local_trs_readout and
                 self.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8")):
            raise ValueError("RSS_VNEXT_NATIVE_LOCAL_TRS_POLICY")
        if (self.material_native_graph_readout_policy not in ("CAUSAL_JOINT_V1","FACTORIZED_NATIVE_GRAPH_V1",
                                                               "FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1")
                or (self.material_native_graph_readout_policy!="CAUSAL_JOINT_V1"
                    and not self.material_native_local_trs_readout)):
            raise ValueError("RSS_VNEXT_NATIVE_GRAPH_READOUT_POLICY")
        if self.material_native_graph_readout_policy=="FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1":
            from .busted_humanoid_taxonomy_v2 import uses_factorized_joint_functions_v8
            if not uses_factorized_joint_functions_v8(self):
                raise ValueError("RSS_VNEXT_NATIVE_GRAPH_STRUCTURE_TAXONOMY")
        flow_dims=(self.material_flow_hidden_dim,self.material_flow_layers,
                   self.material_flow_heads,self.material_cell_mixture_components)
        if (type(self.material_native_only_graph) is not bool
                or any(type(x) is not int or x<0 for x in flow_dims)
                or ((self.material_native_only_graph or any(flow_dims))
                    and self.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8")
                or (any(flow_dims) and not all(flow_dims))):
            raise ValueError("RSS_VNEXT_NATIVE_CAPACITY_POLICY")
        if any(flow_dims):
            w,l,heads,mix=flow_dims
            if w%heads or not 16<=w<=2048 or not 1<=l<=32 or not 1<=mix<=128:
                raise ValueError("RSS_VNEXT_NATIVE_FLOW_CAPACITY")
        downstream=(self.material_pose_context_layers,self.material_edit_context_layers,self.material_structure_modes)
        if (any(type(x) is not int or not 0<=x<=16 for x in downstream)
                or (any(downstream) and self.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8")
                or self.material_structure_modes==1):
            raise ValueError("RSS_VNEXT_NATIVE_DOWNSTREAM_CAPACITY")
        if self.material_native_only_graph and self.control_max_seq<(
                self.control_max_pointer_entities*(2+self.skin_tokens_per_joint)+8):
            raise ValueError("RSS_VNEXT_NATIVE_AXIS_EVENT_ADDRESS_CAPACITY")
        if (self.material_slr_policy not in ("E0_GEOMETRY","E1_ANONYMOUS_SUBSET",
                "E2_DIRECT_SUPERVISION","E3_PREDICTED_CONDITIONING")
                or (self.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
                    and self.material_slr_policy!="E2_DIRECT_SUPERVISION")):
            raise ValueError("RSS_VNEXT_MATERIAL_SLR_POLICY")
        if type(self.articulation_probe_side) is not int or not 2<=self.articulation_probe_side<=32:
            raise ValueError("RSS_VNEXT_ARTICULATION_PROBE_BUDGET")
        if self.axis_conditioning_policy!="LAYERWISE_SURFACE_ARTICULATION_CAUSAL_MASS_PRESERVING_V2":
            raise ValueError("RSS_VNEXT_AXIS_CONDITIONING_POLICY")
        if self.axis_body_role_policy not in (
            "LOCKED_PREFIX_V1","ROLE_ADDRESSED_DYNAMIC_GRAPH_V2",
        ):
            raise ValueError("RSS_VNEXT_BODY_ROLE_PRODUCTION_POLICY_INVALID")
        if self.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2" and (
            not self.humanoid_body_template_joint_names
            or not self.humanoid_auxiliary_class_labels
            or self.skin_decoder_mode not in ("POINT_QUERY_CROSS_ATTENTION", "NATIVE_DUAL_RELATION_V1")
            or not self.uses_reciprocal_skin
            or not self.emits_mechanical_parts
        ):
            raise ValueError("RSS_VNEXT_HUMANOID_V2_ARCHITECTURE_INCOMPLETE")
        if self.attachment_face_conditioning_policy not in (
            "FACE_ONLY_V1","COMPONENT_SLR_V2",
        ) or (
            self.attachment_face_conditioning_policy=="COMPONENT_SLR_V2"
            and self.axis_body_role_policy!="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
        ):
            raise ValueError("RSS_VNEXT_ATTACHMENT_FACE_CONDITIONING_POLICY_INVALID")
        if self.skin_decoder_mode not in (
            "DOT_PRODUCT_BASELINE", "POINT_QUERY_CROSS_ATTENTION", "NATIVE_DUAL_RELATION_V1",
        ):
            raise ValueError("RSS_VNEXT_SKIN_DECODER_MODE_INVALID")
        if self.skin_decoder_mode == "NATIVE_DUAL_RELATION_V1" and (
            self.material_domain_policy != "ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or not self.material_native_only_graph
            or self.skin_tokens_per_joint != 4 or self.skin_fsq_levels != (5,5,5,5)
            or self.skin_hidden_dim != 512 or self.control_hidden_dim != 512
            or self.iris.local_feature_dim != 384 or self.skin_max_influences != 12
        ):
            raise ValueError("RSS_VNEXT_NATIVE_DUAL_SKIN_PROFILE_REQUIRED")
        if (
            type(self.skin_max_influences) is not int
            or not 1 <= self.skin_max_influences <= 41
            or self.skin_support_policy != "STABLE_CAUSAL_TOPK_STRAIGHT_THROUGH_V1"
            or self.skin_group_mixture_policy not in (
                "AXIS_CAUSAL_CHAIN_LEARNED_MIXTURE_V1",
                "HUMANOID_TAILORRIG_RECIPROCAL_GEODESIC_V1",  # historical checkpoint ABI only
                "HUMANOID_RECIPROCAL_GEODESIC_V1",
            )
            or self.axis_mechanical_part_policy not in (
                "DEFER_UNTIL_SOURCE_QUALIFIED_V1",
                "EMIT_SOURCE_QUALIFIED_PART_GRAPH_V1",
                "EMIT_NEUTRAL_CURRENT_PART_GRAPH_V2",
            )
        ):
            raise ValueError("RSS_VNEXT_SKIN_SUPPORT_POLICY_INVALID")
        if (
            self.skin_query_heads < 1 or self.skin_hidden_dim % self.skin_query_heads
            or self.skin_query_chunk < 1 or self.skin_query_chunk > 8192
        ):
            raise ValueError("RSS_VNEXT_SKIN_QUERY_CONFIG_INVALID")
        if any(level < 2 for level in self.skin_fsq_levels):
            raise ValueError("RSS_VNEXT_FSQ_LEVEL_INVALID")
        if self.topology_decode_cap > 131072:
            raise ValueError("RSS_VNEXT_TOPOLOGY_TOKEN_BUDGET_EXCEEDED")
        if self.iris.camera_feature_dim != 13:
            raise ValueError("RSS_VNEXT_CAMERA_CONTRACT_DRIFT")

    def semantic_role_schema(self) -> RSSvNextSemanticRoleSchema:
        return RSSvNextSemanticRoleSchema(
            roles=self.semantic_role_names, schema_id=self.semantic_role_schema_id,
        )

    @property
    def emits_mechanical_parts(self) -> bool:
        return self.axis_mechanical_part_policy in (
            "EMIT_SOURCE_QUALIFIED_PART_GRAPH_V1","EMIT_NEUTRAL_CURRENT_PART_GRAPH_V2")

    def axis_config(self) -> AXISRigProgramConfigV6:
        self.validate()
        vocab = 1
        for level in self.skin_fsq_levels:
            vocab *= level
        return AXISRigProgramConfigV6(
            scene_dim=self.tessa.d_model,
            hidden_dim=self.control_hidden_dim,
            layers=self.control_layers,
            conditioning_policy=self.axis_conditioning_policy,
            surface_bank_tokens=self.tessa.total_conditioning_tokens,
            articulation_input_dim=self.iris.local_feature_dim,
            skin_payload_only=True,
            material_joint_readout=True,
            native_local_trs_readout=self.material_native_local_trs_readout,
            factorized_native_graph=self.material_native_graph_readout_policy!="CAUSAL_JOINT_V1",
            native_graph_structure_categories=(len(self.humanoid_auxiliary_class_labels)+1
                if self.material_native_graph_readout_policy=="FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1" else 0),
            neutral_chain_part_readout=self.axis_mechanical_part_policy=="EMIT_NEUTRAL_CURRENT_PART_GRAPH_V2",
            allow_deform_forest=self.material_domain_policy=="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
            heads=self.control_heads,
            max_sequence_length=self.control_max_seq,
            max_pointer_entities=self.control_max_pointer_entities,
            skin_vocab_size=vocab,
        )

    def with_dense_auxiliary_capacity(
        self, *, joint_count: int, auxiliary_event_reserve: int = 512,
    ) -> "RSSvNextConfig":
        """Enlarge only the causal encoding budget, not learned quality.

        Every joint consumes JOINT + FRAME + pinned FSQ events. No silent
        bone truncation, checkpoint compatibility or GPU throughput claim.
        Bound by the #663 product maximum of 16384 events/4096 pointers.
        """
        from dataclasses import replace
        if (
            type(joint_count) is not int or not 1 <= joint_count <= 4096
            or type(auxiliary_event_reserve) is not int
            or not 8 <= auxiliary_event_reserve <= 16384
        ):
            raise ValueError("RSS_VNEXT_DENSE_AXIS_CAPACITY_REQUEST_INVALID")
        required=(
            joint_count*(2+self.skin_tokens_per_joint)
            +auxiliary_event_reserve
        )
        if required>16384:
            raise ValueError("RSS_VNEXT_DENSE_AXIS_SEQUENCE_CAPACITY_EXCEEDED")
        cfg=replace(
            self,
            control_max_seq=max(self.control_max_seq,required),
            control_max_pointer_entities=max(
                self.control_max_pointer_entities,joint_count,
            ),
        )
        cfg.validate()
        return cfg

    @classmethod
    def for_busted_product_v2(cls) -> "RSSvNextConfig":
        """Current broad-humanoid product architecture.

        Generic cls() remains an explicit legacy/checkpoint-compatible
        configuration. New product cohorts use this factory; it does
        NOT imply trained weights, source truth, or GPU qualification.
        """
        from .busted_humanoid_taxonomy_v2 import make_broad_humanoid_config_v2
        return make_broad_humanoid_config_v2(cls())

    @classmethod
    def tiny_for_test(cls) -> "RSSvNextConfig":
        return cls(
            tessa_surface_requirement="OPTIONAL_RESEARCH",
            typed_region_relation_policy="RESEARCH_SOURCE_QUALIFIED",
            iris=IRISVNextConfigV1(
                image_token_dim=32, scene_dim=32, camera_embed_dim=16,
                plane_size=2, plane_channels=8, field_hidden_dim=32,
                field_residual_blocks=2, local_feature_dim=32,
                attention_heads=4, scene_layers=1,
                scene_gradient_checkpointing=False,
                topology_width=32, topology_heads=4,
                topology_decoder_layers=1, topology_memory_tokens=8,
                topology_source_width=16, extraction_training_resolution=4,
                extraction_inference_resolution=(4, 4, 4),
                extraction_refinement_resolution=(4, 4, 4),
                extraction_field_query_chunk=16,
                extraction_cube_query_chunk=8,
                extraction_surface_query_chunk=16,
                extraction_inference_max_vertices=256,
                surface_witness_count=16,
            ),
            tessa=TESSAStructuralizerConfigV3(
                d_model=32, n_heads=4, decoder_layers=2,
                coordinate_bins=128, scene_memory_tokens=16,
                surface_memory_tokens=32, presentation_memory_tokens=16,
                conditioning_token_budget=64, memory_source_width=16,
                memory_refinement_layers=0, local_attention_window=128,
                query_chunk_size=16, gradient_checkpointing=False,
            ),
            query_grid_side=2, articulation_probe_side=4, material_latent_width=8, material_pool_tokens=4, material_layers=1, material_vertex_cap=256, region_slots=4, semantic_evidence_channels=4, affordance_classes=5,
            graphics_channels=5, relation_width=32,
            control_hidden_dim=32, control_layers=2,
            control_heads=4, control_max_seq=64, control_max_pointer_entities=16, skin_hidden_dim=32,
            topology_decode_cap=16,
        )


@dataclass
class RSSvNextSceneState:
    """Learned state and provenance kept together, with no teacher asset fields."""
    observed_rgba: torch.Tensor
    camera_features: torch.Tensor | None  # None: no original camera observed
    observed_image_tokens: torch.Tensor
    conditioned_image_tokens: torch.Tensor  # original source tokens remain accessible
    source_semantic_patch_logits: torch.Tensor  # [B,2,T,K] from image encoder
    source_semantic_log_uncertainty: torch.Tensor
    constructed_camera_features: torch.Tensor | None
    constructed_camera_angles: torch.Tensor | None
    scene_triplanes: torch.Tensor
    query_xyz: torch.Tensor
    local_features: torch.Tensor
    geometry: dict[str, torch.Tensor]
    semantic_logits: torch.Tensor  # slot membership, including UNKNOWN
    semantic_evidence_logits: torch.Tensor  # non-authoritative field estimates
    presentation_role_logits: torch.Tensor  # RealSaS-style K-way 3D semantics
    presentation_role_probabilities: torch.Tensor
    affordance_logits: torch.Tensor
    graphics_logits: torch.Tensor
    region_slot_features: torch.Tensor
    region_relation_tokens: torch.Tensor  # outgoing+incoming graph context per region
    region_relation_logits: torch.Tensor
    region_relation_valid_mask: torch.Tensor
    source_view_authority: tuple[str, ...] = ("SOURCE_OBSERVED_FRONT", "SOURCE_OBSERVED_BACK")
    source_camera_authority: str = "ADMITTED_SOURCE_CAMERA_13D"
    aux_view_authority: str = "LEARNED_PREDICTED_ONLY"
    scene_conditioning_authority: str = "DIRECT_OBSERVED_TWO_VIEWS"
    generating_checkpoint_sha256: str = ""
    generated_view_count: int = 0


@dataclass
class RSSvNextOutput:
    state: RSSvNextSceneState
    structural_memory: torch.Tensor
    structural_logits: torch.Tensor | None
    continuous_surface_proposal: torch.Tensor
    structural_quality_logits: torch.Tensor
    relation_logits: torch.Tensor | None
    auxiliary_view_latents: torch.Tensor | None
    auxiliary_view_log_uncertainty: torch.Tensor | None
    control_logits: dict[str, torch.Tensor] | None
    skin_weight_proposal: torch.Tensor | None
    skin_joint_valid_mask: torch.Tensor | None
    qualification_status: str = "UNQUALIFIED_NEURAL_PROPOSAL"
    mesh_candidate: object | None = None  # typed RSSvNextStructuralMeshCandidate; no circular import
    dynamic_mesh_candidate: object | None = None  # typed RSSvNextDynamicRefinementOutput
    anchor_face_candidate: object | None = None  # neural HELD/HOLDER face proposal, never attachment authority
    flexicubes_surface_evidence: object | None = None  # typed noncanonical surface witness
    constructed_views: object | None = None  # predicted RGB/alpha/normal, not observed source


__all__ = [
    "RSSvNextConfig", "RSSvNextSceneState", "RSSvNextOutput",
]
