from __future__ import annotations

from dataclasses import dataclass

from models.tessa.v1.model_v1 import TESSAConfigV1
from .coordinate_contract_v1 import TRIPLANE_ADDRESS_POLICY_V1


@dataclass(frozen=True)
class IRISVNextConfigV1:
    """Balanced single-scene configuration for the post-demo IRIS line.

    DINOv2-L/14 + Registers is a frozen 1024-D source-token producer.  This config owns
    the trainable shared scene trunk and evidence/structure heads only.
    """

    image_token_dim: int = 1024
    camera_feature_dim: int = 13
    scene_dim: int = 1024
    camera_embed_dim: int = 128
    plane_size: int = 32
    plane_channels: int = 80
    field_hidden_dim: int = 384
    field_residual_blocks: int = 6
    local_feature_dim: int = 384
    attention_heads: int = 16
    scene_layers: int = 16
    # Full S-LRM-scale decoder uses activation recomputation to avoid storing
    # 16 complete 3072-query attention stacks in the training graph.
    scene_gradient_checkpointing: bool = True
    # Exact learned graph identity, not an alternative selectable implementation.
    scene_attention_order: str = "CROSS_SELF_PRENORM_V1"
    triplane_address_policy: str = TRIPLANE_ADDRESS_POLICY_V1
    feedforward_multiplier: int = 4
    dropout: float = 0.0

    topology_width: int = 512
    topology_heads: int = 8
    topology_decoder_layers: int = 8
    topology_memory_tokens: int = 256
    topology_refinement_layers: int = 2
    topology_source_width: int = 256

    appearance_descriptor_dim: int = 64
    relation_embedding_dim: int = 64
    maximum_extraction_delta: float = 0.03
    # Product lattice only; the shared local/scaffold delta retains its ABI.
    extraction_lattice_policy: str = "CELL_RELATIVE_EIGHTH_BOUNDARY_TAPER_V1"

    # Training uses a bounded dense FlexiCubes court.  Product inference may use
    # a separately sealed coarse-to-fine resolution policy; this value is not a
    # runtime/mobile mesh-density promise.
    extraction_training_resolution: int = 24
    # Dense gradient refinement is bounded separately from fine inference.
    extraction_refinement_resolution: tuple[int, int, int] = (100, 100, 150)
    # Reference full-body fine lattice, exhaustive sparse execution.
    extraction_inference_resolution: tuple[int, int, int] = (256, 256, 384)
    extraction_field_query_chunk: int = 16384
    extraction_cube_query_chunk: int = 2048
    extraction_surface_query_chunk: int = 16384
    extraction_inference_max_vertices: int = 1000000
    surface_witness_count: int = 1024
    flexicubes_weight_scale: float = 0.99

    def validate(self) -> None:
        positive = (
            self.image_token_dim,
            self.camera_feature_dim,
            self.scene_dim,
            self.camera_embed_dim,
            self.plane_size,
            self.plane_channels,
            self.field_hidden_dim,
            self.field_residual_blocks,
            self.local_feature_dim,
            self.attention_heads,
            self.scene_layers,
            self.feedforward_multiplier,
            self.topology_width,
            self.topology_heads,
            self.topology_decoder_layers,
            self.topology_memory_tokens,
            self.topology_source_width,
            self.appearance_descriptor_dim,
            self.relation_embedding_dim,
            self.extraction_training_resolution,
            self.surface_witness_count,
        )
        if min(positive) <= 0:
            raise ValueError("IRIS_VNEXT_CONFIG_DIMENSION_INVALID")
        if self.scene_attention_order != "CROSS_SELF_PRENORM_V1":
            raise ValueError("IRIS_VNEXT_SCENE_ATTENTION_ORDER_INVALID")
        if self.triplane_address_policy != TRIPLANE_ADDRESS_POLICY_V1:
            raise ValueError("IRIS_VNEXT_TRIPLANE_ADDRESS_POLICY_INVALID")
        if type(self.scene_gradient_checkpointing) is not bool:
            raise ValueError("IRIS_VNEXT_SCENE_CHECKPOINTING_MUST_BE_BOOL")
        if self.scene_dim % self.attention_heads:
            raise ValueError("IRIS_VNEXT_SCENE_HEAD_WIDTH_MISMATCH")
        if self.topology_width % self.topology_heads:
            raise ValueError("IRIS_VNEXT_TOPOLOGY_HEAD_WIDTH_MISMATCH")
        if self.topology_refinement_layers < 0:
            raise ValueError("IRIS_VNEXT_TOPOLOGY_REFINEMENT_NEGATIVE")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError("IRIS_VNEXT_DROPOUT_INVALID")
        if not (0.0 < float(self.maximum_extraction_delta) <= 0.25):
            raise ValueError("IRIS_VNEXT_EXTRACTION_DELTA_INVALID")
        if self.extraction_lattice_policy != "CELL_RELATIVE_EIGHTH_BOUNDARY_TAPER_V1":
            raise ValueError("IRIS_VNEXT_EXTRACTION_LATTICE_POLICY_INVALID")
        if self.extraction_training_resolution < 2:
            raise ValueError("IRIS_VNEXT_EXTRACTION_RESOLUTION_INVALID")
        resolution = self.extraction_inference_resolution
        if (
            type(resolution) is not tuple or len(resolution) != 3
            or any(type(r) is not int or not 2 <= r <= 512 for r in resolution)
            or resolution[0] * resolution[1] * resolution[2] > 32000000
            or (resolution[0]+1)*(resolution[1]+1)*(resolution[2]+1)>33000000
        ):
            raise ValueError("IRIS_VNEXT_INFERENCE_RESOLUTION_BUDGET_INVALID")
        refinement=self.extraction_refinement_resolution
        if (type(refinement) is not tuple or len(refinement)!=3
            or any(type(r) is not int or not 2<=r<=256 for r in refinement)
            or refinement[0]*refinement[1]*refinement[2]>1500000):
            raise ValueError("IRIS_VNEXT_REFINEMENT_RESOLUTION_BUDGET_INVALID")
        if any(
            type(v) is not int or not 1 <= v <= 131072
            for v in (
                self.extraction_field_query_chunk,
                self.extraction_cube_query_chunk,
                self.extraction_surface_query_chunk,
            )
        ):
            raise ValueError("IRIS_VNEXT_EXTRACTION_CHUNK_INVALID")
        if (
            type(self.extraction_inference_max_vertices) is not int
            or not 4 <= self.extraction_inference_max_vertices <= 2000000
        ):
            raise ValueError("IRIS_VNEXT_INFERENCE_OUTPUT_BUDGET_INVALID")
        if not (0.0 < float(self.flexicubes_weight_scale) < 1.0):
            raise ValueError("IRIS_VNEXT_FLEXICUBES_WEIGHT_SCALE_INVALID")

    def tessa_decoder_config(self) -> TESSAConfigV1:
        self.validate()
        return TESSAConfigV1(
            d_model=self.topology_width,
            n_heads=self.topology_heads,
            surface_layers=0,
            decoder_layers=self.topology_decoder_layers,
            mlp_ratio=self.feedforward_multiplier,
            dropout=self.dropout,
            surface_latent_count=self.topology_memory_tokens,
        )
