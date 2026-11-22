from __future__ import annotations

"""One-H product inference bridge: signed IRIS shell + learned open UDF -> M0.

The *model* selects an OPEN component from its exchangeable region slots:
no source garment ID, native rig, reference mesh, teacher component index or
post-hoc nearest mesh welding is used to pick the open surface. The resulting
ONE indexed M0 is refined by the existing TESSA path before AXIS and MIRA.

This is source-free, optional and ABSTAIN-first. It does NOT qualify inferred
surface topology, material properties, source appearance or ProductRevision.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from .component_conditioned_udf_v1 import KIND_OPEN, KIND_CLOSED, KIND_UNKNOWN
from .hybrid_signed_open_iris_seed_v1 import (
    HybridSignedOpenIRISSeedV1,
    join_hybrid_iris_seed_v1,
)
from .multi_component_iris_seed_v1 import (
    MultiComponentIRISSeedV1, join_multi_open_iris_seed_v1,
)
from .open_udf_surface_v1 import extract_open_udf_surface_v1
from .tessa_seeded_surface_v1 import TESSASeededSurfaceV1

POLICY_SCHEMA = "RealSaS.RSSvNext.ProductHybridOpenM0Policy.v1"
AUTHORITY = "ONE_SHARED_H_MODEL_PREDICTED_OPEN_COMPONENT_NOT_SOURCE_QUALIFIED"


@dataclass(frozen=True)
class ProductHybridOpenM0PolicyV1:
    """Bounded extraction with source-independent component selection."""

    open_layer_name: str = "open_component"
    open_presentation_roles: tuple[str, ...] = ("outer_covering",)
    resolution: tuple[int, int, int] = (24, 24, 24)
    query_chunk: int = 4096
    min_open_probability: float = 0.75
    min_kind_margin: float = 0.20
    min_slot_margin: float = 0.10
    max_output_vertices: int = 65536
    # V1 remains single-slot by default: multiple predicted components must
    # be explicitly enabled by a checkpoint/run compatible with this policy.
    max_open_components: int = 1
    duplicate_udf_tolerance: float = 0.001

    def validate(self) -> None:
        if (
            not isinstance(self.open_layer_name, str) or not self.open_layer_name
            or not isinstance(self.open_presentation_roles, tuple)
            or not self.open_presentation_roles
            or any(not isinstance(x, str) or not x
                   for x in self.open_presentation_roles)
            or len(set(self.open_presentation_roles))
                   != len(self.open_presentation_roles)
            or not isinstance(self.resolution, tuple) or len(self.resolution) != 3
            or any(type(x) is not int or not 8 <= x <= 96
                   for x in self.resolution)
            or math.prod(self.resolution) > 700000
            or type(self.query_chunk) is not int
            or not 128 <= self.query_chunk <= 65536
            or type(self.max_output_vertices) is not int
            or not 3 <= self.max_output_vertices <= 65536
            or type(self.max_open_components) is not int
            or not 1 <= self.max_open_components <= 15
            or type(self.duplicate_udf_tolerance) not in (float, int)
            or not math.isfinite(self.duplicate_udf_tolerance)
            or not 0 <= self.duplicate_udf_tolerance <= 0.1
            or any(
                type(x) not in (float, int) or not math.isfinite(x)
                or not 0 <= x <= 1
                for x in (
                    self.min_open_probability, self.min_kind_margin,
                    self.min_slot_margin,
                )
            )
        ):
            raise ValueError("RSS_VNEXT_HYBRID_OPEN_POLICY_INVALID")


@dataclass(frozen=True)
class ProductHybridOpenM0ProposalV1:
    hybrid: HybridSignedOpenIRISSeedV1 | MultiComponentIRISSeedV1
    predicted_open_slot_index: int
    open_probability: float
    kind_margin: float
    slot_margin: float
    predicted_open_slot_indices: tuple[int, ...] = ()
    open_probabilities: tuple[float, ...] = ()
    source_authority: str = AUTHORITY
    product_admission_claimed: bool = False


def propose_product_hybrid_open_m0_v1(
    *,
    model,
    state,
    signed_seed: TESSASeededSurfaceV1,
    policy: ProductHybridOpenM0PolicyV1,
    signed_layer_name: str = "signed_solid",
    signed_presentation_roles: tuple[str, ...] = ("primary_form",),
) -> ProductHybridOpenM0ProposalV1:
    """Use exactly the six-conditioned scene H; do not infer from teacher IDs."""
    if type(policy) is not ProductHybridOpenM0PolicyV1:
        raise ValueError("RSS_VNEXT_HYBRID_OPEN_POLICY_TYPE")
    policy.validate()
    signed_seed.validate()
    if (
        state.scene_conditioning_authority != "GENERATED_SIX_VIEW_SHARED_SCENE"
        or state.camera_features is not None
        or state.scene_triplanes.ndim != 5
        or state.scene_triplanes.shape[0] != 1
        or signed_seed.xyz.device != state.scene_triplanes.device
        or signed_seed.xyz.dtype != state.scene_triplanes.dtype
    ):
        raise ValueError("RSS_VNEXT_HYBRID_REQUIRES_SAME_GENERATED_SIX_VIEW_H")
    valid_roles = set(model.cfg.semantic_role_schema().roles)
    if (
        type(signed_layer_name) is not str or not signed_layer_name
        or type(signed_presentation_roles) is not tuple
        or not signed_presentation_roles
        or any(type(role) is not str or role not in valid_roles
               for role in signed_presentation_roles)
        or (policy.max_open_components == 1 and
            set(signed_presentation_roles).intersection(
                policy.open_presentation_roles,
            ))
    ):
        raise ValueError("RSS_VNEXT_HYBRID_SIGNED_LAYER_ROLE_POLICY")
    if not set(policy.open_presentation_roles).issubset(valid_roles):
        raise ValueError("RSS_VNEXT_HYBRID_UNKNOWN_PRESENTATION_ROLE")

    kind_logits = model.query_component_topology_kind_logits(state)
    if (
        not isinstance(kind_logits, Tensor)
        or kind_logits.ndim != 3
        or kind_logits.shape[0] != 1
        or kind_logits.shape[1] < 1
        or kind_logits.shape[2] != 3
        or kind_logits.device != state.scene_triplanes.device
        or kind_logits.dtype != state.scene_triplanes.dtype
        or not bool(torch.isfinite(kind_logits).all())
    ):
        raise ValueError("RSS_VNEXT_HYBRID_COMPONENT_KIND_LOGITS_INVALID")
    # Source-free topology kind classification. Multi-OPEN inference does not
    # require slots to compete for a *single* winner: independently qualified
    # slots may legitimately have similar OPEN probability.
    prob = torch.softmax(kind_logits[0].float(), dim=-1).detach()
    open_probs = prob[:, KIND_OPEN]
    order = torch.argsort(open_probs, descending=True, stable=True)
    eligible = []
    for index in order.tolist():
        probability = float(open_probs[index].item())
        margin = probability - max(
            float(prob[index, KIND_CLOSED].item()),
            float(prob[index, KIND_UNKNOWN].item()),
        )
        if (probability >= policy.min_open_probability
                and margin >= policy.min_kind_margin):
            eligible.append(index)
    if not eligible:
        raise ValueError("RSS_VNEXT_HYBRID_OPEN_SLOT_ABSTAIN_UNCERTAIN")
    if policy.max_open_components == 1:
        eligible = eligible[:1]  # Exact legacy top-slot behavior.
    if len(eligible) > policy.max_open_components:
        # Never silently drop a confident cape/hem due to a capacity cap.
        raise ValueError("RSS_VNEXT_HYBRID_OPEN_COMPONENT_CAPACITY_ABSTAIN")
    slot = eligible[0]
    p = float(open_probs[slot].item())
    kind_margin = p - max(
        float(prob[slot, KIND_CLOSED].item()),
        float(prob[slot, KIND_UNKNOWN].item()),
    )
    slot_margin = p - (
        float(open_probs[order[1]].item()) if len(order) > 1 else 0.0
    )
    if policy.max_open_components == 1 and slot_margin < policy.min_slot_margin:
        raise ValueError("RSS_VNEXT_HYBRID_OPEN_SLOT_ABSTAIN_UNCERTAIN")

    def query_slot(points: Tensor, selected_slot: int) -> Tensor:
        # Exactly the same H(x) and predicted region slot, no native source
        # component key. Gradients remain available to the UDF extractor.
        out = model.query_component_unsigned_distance(
            state, points.unsqueeze(0), slot_index=selected_slot,
        )
        if not isinstance(out, Tensor) or out.shape != (1, len(points)):
            raise ValueError("RSS_VNEXT_HYBRID_COMPONENT_FIELD_QUERY_DRIFT")
        return out[0]

    if len(eligible) > 1:
        # Fail closed on nearly identical predicted UDF fields instead of
        # duplicating a sheet. Overlapping but distinct true components are
        # retained unless the full sampled fields are indistinguishable.
        probe_axis = torch.linspace(
            -0.9, 0.9, steps=6,
            dtype=state.scene_triplanes.dtype,
            device=state.scene_triplanes.device,
        )
        probes = torch.cartesian_prod(probe_axis, probe_axis, probe_axis)
        fields = [query_slot(probes, index).detach().float()
                  for index in eligible]
        for left in range(len(fields)):
            for right in range(left + 1, len(fields)):
                if bool((
                    (fields[left] - fields[right]).abs()
                    <= policy.duplicate_udf_tolerance
                ).all()):
                    raise ValueError(
                        "RSS_VNEXT_HYBRID_OPEN_DUPLICATE_FIELD_ABSTAIN"
                    )

    def extract(selected_slot: int):
        return extract_open_udf_surface_v1(
            scene_triplanes=state.scene_triplanes,
            query_unsigned_distance=lambda pts: query_slot(pts, selected_slot),
            resolution=policy.resolution,
            query_chunk=policy.query_chunk,
            max_output_vertices=policy.max_output_vertices,
        )

    opens = tuple(extract(index) for index in eligible)
    if len(opens) == 1:
        hybrid = join_hybrid_iris_seed_v1(
            signed=signed_seed,
            open_udf=opens[0],
            scene_triplanes=state.scene_triplanes,
            open_layer_name=policy.open_layer_name,
            open_presentation_roles=policy.open_presentation_roles,
            signed_layer_name=signed_layer_name,
            signed_presentation_roles=signed_presentation_roles,
        )
    else:
        hybrid = join_multi_open_iris_seed_v1(
            signed=signed_seed,
            open_surfaces=opens,
            open_slot_indices=tuple(eligible),
            scene_triplanes=state.scene_triplanes,
            open_layer_prefix=policy.open_layer_name,
            open_presentation_roles=policy.open_presentation_roles,
            signed_layer_name=signed_layer_name,
            signed_presentation_roles=signed_presentation_roles,
        )
    hybrid.validate()
    return ProductHybridOpenM0ProposalV1(
        hybrid=hybrid,
        predicted_open_slot_index=slot,
        open_probability=p,
        kind_margin=kind_margin,
        slot_margin=slot_margin,
        predicted_open_slot_indices=tuple(eligible),
        open_probabilities=tuple(float(open_probs[index].item())
                                 for index in eligible),
    )

__all__ = [
    "POLICY_SCHEMA", "AUTHORITY",
    "ProductHybridOpenM0PolicyV1", "ProductHybridOpenM0ProposalV1",
    "propose_product_hybrid_open_m0_v1",
]
