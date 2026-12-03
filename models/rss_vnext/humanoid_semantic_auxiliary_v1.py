from __future__ import annotations

"""Source-qualified humanoid BODY/AUX vertex semantics -> AXIS causal context.

A single model predicts its own per-vertex categories on final TESSA M*.
During both training and inference, AXIS receives ONLY model-predicted
category context. The teacher tensor never enters the forward pass.

The class vocabulary must be frozen from independent licensed evidence.
UNKNOWN is an implicit output, never positive supervision for missing truth.
This is NOT the complete TailorRig body-template/aux-chain implementation.
"""

from dataclasses import dataclass
import hashlib
import json
import re

import torch
from torch import Tensor, nn
import torch.nn.functional as F


SCHEMA = "BUSTED.HumanoidAuxiliarySemanticField.v1"
LABEL_KINDS = frozenset(("BODY", "AUXILIARY"))
_LABEL = re.compile(r"^[a-z][a-z0-9_]{1,63}$")


def humanoid_taxonomy_sha256_v1(
    labels: tuple[str, ...], kinds: tuple[str, ...],
) -> str:
    if (
        not isinstance(labels, tuple) or not isinstance(kinds, tuple)
        or not 1 <= len(labels) <= 64 or len(labels) != len(kinds)
        or any(type(label) is not str or not _LABEL.fullmatch(label)
               or label == "unknown" for label in labels)
        or len(set(labels)) != len(labels)
        or any(kind not in LABEL_KINDS for kind in kinds)
    ):
        raise ValueError("HUMANOID_SEMANTIC_TAXONOMY_INVALID")
    canonical = json.dumps({
        "schema": SCHEMA, "labels": labels, "kinds": kinds,
    }, separators=(",", ":"), sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class HumanoidAuxiliarySemanticPredictionV1:
    vertex_logits: Tensor       # [B,V,K+1] last: UNKNOWN
    category_context: Tensor    # [B,K,C] predicted-only, no source teacher
    category_mass: Tensor       # [B,K] mean predicted surface mass
    category_control_mask: Tensor | None = None  # [K] artist mask, not truth
    authority: str = "PREDICTED_HUMANOID_CLASS_HYPOTHESES_NOT_SOURCE_TRUTH"


class HumanoidAuxiliarySemanticFieldV1(nn.Module):
    """Semantic classifier + category-conditioned geometry context for AXIS.

    The taxonomy indexes the training/inference parameters identically.
    No artist labels or verified source labels are supplied to forward().
    For an in-scope but unreviewed wing, UNKNOWN may still hold its surface;
    nothing forces a wing label to exist in every category schema.
    """

    def __init__(
        self, *, vertex_width: int, hidden_width: int,
        labels: tuple[str, ...], kinds: tuple[str, ...],
        taxonomy_sha256: str,
    ) -> None:
        super().__init__()
        digest = humanoid_taxonomy_sha256_v1(labels, kinds)
        if (
            taxonomy_sha256 != digest
            or min(vertex_width, hidden_width) < 1
        ):
            raise ValueError("HUMANOID_SEMANTIC_CHECKPOINT_TAXONOMY_DRIFT")
        self.labels = labels
        self.kinds = kinds
        self.taxonomy_sha256 = digest
        self.vertex_width = vertex_width
        self.category_count = len(labels)
        self.classifier = nn.Sequential(
            nn.LayerNorm(vertex_width),
            nn.Linear(vertex_width, hidden_width), nn.GELU(),
            nn.Linear(hidden_width, len(labels) + 1),
        )
        self.label_embedding = nn.Parameter(
            torch.zeros(len(labels), vertex_width)
        )
        self.token_map = nn.Sequential(
            nn.LayerNorm(vertex_width),
            nn.Linear(vertex_width, vertex_width),
        )

    def forward(
        self, vertex_h: Tensor, *,
        vertex_valid: Tensor | None = None,
        vertex_mass: Tensor | None = None,
        requested_auxiliary_labels: tuple[str,...] | None = None,
    ) -> HumanoidAuxiliarySemanticPredictionV1:
        if (
            not isinstance(vertex_h, Tensor) or vertex_h.ndim != 3
            or vertex_h.shape[1] == 0
            or vertex_h.shape[2] != self.vertex_width
            or not bool(torch.isfinite(vertex_h).all())
        ):
            raise ValueError("HUMANOID_SEMANTIC_VERTEX_H_INVALID")
        b, v, c = vertex_h.shape
        if vertex_valid is not None and (
            vertex_valid.shape != (b, v)
            or vertex_valid.dtype != torch.bool
            or vertex_valid.device != vertex_h.device
            or not bool(vertex_valid.any(dim=1).all())
        ):
            raise ValueError("HUMANOID_SEMANTIC_VERTEX_VALIDITY_INVALID")
        logits = self.classifier(vertex_h)
        probabilities = logits.softmax(dim=-1)[..., :self.category_count]
        if vertex_valid is None:
            valid = torch.ones((b, v), dtype=vertex_h.dtype, device=vertex_h.device)
        else:
            valid = vertex_valid.to(dtype=vertex_h.dtype)
        if vertex_mass is not None:
            from .surface_conditioning_measure_v1 import normalized_measure_v1
            # FP32 quadrature/probability island: tiny positive area must
            # survive half precision, including under autocast matmul.
            with torch.autocast(device_type=vertex_h.device.type,enabled=False):
                dtype=torch.float64 if vertex_h.dtype==torch.float64 else torch.float32
                valid = valid.to(dtype) * normalized_measure_v1(
                    vertex_mass,batch=b,keys=v,device=vertex_h.device).to(dtype)
                if not bool((valid.sum(dim=1)>0).all()):
                    raise ValueError("RSS_VNEXT_HUMANOID_NO_VALID_SURFACE_MASS")
                weights=logits.to(dtype).softmax(-1)[...,:self.category_count]*valid.unsqueeze(-1)
                total=weights.sum(1)
                mass=(total/valid.sum(1,keepdim=True)).to(vertex_h.dtype)
                pooled=(torch.bmm(weights.transpose(1,2),vertex_h.to(dtype))/
                        total.unsqueeze(-1).clamp_min(torch.finfo(dtype).tiny)).to(vertex_h.dtype)
        else:
            # Preserve legacy exact arithmetic for archived checkpoints.
            weights = probabilities * valid.unsqueeze(-1)
            mass = weights.sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1)
            pooled = torch.bmm(weights.transpose(1, 2), vertex_h)
            pooled = pooled / weights.sum(dim=1).unsqueeze(-1).clamp_min(1.e-8)
        tokens = self.token_map(pooled + self.label_embedding[None])
        tokens = tokens * mass.unsqueeze(-1)
        active=torch.ones(
            self.category_count,dtype=torch.bool,device=tokens.device,
        )
        if requested_auxiliary_labels is not None:
            if (
                type(requested_auxiliary_labels) is not tuple
                or len(set(requested_auxiliary_labels)) != len(requested_auxiliary_labels)
                or any(
                    label not in self.labels
                    or self.kinds[self.labels.index(label)] != "AUXILIARY"
                    for label in requested_auxiliary_labels
                )
            ):
                raise ValueError("HUMANOID_AUXILIARY_ARTIST_REQUEST_INVALID")
            # Selection is an ARTIST CONTROL, not a truth label. Retain
            # BODY tokens; hide unrequested auxiliary category tokens.
            active = torch.tensor([
                kind == "BODY" or label in requested_auxiliary_labels
                for label,kind in zip(self.labels,self.kinds)
            ],dtype=torch.bool,device=tokens.device)
            tokens=tokens*active.to(tokens.dtype)[None,:,None]
        return HumanoidAuxiliarySemanticPredictionV1(
            logits, tokens, mass, category_control_mask=active,
        )

    def component_auxiliary_context_v1(
        self, prediction: HumanoidAuxiliarySemanticPredictionV1,
        vertex_h: Tensor, vertex_component_ids: Tensor,
        vertex_mass: Tensor | None = None,
        *, segmented: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Predicted component x AUX category tokens on an indexed surface.

        The existing global category tokens remain unchanged. Separate
        TESSA component equivalence classes get separate local category
        queries, even when they share a mechanical label. Numeric component
        IDs are addresses, never learned embeddings or native truth.
        Local posterior mass avoids suppressing small components by the
        total character vertex count. Not a chain-instance ownership head.
        Returns tokens [1,C*A,H], component IDs [C*A], category IDs [C*A].
        """
        logits=prediction.vertex_logits
        active=prediction.category_control_mask
        if (
            vertex_h.ndim!=3 or vertex_h.shape[0]!=1
            or vertex_h.shape[-1]!=self.vertex_width
            or logits.shape!=(*vertex_h.shape[:2],self.category_count+1)
            or vertex_component_ids.shape!=(vertex_h.shape[1],)
            or vertex_component_ids.dtype!=torch.long
            or vertex_component_ids.device!=vertex_h.device
            or logits.device!=vertex_h.device
            or bool((vertex_component_ids<0).any())
            or not bool(torch.isfinite(vertex_h).all())
            or not bool(torch.isfinite(logits).all())
            or active is None or active.dtype!=torch.bool
            or active.shape!=(self.category_count,)
            or active.device!=vertex_h.device
        ):
            raise ValueError("HUMANOID_COMPONENT_AUX_CONTEXT_DOMAIN_INVALID")
        aux=torch.tensor(
            [kind=="AUXILIARY" for kind in self.kinds],
            dtype=torch.bool,device=vertex_h.device,
        )
        categories=torch.where(active & aux)[0]
        components=torch.unique(vertex_component_ids,sorted=True)
        if categories.numel()==0:
            return (
                vertex_h[:, :0],
                vertex_component_ids[:0],categories,
            )
        # Soft labels, including UNKNOWN in the normalizer. No teacher,
        # argmax classification, or category-specific instance count.
        probability=logits[0].softmax(dim=-1).index_select(1,categories)
        embedding=self.label_embedding.index_select(0,categories)
        if vertex_mass is not None:
            from .surface_conditioning_measure_v1 import normalized_measure_v1
            measure=normalized_measure_v1(vertex_mass,batch=1,keys=vertex_h.shape[1],device=vertex_h.device)[0]
        else:
            measure=vertex_h.new_ones(vertex_h.shape[1])
        if type(segmented) is not bool:
            raise ValueError("HUMANOID_COMPONENT_AUX_SEGMENT_POLICY")
        if segmented:
            if vertex_mass is None:
                raise ValueError("HUMANOID_COMPONENT_AUX_SEGMENT_MEASURE_REQUIRED")
            # Exactly the same local posterior and feature moments, using
            # segmented sums rather than C scans of all vertex addresses.
            # Keep every C x A token; this does not infer semantic instances.
            _,segment=torch.unique(vertex_component_ids,sorted=True,return_inverse=True)
            c,a=components.numel(),categories.numel()
            if c*a*self.vertex_width>16_000_000:
                raise ValueError("HUMANOID_COMPONENT_AUX_SEGMENT_ELEMENTS_HOLD")
            with torch.autocast(device_type=vertex_h.device.type,enabled=False):
                dtype=torch.float64 if vertex_h.dtype==torch.float64 else torch.float32
                m=measure.to(dtype)
                tiny=torch.finfo(dtype).tiny
                cm=m.new_zeros(c).index_add(0,segment,m)
                p=logits[0].to(dtype).softmax(-1).index_select(1,categories)
                p=p*(m/cm[segment].clamp_min(tiny))[:,None]
                total=p.new_zeros(c,a).index_add(0,segment,p)
                value=vertex_h[0].to(dtype)
                moments=torch.stack([value.new_zeros(c,self.vertex_width).index_add(
                    0,segment,p[:,k,None]*value) for k in range(a)],dim=1)
                pooled=(moments/total.clamp_min(tiny)[...,None]).to(vertex_h.dtype)
                local_mass=total.to(vertex_h.dtype)
            tokens=self.token_map(pooled+embedding[None])*local_mass[...,None]
            return (tokens.reshape(1,c*a,self.vertex_width),
                    components.repeat_interleave(a),categories.repeat(c))
        tokens=[]
        for component in components:
            index=torch.where(vertex_component_ids==component)[0]
            local_h=vertex_h[0].index_select(0,index)
            local_p=probability.index_select(0,index)
            if vertex_mass is not None:
                with torch.autocast(device_type=vertex_h.device.type,enabled=False):
                    dtype=torch.float64 if vertex_h.dtype==torch.float64 else torch.float32
                    local_measure=measure.index_select(0,index).to(dtype)
                    local_p=logits[0,index].to(dtype).softmax(-1).index_select(1,categories)
                    # Renormalize inside each component before multiplying:
                    # local conditioning must not erase tiny accessories.
                    local_measure=local_measure/local_measure.sum().clamp_min(torch.finfo(dtype).tiny)
                    local_p=local_p*local_measure[:,None]
                    total=local_p.sum(dim=0)
                    pooled=((local_p.T@local_h.to(dtype))/
                            total.clamp_min(torch.finfo(dtype).tiny)[:,None]).to(vertex_h.dtype)
                    local_mass=total.to(vertex_h.dtype)
            else:
                total=local_p.sum(dim=0)
                pooled=(local_p.T@local_h)/total.clamp_min(1.e-8)[:,None]
                local_mass=total/len(index)
            tokens.append(
                self.token_map(pooled+embedding)*local_mass[:,None]
            )
        return (
            torch.cat(tokens,dim=0)[None],
            components.repeat_interleave(categories.numel()),
            categories.repeat(components.numel()),
        )

    def source_qualified_loss(
        self, prediction: HumanoidAuxiliarySemanticPredictionV1,
        source_vertex_label_ids: Tensor, source_vertex_label_mask: Tensor,
    ) -> Tensor:
        logits = prediction.vertex_logits
        if (
            not isinstance(source_vertex_label_ids, Tensor)
            or not isinstance(source_vertex_label_mask, Tensor)
            or source_vertex_label_ids.shape != logits.shape[:2]
            or source_vertex_label_mask.shape != logits.shape[:2]
            or source_vertex_label_ids.dtype != torch.long
            or source_vertex_label_mask.dtype != torch.bool
            or source_vertex_label_ids.device != logits.device
            or source_vertex_label_mask.device != logits.device
            or not bool(source_vertex_label_mask.any())
        ):
            raise ValueError("HUMANOID_SEMANTIC_SOURCE_MASK_OR_ADDRESS_INVALID")
        known = source_vertex_label_ids[source_vertex_label_mask]
        if bool(((known < 0) | (known >= self.category_count)).any()):
            raise ValueError("HUMANOID_SEMANTIC_SOURCE_UNKNOWN_OR_CLASS_INVALID")
        return F.cross_entropy(logits[source_vertex_label_mask], known)


__all__ = [
    "SCHEMA", "LABEL_KINDS",
    "humanoid_taxonomy_sha256_v1",
    "HumanoidAuxiliarySemanticPredictionV1",
    "HumanoidAuxiliarySemanticFieldV1",
]
