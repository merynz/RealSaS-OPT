from __future__ import annotations

"""Template-preserving humanoid body alignment on the FINAL indexed M*.

TailorRig-inspired topology-aware mesh/bone fusion, cleanroom implementation.
This is a *learned AXIS conditioner*, not a second skeleton authority:
AXIS still emits the one causal rig program. Template parents and body-joint
order are immutable artist controls; no teacher coordinates enter forward().

IMPORTANT: A complete deployment also requires locked-prefix AXIS generation,
source-qualified BODY supervision, and source-free validation. This module
does not silently claim upstream TAMB equivalence.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


TEMPLATE_SCHEMA = "BUSTED.HumanoidBodyTemplate.v1"


def template_identity_v1(
    names: Sequence[str],
    parents: Sequence[int],
    reference_xyz: Sequence[Sequence[float]],
) -> str:
    if (
        not names or len(names) != len(parents)
        or len(names) != len(reference_xyz)
        or len(names) > 256
        or len(set(names)) != len(names)
    ):
        raise ValueError("HUMANOID_TEMPLATE_JOINT_DOMAIN")
    if any(not isinstance(s, str) or not s for s in names):
        raise ValueError("HUMANOID_TEMPLATE_JOINT_NAME")
    if any(type(p) is not int or p < -1 or p >= i
           or (i == 0 and p != -1) or (i > 0 and p < 0)
           for i,p in enumerate(parents)):
        raise ValueError("HUMANOID_TEMPLATE_PARENT_TOPOLOGY_INVALID")
    normalized = []
    for row in reference_xyz:
        if len(row) != 3:
            raise ValueError("HUMANOID_TEMPLATE_XYZ_SHAPE")
        values = tuple(float(v) for v in row)
        if not all(torch.isfinite(torch.tensor(v)).item() and -1 <= v <= 1
                   for v in values):
            raise ValueError("HUMANOID_TEMPLATE_XYZ_NOT_NORMALIZED")
        normalized.append(values)
    data = {
        "schema": TEMPLATE_SCHEMA, "joint_names": list(names),
        "parents": list(parents), "reference_xyz": normalized,
    }
    return sha256(json.dumps(
        data, sort_keys=True, separators=(",",":"), allow_nan=False,
    ).encode("utf8")).hexdigest()


@dataclass(frozen=True)
class HumanoidBodyTemplateV1:
    joint_names: tuple[str, ...]
    parents: tuple[int, ...]
    reference_xyz: tuple[tuple[float,float,float], ...]
    template_sha256: str

    def validate(self) -> None:
        digest=template_identity_v1(
            self.joint_names, self.parents, self.reference_xyz,
        )
        if self.template_sha256 != digest:
            raise ValueError("HUMANOID_TEMPLATE_DIGEST_MISMATCH")

    @property
    def joint_count(self) -> int:
        return len(self.joint_names)


@dataclass(frozen=True)
class HumanoidBodyAlignmentPredictionV1:
    aligned_joint_xyz: Tensor   # [B,J,3] in the selected input coordinate domain
    body_joint_tokens: Tensor   # [B,J,H] template-identity preserving
    parents: tuple[int,...]
    template_sha256: str
    authority: str = "AXIS_PREDICTED_TEMPLATE_PRESERVING_BODY_ALIGNMENT"


from .surface_conditioning_measure_v1 import measure_attention_bias_v1
from .hierarchical_skeleton_encoder_v1 import HierarchicalSkeletonEncoderV1


class _MeshBoneFusion(nn.Module):
    def __init__(self, dim: int, heads: int, hierarchical: bool = False) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(dim)
        self.mesh_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            dim, heads, batch_first=True, dropout=0.,
        )
        self.graph_norm = nn.LayerNorm(dim)
        self.skeleton_context = HierarchicalSkeletonEncoderV1(dim,include_groups=False) if hierarchical else None
        self.edge = nn.Sequential(
            nn.Linear(3 * dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )

    def forward(
        self, joints: Tensor, mesh: Tensor, parents: tuple[int,...],
        vertex_mass: Tensor | None = None,
    ) -> Tensor:
        fused, _=self.attention(
            self.attention_norm(joints), self.mesh_norm(mesh),
            self.mesh_norm(mesh), need_weights=False,
            attn_mask=measure_attention_bias_v1(vertex_mass, joints, mesh, self.attention.num_heads),
        )
        joints=joints+fused
        b,j,d=joints.shape
        parent_index=torch.tensor(
            [i if p<0 else p for i,p in enumerate(parents)],
            device=joints.device, dtype=torch.long,
        )
        parent_features=joints[:,parent_index]
        # EdgeConv-style joint graph message: explicit parent and
        # descendant aggregate, not an unordered point-cloud neighbor.
        child_sum=torch.zeros_like(joints)
        child_count=joints.new_zeros((b,j,1))
        if j>1:
            dst=torch.tensor(parents[1:], device=joints.device,dtype=torch.long)
            child_sum.index_add_(1,dst,joints[:,1:])
            child_count.index_add_(
                1,dst,joints.new_ones((b,j-1,1)),
            )
        children=child_sum/child_count.clamp_min(1.)
        z=self.graph_norm(joints)
        message=self.edge(torch.cat((
            z, z-parent_features, z-children,
        ),dim=-1))
        joints = joints + message
        if self.skeleton_context is not None:
            joints = self.skeleton_context(joints, parents)
        return joints


class HumanoidBodyTemplateAlignerV1(nn.Module):
    """Cleanroom cross-attention + fixed-template skeleton graph refinement."""

    def __init__(
        self, *, template: HumanoidBodyTemplateV1,
        vertex_width: int, hidden_width: int,
        heads: int = 4, layers: int = 3,
        hierarchical: bool = False,
    ) -> None:
        super().__init__()
        template.validate()
        if (
            min(vertex_width,hidden_width,heads,layers)<1
            or hidden_width%heads
        ):
            raise ValueError("HUMANOID_BODY_ALIGNER_CONFIG_INVALID")
        self.template=template
        self.vertex_width=vertex_width
        self.hidden_width=hidden_width
        self.mesh_proj=nn.Sequential(
            nn.LayerNorm(vertex_width+3),
            nn.Linear(vertex_width+3,hidden_width),nn.GELU(),
            nn.Linear(hidden_width,hidden_width),
        )
        self.template_proj=nn.Sequential(
            nn.Linear(6,hidden_width),nn.GELU(),
            nn.Linear(hidden_width,hidden_width),
        )
        self.layers=nn.ModuleList([
            _MeshBoneFusion(hidden_width,heads,hierarchical) for _ in range(layers)
        ])
        self.xyz_head=nn.Sequential(
            nn.LayerNorm(hidden_width),nn.Linear(hidden_width,hidden_width),
            nn.GELU(),nn.Linear(hidden_width,3)
        )
        # The template itself is a controllable reference, not a learned
        # skeleton that silently changes parents during training.
        self.register_buffer(
            "template_xyz",
            torch.tensor(template.reference_xyz,dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self, *, vertex_xyz: Tensor, vertex_features: Tensor,
        vertex_mass: Tensor | None = None,
        material_role_alignment: bool = False,
        anatomical_reference: bool = False,
    ) -> HumanoidBodyAlignmentPredictionV1:
        if type(anatomical_reference) is not bool or (anatomical_reference and not material_role_alignment):
            raise ValueError("HUMANOID_BODY_ALIGNER_ANATOMICAL_POLICY")
        if (
            vertex_xyz.ndim!=3 or vertex_xyz.shape[-1]!=3
            or vertex_features.shape[:2]!=vertex_xyz.shape[:2]
            or vertex_features.shape[-1]!=self.vertex_width
            or vertex_xyz.shape[1]<1
            or vertex_xyz.device!=vertex_features.device
            or not bool(torch.isfinite(vertex_xyz).all())
            or not bool(torch.isfinite(vertex_features).all())
            or (not anatomical_reference and bool((vertex_xyz.abs()>1.0001).any()))
        ):
            raise ValueError("HUMANOID_BODY_ALIGNER_MSTAR_DOMAIN_INVALID")
        b=vertex_xyz.shape[0]
        ref=self.template_xyz.to(
            device=vertex_xyz.device,dtype=vertex_xyz.dtype,
        ).unsqueeze(0).expand(b,-1,-1)
        idx=torch.tensor(
            [i if p<0 else p for i,p in enumerate(self.template.parents)],
            device=ref.device,dtype=torch.long,
        )
        if anatomical_reference:
            # CanonicalProfileV1 uses the pelvis as the origin. Keep the
            # anatomical reference in this domain, not the AXIS grid.
            ref=ref-ref[:,:1]
        relative=ref-ref[:,idx]
        joints=self.template_proj(torch.cat((ref,relative),dim=-1))
        mesh=self.mesh_proj(torch.cat((vertex_xyz,vertex_features),dim=-1))
        for layer in self.layers:
            joints=layer(joints,mesh,self.template.parents,vertex_mass)
        # The anatomical record route is not a bounded quantization grid.
        # AXIS's explicit adapter owns the later bin encoding; no clipping
        # or per-actor rescaling is permitted in this conditioning head.
        if anatomical_reference:
            aligned=ref+self.xyz_head(joints)
            if not bool(torch.isfinite(aligned).all()):
                raise ValueError("HUMANOID_BODY_ALIGNER_ANATOMICAL_NONFINITE")
        elif material_role_alignment:
            # Exact zero-residual identity; full interior coordinate range.
            u=torch.tanh(self.xyz_head(joints))
            aligned=ref+torch.where(u>=0,1-ref,1+ref)*u
        else:
            aligned=torch.tanh(ref+0.4*torch.tanh(self.xyz_head(joints)))
        return HumanoidBodyAlignmentPredictionV1(
            aligned_joint_xyz=aligned,
            body_joint_tokens=joints,
            parents=self.template.parents,
            template_sha256=self.template.template_sha256,
        )


def qualified_body_alignment_losses_v1(
    prediction: HumanoidBodyAlignmentPredictionV1,
    *,
    source_body_joint_xyz: Tensor,
    source_joint_mask: Tensor,
    template: HumanoidBodyTemplateV1,
) -> dict[str,Tensor]:
    """Source matched joint position and transverse bone-axis penalties.

    Teacher tensors go ONLY to this loss, never to module forward().
    The caller must first verify source asset, template, joint order,
    exact M* address and independent source admission.
    """
    template.validate()
    predicted=prediction.aligned_joint_xyz
    if (
        prediction.template_sha256!=template.template_sha256
        or prediction.parents!=template.parents
        or source_body_joint_xyz.shape!=predicted.shape
        or source_joint_mask.shape!=predicted.shape[:2]
        or source_joint_mask.dtype!=torch.bool
        or source_joint_mask.device!=predicted.device
        or source_body_joint_xyz.device!=predicted.device
        or not bool(source_joint_mask.any())
        or not bool(torch.isfinite(source_body_joint_xyz).all())
    ):
        raise ValueError("HUMANOID_BODY_ALIGNMENT_SOURCE_DOMAIN_INVALID")
    pos=F.l1_loss(
        predicted[source_joint_mask],source_body_joint_xyz[source_joint_mask],
    )
    parent_ids=torch.tensor(
        [i if p<0 else p for i,p in enumerate(template.parents)],
        device=predicted.device,dtype=torch.long,
    )
    gt_parent=source_body_joint_xyz[:,parent_ids]
    direction=source_body_joint_xyz-gt_parent
    denom=direction.square().sum(dim=-1,keepdim=True).clamp_min(1.e-10)
    fraction=((predicted-gt_parent)*direction).sum(dim=-1,keepdim=True)/denom
    closest=gt_parent+fraction.clamp(0.,1.)*direction
    parent_valid=source_joint_mask[:,parent_ids]
    nonroot=torch.tensor(
        [i>0 for i in range(len(parent_ids))],
        device=predicted.device,dtype=torch.bool,
    )[None]
    proj_mask=source_joint_mask & parent_valid & nonroot
    projection=(
        (predicted[proj_mask]-closest[proj_mask]).square().sum(dim=-1).mean()
        if bool(proj_mask.any()) else pos.new_zeros(())
    )
    return {"position":pos,"transverse_projection":projection,"total":pos+projection}


__all__ = [
    "TEMPLATE_SCHEMA","HumanoidBodyTemplateV1",
    "HumanoidBodyAlignmentPredictionV1",
    "HumanoidBodyTemplateAlignerV1",
    "template_identity_v1","qualified_body_alignment_losses_v1",
]
