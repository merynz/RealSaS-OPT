from __future__ import annotations

"""AniGen-class source-surface supervision for ONE shared IRIS/AXIS/MIRA field.

The target locations are SOURCE-native triangle+barycentric samples; they are
NOT a projection onto the predicted M* and do not require source and student
mesh topology to match. The STUDENT queries only its own H(x) and predicted
causal AXIS/MIRA codes at these locations. GT XYZ/weights never enter H(x),
AXIS scene memory or the inference input as privileged source attributes.

Training-only source spatial queries use ground-truth coordinates ONLY as
loss-evaluation locations. Product inference queries the SAME decoder at
predicted final M* vertices. BVH nearest-surface remains a separately
audited candidate option, not the foundation of this route.

Missing or ambiguous source evidence is never synthesized; no motion or
control teacher is implied by native skin weights alone.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Mapping

import torch
from torch import Tensor
import torch.nn.functional as F

from .native_face_layer_truth_v1 import (
    NativeFaceLayerSamplesV1, tensor_sha256_v1,
)

SCHEMA = "RealSaS.RSSvNext.SourceNativeR3SurfaceSkinField.v1"
ADMISSION = "QUALIFIED_NATIVE_R3_SKIN_FIELD_TEACHER"


def _sha64(x: object) -> bool:
    return type(x) is str and len(x) == 64 and all(
        c in "0123456789abcdef" for c in x
    )


@dataclass(frozen=True)
class SourceNativeR3SkinFieldTeacherV1:
    """One registered source geometry + rig + skin, same source identity."""

    source_face_witness: NativeFaceLayerSamplesV1
    native_skin: Tensor                        # [N_source, J_source]
    source_qualification_key: str
    axis_teacher_sequence_sha256: str
    native_skin_joint_order_sha256: str
    sample_mask: Tensor                        # [M] bool source-qualified
    max_samples_per_step: int = 4096

    def receipt_sha256(self) -> str:
        payload = {
            "schema": SCHEMA,
            "source_face_witness_sha256":
                self.source_face_witness.receipt_sha256(),
            "source_asset_sha256":
                self.source_face_witness.source_asset_sha256,
            "native_skin_sha256": tensor_sha256_v1(self.native_skin),
            "sample_mask_sha256": tensor_sha256_v1(self.sample_mask),
            "axis_teacher_sequence_sha256":
                self.axis_teacher_sequence_sha256,
            "native_skin_joint_order_sha256":
                self.native_skin_joint_order_sha256,
        }
        return sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":"),
        ).encode()).hexdigest()

    def replay(
        self, *,
        trusted_registry: Mapping[str, Mapping[str, object]],
        dataset_manifest_sha256: str,
        expected_axis_sequence_sha256: str,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return teacher-only (xyz[1,M,3], normals[1,M,3],
        weights[1,M,J], qualified_mask[1,M]) in native AXIS joint order.
        """
        w = self.source_face_witness
        xyz, _, _ = w.replay()
        v = self.native_skin
        mask = self.sample_mask
        if (
            not _sha64(dataset_manifest_sha256)
            or not _sha64(self.axis_teacher_sequence_sha256)
            or not _sha64(self.native_skin_joint_order_sha256)
            or self.axis_teacher_sequence_sha256 != expected_axis_sequence_sha256
            or v.ndim != 2 or v.shape[0] != len(w.vertices)
            or v.shape[1] < 1 or v.dtype != w.vertices.dtype
            or v.device != w.vertices.device
            or mask.shape != (len(xyz),) or mask.dtype != torch.bool
            or mask.device != v.device or not bool(mask.any())
            or type(self.max_samples_per_step) is not int
            or not 1 <= self.max_samples_per_step <= 65536
            or not bool(torch.isfinite(v).all())
            or bool((v < -1.e-7).any())
            or not bool(torch.allclose(
                v.sum(-1), torch.ones_like(v[:, 0]),
                atol=1.e-5, rtol=0.,
            ))
        ):
            raise ValueError("RSS_VNEXT_SOURCE_R3_SKIN_DOMAIN")
        receipt = trusted_registry.get(self.source_qualification_key)
        expected = {
            "schema": SCHEMA,
            "admission_status": ADMISSION,
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "source_asset_sha256": w.source_asset_sha256,
            "source_face_witness_sha256": w.receipt_sha256(),
            "teacher_receipt_sha256": self.receipt_sha256(),
            "native_skin_sha256": tensor_sha256_v1(v),
            "axis_teacher_sequence_sha256": expected_axis_sequence_sha256,
            "native_skin_joint_order_sha256":
                self.native_skin_joint_order_sha256,
            "source_geometry_rig_skin_share_original_asset_identity": True,
            "source_surface_barycentric_is_native_not_student_nearest": True,
            "source_skin_visible_only_to_loss": True,
            "rights_source_qualified": True,
        }
        if (
            not isinstance(receipt, Mapping)
            or any(receipt.get(k) != value for k, value in expected.items())
        ):
            raise ValueError("RSS_VNEXT_SOURCE_R3_TEACHER_NOT_ADMITTED")
        ids = w.sample_face_ids
        triangles = w.faces[ids]
        target_skin = (
            v[triangles] * w.sample_barycentric[..., None]
        ).sum(dim=1)
        area = torch.cross(
            w.vertices[triangles[:, 1]] - w.vertices[triangles[:, 0]],
            w.vertices[triangles[:, 2]] - w.vertices[triangles[:, 0]],
            dim=-1,
        )
        normals = F.normalize(area, dim=-1)
        if not bool(torch.isfinite(normals).all()):
            raise ValueError("RSS_VNEXT_SOURCE_R3_NORMAL_INVALID")
        return (
            xyz[None], normals[None], target_skin[None], mask[None],
        )


def native_r3_mira_skin_loss_v1(
    *, model, state, axis_hidden: Tensor,
    axis_skin_code_logits: Tensor, axis_teacher_sequence,
    teacher: SourceNativeR3SkinFieldTeacherV1,
    registry: Mapping[str, Mapping[str, object]],
    dataset_manifest_sha256: str, axis_sequence_sha256: str,
    kl_weight: float = 1., l1_weight: float = 1.,
) -> tuple[Tensor, dict[str, Tensor | int]]:
    """Same learned MIRA field at source positions; inference ABI unchanged.

    The source surface is queried through IRIS at the sample XYZ, NOT through
    GT mesh vertices as features. No gradients flow into the sample locations.
    Joint and skin codes come from the student's causal AXIS state.
    """
    if not (0 <= kl_weight <= 8 and 0 <= l1_weight <= 8) or (
        kl_weight == 0 and l1_weight == 0
    ):
        raise ValueError("RSS_VNEXT_SOURCE_R3_LOSS_POLICY")
    xyz, normals, gt, mask = teacher.replay(
        trusted_registry=registry,
        dataset_manifest_sha256=dataset_manifest_sha256,
        expected_axis_sequence_sha256=axis_sequence_sha256,
    )
    # R3 is not an identity-bearing manifold. Two independent SLR surfaces
    # can coincide in XYZ while demanding DIFFERENT skin. A plain H(x)
    # query has no surface-instance address, so reject contradictory targets
    # rather than leaking source component IDs into student conditioning.
    # Different nearby but not coincident surfaces remain independently
    # testable; the indexed same-M* SLR-aware path is the preferred owner
    # for overlapping surface identity.
    eligible = torch.nonzero(mask[0], as_tuple=False).flatten()
    points = xyz[0, eligible]
    strata = torch.stack((
        teacher.source_face_witness.face_layer_ids[
            teacher.source_face_witness.sample_face_ids[eligible]
        ],
        teacher.source_face_witness.face_component_ids[
            teacher.source_face_witness.sample_face_ids[eligible]
        ],
    ), dim=-1)
    span = (
        teacher.source_face_witness.vertices.max(0).values
        - teacher.source_face_witness.vertices.min(0).values
    ).norm().clamp_min(1.e-6)
    quant = torch.round((points-points.min(0).values) / (span*1.e-7))
    _, inverse = torch.unique(quant, dim=0, return_inverse=True)
    for slot in torch.unique(inverse):
        members = (inverse == slot).nonzero(as_tuple=False).flatten()
        if len(members) > 1 and (
            not bool((strata[members] == strata[members[0]]).all())
            and not bool(torch.allclose(
                gt[0, eligible[members]],
                gt[0, eligible[members[0]]].expand(len(members), -1),
                atol=1.e-5, rtol=0.,
            ))
        ):
            raise ValueError("RSS_VNEXT_SOURCE_R3_OVERLAPPING_SLR_IDENTITY_REQUIRED")
    if xyz.device != state.scene_triplanes.device:
        raise ValueError("RSS_VNEXT_SOURCE_R3_DEVICE_MISMATCH")
    if gt.shape[-1] != int(
        (axis_teacher_sequence.kind_ids[0] == 2).sum().item()
    ):
        raise ValueError("RSS_VNEXT_SOURCE_R3_JOINT_ADDRESS_MISMATCH")
    idx = torch.nonzero(mask[0], as_tuple=False).squeeze(-1)
    # Bounded source point sampling is stable across steps: this is a
    # deterministic teacher-only subset, NEVER inference-time source data.
    if len(idx) > teacher.max_samples_per_step:
        picks = torch.linspace(
            0, len(idx)-1, teacher.max_samples_per_step,
            device=idx.device,
        ).round().long()
        idx = idx[picks]
    sample_xyz = xyz[:, idx].detach()
    source_skin = gt[:, idx].detach()
    local_h = model.iris.query(state.scene_triplanes, sample_xyz)["H"]
    if (
        local_h.shape != (
            1, sample_xyz.shape[1], model.cfg.iris.local_feature_dim,
        )
        or not bool(torch.isfinite(local_h).all())
    ):
        raise ValueError("RSS_VNEXT_SOURCE_R3_SHARED_H_DRIFT")
    student_skin, valid, _ = model.mira(
        local_h, sample_xyz, axis_hidden,
        axis_skin_code_logits, axis_teacher_sequence,
        # GT native normals are teacher evidence, not student features.
        # MIRA receives only the same H(x)/XYZ inputs it can compute at
        # inference. An independently learned predicted-normal sampler may
        # be added later, never the source-authoritative GT normals.
        vertex_normals=None,
    )
    if (
        student_skin.shape != source_skin.shape
        or valid.shape != (1, source_skin.shape[-1])
        or not bool(valid.all())
    ):
        raise ValueError("RSS_VNEXT_SOURCE_R3_STUDENT_SKIN_ADDRESS")
    # KL sees support in all source-positive joints even when the production
    # sparse top-K truncates outputs: the hard forward remains production
    # accurate; straight-through gradients remain enabled in MIRA.
    target = source_skin.float().clamp_min(0)
    predicted = student_skin.float().clamp_min(1.e-8)
    kl = F.kl_div(predicted.log(), target, reduction="batchmean")
    l1 = F.smooth_l1_loss(student_skin, source_skin)
    total = kl_weight * kl + l1_weight * l1
    if not bool(torch.isfinite(total)):
        raise ValueError("RSS_VNEXT_SOURCE_R3_LOSS_NONFINITE")
    return total, {"kl": kl, "l1": l1, "qualified_point_count": len(idx)}


__all__ = [
    "SCHEMA", "ADMISSION", "SourceNativeR3SkinFieldTeacherV1",
    "native_r3_mira_skin_loss_v1",
]
