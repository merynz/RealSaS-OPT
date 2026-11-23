from __future__ import annotations

"""Teacher-only source BVH -> same-M* skin correspondence.

AniGen-style nearest-source-triangle lookup PROPOSES a surface support; it is
not an independent ground-truth witness by itself. Source-native component and
layer identities must be independently bound to candidate vertices, and an
external trusted court must admit the full proposal before any MIRA loss uses it.

Never send native rig, source faces or projected weights into student H(x).
The original indexed M* and causal AXIS joint order remain the output address.
This implementation uses trimesh/rtree only in the offline teacher producer;
it contains no AniGen/CUBVH code.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Mapping

import numpy as np
import torch
from torch import Tensor

from .native_face_layer_truth_v1 import (
    NativeFaceLayerSamplesV1, tensor_sha256_v1,
)
from .seeded_mstar_teacher_address_v1 import require_qualified_mstar_teacher_address_v1


SCHEMA = "RealSaS.RSSvNext.NativeSourceBVHLayerSkinSupport.v1"
ADMISSION = "QUALIFIED_INDEPENDENT_SOURCE_BVH_LAYER_SKIN_SUPPORT"
DERIVATION = "SOURCE_BVH_NEAREST_TRIANGLE_LAYER_RESTRICTED_UNQUALIFIED_UNTIL_REPLAY"


def _digest(payload: dict[str, object]) -> str:
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _sha64(value: object) -> bool:
    return (
        type(value) is str and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


@dataclass(frozen=True)
class SourceSpatialSkinSupportV1:
    source_asset_sha256: str
    native_face_witness_sha256: str
    mstar_topology_address_sha256: str
    mstar_faces_sha256: str
    source_face_ids: Tensor             # [V*]; -1 means UNKNOWN
    barycentric: Tensor                # [V*,3]; zero on UNKNOWN
    qualified_candidate_mask: Tensor   # [V*] bool, still ONLY A PROPOSAL
    source_layer_ids: Tensor           # [V*] native-authority intended layer
    source_component_ids: Tensor       # [V*] native-authority intended component
    max_rest_drift_ratio: float = .02
    derivation: str = DERIVATION

    def receipt_sha256(self) -> str:
        fields = {
            "schema": SCHEMA,
            "source_asset_sha256": self.source_asset_sha256,
            "native_face_witness_sha256": self.native_face_witness_sha256,
            "mstar_topology_address_sha256": self.mstar_topology_address_sha256,
            "mstar_faces_sha256": self.mstar_faces_sha256,
            "derivation": self.derivation,
            "max_rest_drift_ratio": self.max_rest_drift_ratio,
        }
        for name in (
            "source_face_ids", "barycentric", "qualified_candidate_mask",
            "source_layer_ids", "source_component_ids",
        ):
            fields[name] = tensor_sha256_v1(getattr(self, name))
        return _digest(fields)

    def validate(
        self, *, witness: NativeFaceLayerSamplesV1,
        candidate_faces: Tensor, candidate_rest: Tensor,
        active_mstar_topology_address_sha256: str,
    ) -> None:
        witness.replay()
        require_qualified_mstar_teacher_address_v1(
            transport_address_sha256=self.mstar_topology_address_sha256,
            active_mstar_address_sha256=active_mstar_topology_address_sha256,
        )
        v = candidate_rest.shape[1] if candidate_rest.ndim == 3 else -1
        ids, bary, mask = (
            self.source_face_ids, self.barycentric, self.qualified_candidate_mask,
        )
        if (
            self.derivation != DERIVATION
            or self.source_asset_sha256 != witness.source_asset_sha256
            or self.native_face_witness_sha256 != witness.receipt_sha256()
            or self.mstar_faces_sha256 != tensor_sha256_v1(candidate_faces)
            or candidate_rest.ndim != 3 or candidate_rest.shape != (1, v, 3)
            or v < 1 or candidate_faces.ndim != 2
            or candidate_faces.shape[-1] != 3
            or candidate_faces.dtype != torch.long
            or ids.shape != (v,) or ids.dtype != torch.long
            or bary.shape != (v, 3) or bary.dtype != candidate_rest.dtype
            or mask.shape != (v,) or mask.dtype != torch.bool
            or self.source_layer_ids.shape != (v,)
            or self.source_component_ids.shape != (v,)
            or self.source_layer_ids.dtype != torch.long
            or self.source_component_ids.dtype != torch.long
            or not 0 < self.max_rest_drift_ratio <= .07
            or not bool(mask.any())
            or not bool(torch.isfinite(candidate_rest).all())
            or not bool(torch.isfinite(bary).all())
            or any(t.device != candidate_rest.device for t in (
                ids, bary, mask, self.source_layer_ids,
                self.source_component_ids, candidate_faces,
            ))
            or bool((ids[mask] < 0).any())
            or bool((ids[mask] >= len(witness.faces)).any())
            or bool((ids[~mask] != -1).any())
            or bool((bary[~mask] != 0).any())
            or bool((self.source_layer_ids < 0).any())
            or bool((self.source_component_ids < 0).any())
            or bool((bary[mask] < -1.e-6).any())
            or bool((bary[mask] > 1. + 1.e-6).any())
            or not bool(torch.allclose(
                bary[mask].sum(-1), torch.ones_like(bary[mask, 0]),
                atol=1.e-5, rtol=0.,
            ))
        ):
            raise ValueError("RSS_VNEXT_SOURCE_BVH_SUPPORT_DOMAIN")
        f = ids[mask]
        if (
            not torch.equal(witness.face_layer_ids[f], self.source_layer_ids[mask])
            or not torch.equal(
                witness.face_component_ids[f], self.source_component_ids[mask],
            )
        ):
            raise ValueError("RSS_VNEXT_SOURCE_BVH_CROSS_LAYER_OR_COMPONENT")
        source_xyz = (
            witness.vertices[witness.faces[f]] * bary[mask, :, None]
        ).sum(dim=1)
        span = (witness.vertices.max(0).values - witness.vertices.min(0).values).norm()
        distances = (candidate_rest[0, mask].detach() - source_xyz).norm(dim=-1)
        if (
            not bool(torch.isfinite(distances).all())
            or bool((distances > span.clamp_min(1.e-6) * self.max_rest_drift_ratio).any())
        ):
            raise ValueError("RSS_VNEXT_SOURCE_BVH_REST_SUPPORT_DRIFT")


@dataclass(frozen=True)
class SourceNativeSpatialSkinTransportV1:
    support: SourceSpatialSkinSupportV1
    source_qualification_key: str
    native_skin: Tensor                # [N_source, J] native indexed source vertices
    axis_teacher_sequence_sha256: str
    native_skin_joint_order_sha256: str

    def replay(
        self, *, witness: NativeFaceLayerSamplesV1,
        candidate_faces: Tensor, candidate_rest: Tensor,
        active_mstar_topology_address_sha256: str,
        trusted_source_registry: Mapping[str, Mapping[str, object]],
        dataset_manifest_sha256: str,
        expected_axis_teacher_sequence_sha256: str,
    ) -> tuple[Tensor, Tensor]:
        """Returns (skin[B=1,V*,J], eligible_mask[V*]). NO model inputs."""
        self.support.validate(
            witness=witness, candidate_faces=candidate_faces,
            candidate_rest=candidate_rest,
            active_mstar_topology_address_sha256=active_mstar_topology_address_sha256,
        )
        if (
            not _sha64(dataset_manifest_sha256)
            or not _sha64(self.axis_teacher_sequence_sha256)
            or not _sha64(self.native_skin_joint_order_sha256)
            or self.axis_teacher_sequence_sha256 != expected_axis_teacher_sequence_sha256
            or self.native_skin.ndim != 2
            or self.native_skin.shape[0] != len(witness.vertices)
            or self.native_skin.shape[1] < 1
            or self.native_skin.dtype != candidate_rest.dtype
            or self.native_skin.device != candidate_rest.device
            or not bool(torch.isfinite(self.native_skin).all())
            or bool((self.native_skin < 0).any())
            or not bool(torch.allclose(
                self.native_skin.sum(-1),
                torch.ones_like(self.native_skin[:, 0]), atol=1.e-5, rtol=0.,
            ))
        ):
            raise ValueError("RSS_VNEXT_SOURCE_BVH_NATIVE_SKIN_DOMAIN")
        receipt = trusted_source_registry.get(self.source_qualification_key)
        expected = {
            "schema": SCHEMA,
            "admission_status": ADMISSION,
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "source_asset_sha256": witness.source_asset_sha256,
            "native_face_witness_sha256": witness.receipt_sha256(),
            "source_bvh_proposal_sha256": self.support.receipt_sha256(),
            "candidate_mstar_topology_address_sha256":
                active_mstar_topology_address_sha256,
            "candidate_faces_sha256": tensor_sha256_v1(candidate_faces),
            "axis_teacher_sequence_sha256": expected_axis_teacher_sequence_sha256,
            "native_skin_joint_order_sha256": self.native_skin_joint_order_sha256,
            "native_skin_sha256": tensor_sha256_v1(self.native_skin),
            "candidate_component_and_layer_independently_verified": True,
            "source_bvh_candidate_replayed_against_native_geometry": True,
            "source_skin_columns_match_axis_joint_order": True,
            "generated_views_as_source_truth": False,
            "source_data_hidden_from_student_H": True,
            "rights_source_qualified": True,
        }
        if (
            not isinstance(receipt, Mapping)
            or any(receipt.get(k) != value for k, value in expected.items())
        ):
            raise ValueError("RSS_VNEXT_SOURCE_BVH_UNQUALIFIED_PROPOSAL")
        mask = self.support.qualified_candidate_mask
        ids = self.support.source_face_ids[mask]
        bary = self.support.barycentric[mask]
        weights = (
            self.native_skin[witness.faces[ids]] * bary[..., None]
        ).sum(dim=1)
        skin = torch.zeros(
            (1, candidate_rest.shape[1], self.native_skin.shape[1]),
            device=candidate_rest.device, dtype=candidate_rest.dtype,
        )
        skin[0, mask] = weights
        if not bool(torch.allclose(
            weights.sum(-1), torch.ones_like(weights[:, 0]),
            atol=1.e-5, rtol=0.,
        )):
            raise ValueError("RSS_VNEXT_SOURCE_BVH_SKIN_SIMPLEX_DRIFT")
        return skin, mask


def propose_source_bvh_support_v1(
    *, witness: NativeFaceLayerSamplesV1,
    candidate_rest: Tensor, candidate_faces: Tensor,
    source_layer_ids_for_candidates: Tensor,
    source_component_ids_for_candidates: Tensor,
    mstar_topology_address_sha256: str,
    max_distance_ratio: float = .02,
    candidate_normals: Tensor | None = None,
    min_normal_dot: float = .0,
) -> SourceSpatialSkinSupportV1:
    """Offline/source-privileged support candidate, not admitted GT.

    Caller supplies source-verified per-candidate layer/component membership;
    using student predictions here does NOT qualify a teacher. Large meshes
    require trimesh's accelerated nearest-triangle backend (rtree). The tiny
    brute-force path is intentionally limited to testing and diagnostics.
    """
    witness.replay()
    if (
        candidate_rest.ndim != 3 or candidate_rest.shape[0] != 1
        or candidate_rest.shape[2] != 3
        or candidate_faces.ndim != 2 or candidate_faces.shape[1] != 3
        or candidate_faces.dtype != torch.long
        or not 0 < max_distance_ratio <= .07
        or not -1 <= min_normal_dot <= 1
    ):
        raise ValueError("RSS_VNEXT_SOURCE_BVH_PROPOSAL_CONFIG")
    v = candidate_rest.shape[1]
    if (
        source_layer_ids_for_candidates.shape != (v,)
        or source_component_ids_for_candidates.shape != (v,)
        or any(t.dtype != torch.long for t in (
            source_layer_ids_for_candidates, source_component_ids_for_candidates,
        ))
        or candidate_normals is not None
        and candidate_normals.shape != (v, 3)
        or not _sha64(mstar_topology_address_sha256)
    ):
        raise ValueError("RSS_VNEXT_SOURCE_BVH_SOURCE_STRATA_REQUIRED")

    try:
        import trimesh
    except ImportError as exc:
        raise RuntimeError("RSS_VNEXT_SOURCE_BVH_TRIMESH_REQUIRED") from exc

    xyz = candidate_rest[0].detach().cpu().numpy()
    src_v = witness.vertices.detach().cpu().numpy()
    src_f = witness.faces.detach().cpu().numpy()
    src_layers = witness.face_layer_ids.detach().cpu().numpy()
    src_components = witness.face_component_ids.detach().cpu().numpy()
    layers = source_layer_ids_for_candidates.detach().cpu().numpy()
    comps = source_component_ids_for_candidates.detach().cpu().numpy()
    norms = (
        candidate_normals.detach().cpu().numpy()
        if candidate_normals is not None else None
    )
    if not np.isfinite(xyz).all() or (norms is not None and not np.isfinite(norms).all()):
        raise ValueError("RSS_VNEXT_SOURCE_BVH_NONFINITE_CANDIDATE")

    span = max(float(np.linalg.norm(src_v.max(axis=0) - src_v.min(axis=0))), 1.e-6)
    max_distance = span * max_distance_ratio
    ids = np.full(v, -1, dtype=np.int64)
    bary = np.zeros((v, 3), dtype=xyz.dtype)
    ok = np.zeros(v, dtype=bool)
    for layer, component in sorted(set(zip(layers.tolist(), comps.tolist()))):
        members = np.flatnonzero((layers == layer) & (comps == component))
        if layer < 0 or component < 0:
            continue
        orig_face_indices = np.flatnonzero(
            (src_layers == layer) & (src_components == component)
        )
        if len(members) == 0 or len(orig_face_indices) == 0:
            continue
        mesh = trimesh.Trimesh(
            vertices=src_v, faces=src_f[orig_face_indices], process=False,
        )
        # Never fall back to O(V*F) on full real character sources.
        finder = (
            trimesh.proximity.closest_point_naive
            if len(orig_face_indices) <= 128
            else trimesh.proximity.closest_point
        )
        try:
            closest, distances, face_local = finder(mesh, xyz[members])
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError(
                "RSS_VNEXT_SOURCE_BVH_ACCELERATED_BACKEND_REQUIRED"
            ) from exc
        chosen = src_f[orig_face_indices[face_local]]
        tri = src_v[chosen]
        bc = trimesh.triangles.points_to_barycentric(tri, closest)
        bc = np.maximum(bc, 0.)
        bc = bc / np.maximum(bc.sum(axis=1, keepdims=True), 1.e-12)
        accepted = np.isfinite(bc).all(axis=1) & np.isfinite(distances)
        accepted &= distances <= max_distance
        if norms is not None:
            raw_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            raw_n /= np.maximum(np.linalg.norm(raw_n, axis=-1, keepdims=True), 1.e-12)
            normalized = norms[members] / np.maximum(
                np.linalg.norm(norms[members], axis=-1, keepdims=True), 1.e-12,
            )
            accepted &= np.sum(raw_n * normalized, axis=-1) >= min_normal_dot
        actual = members[accepted]
        ids[actual] = orig_face_indices[face_local[accepted]]
        bary[actual] = bc[accepted].astype(bary.dtype)
        ok[actual] = True
    support = SourceSpatialSkinSupportV1(
        source_asset_sha256=witness.source_asset_sha256,
        native_face_witness_sha256=witness.receipt_sha256(),
        mstar_topology_address_sha256=mstar_topology_address_sha256,
        mstar_faces_sha256=tensor_sha256_v1(candidate_faces),
        source_face_ids=torch.as_tensor(ids, device=candidate_rest.device),
        barycentric=torch.as_tensor(
            bary, device=candidate_rest.device, dtype=candidate_rest.dtype,
        ),
        qualified_candidate_mask=torch.as_tensor(ok, device=candidate_rest.device),
        source_layer_ids=source_layer_ids_for_candidates.clone(),
        source_component_ids=source_component_ids_for_candidates.clone(),
        max_rest_drift_ratio=max_distance_ratio,
    )
    support.validate(
        witness=witness, candidate_faces=candidate_faces,
        candidate_rest=candidate_rest,
        active_mstar_topology_address_sha256=mstar_topology_address_sha256,
    )
    return support


__all__ = [
    "SCHEMA", "ADMISSION", "DERIVATION", "SourceSpatialSkinSupportV1",
    "SourceNativeSpatialSkinTransportV1", "propose_source_bvh_support_v1",
]
