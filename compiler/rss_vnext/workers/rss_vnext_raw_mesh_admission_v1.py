from __future__ import annotations

"""Real-source 2D silhouette qualification for uncalibrated RSS two-image Mesh.

This creates a CanonicalMeshIR **only** when an exact TESSA token decode and
the two *original* alpha silhouettes support the proposed surface. FRONT/BACK
orientations are USER CLAIMS. The fitted orthographic view transforms are
camera HYPOTHESES, never original measured camera rays, source depth, texture
ownership, hidden geometry truth or mechanical qualification.
"""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import io
import math
from typing import Any

import numpy as np
from PIL import Image

from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import mint_canonical_mesh_v1
from compiler.realsas_compiler_core.hashing import content_sha256
from compiler.realsas_compiler_core.mechanical_carrier_evidence_v1 import (
    build_mechanical_carrier_evidence_v1,
)
from compiler.realsas_compiler_core.mesh.product_coverage_v1 import (
    coverage_metrics, rasterize_triangles_half_integer_top_left,
    source_connected_component_recall_metrics,
)
from compiler.realsas_compiler_core.product_authority_v1 import (
    CanonicalMeshCandidateIR, CanonicalMeshVertexCandidateIR,
    ComponentCarrierDecisionIR, ComponentRegionIR, RiggingSurfaceIR,
    build_component_carrier_policy,
    build_mechanical_partition, canonical_mesh_candidate_lineage_hash,
    validate_canonical_mesh_candidate,
)
from compiler.realsas_compiler_core.surface_addressing_v1 import (
    StaticCanonicalMeshQualificationIR, build_surface_addressing,
    static_mesh_qualification_hash,
)
from compiler.realsas_compiler_core.types import SurfaceNode, SurfaceSupportBinding
from compiler.realsas_compiler_core.rss_vnext_uncalibrated_upload_v1 import (
    RSSvNextUncalibratedTwoImageSourceV1,
)
from compiler.realsas_compiler_core.silhouette_metrics_v2 import (
    silhouette_distance_metrics,
)

_MAX_VIEW_SIDE = 384
_MAX_FACE_RASTER_VISITS = 3_000_000
_MAX_VERTICES = 32768
_MAX_FACES = 32768
_THRESHOLDS = {
    "min_recall": .90, "min_precision": .90,
    "min_component_recall": .85, "max_edge_p95": 2.,
    "max_hole": .10, "max_interior_uncovered": .10,
}


def _replay_tessa(scene: dict[str, np.ndarray], receipt: dict[str, Any]) -> dict | None:
    from .rss_vnext_material_record_archive_v1 import ABI as RECORD_ABI
    if receipt.get("topology_candidate_abi")==RECORD_ABI:
        raise RuntimeError("MATERIAL_RECORD_CANONICAL_ADMISSION_NOT_MIGRATED")
    if receipt.get("topology_candidate_abi")=="EXPLICIT_MATERIAL_MESH_V1":
        from .rss_vnext_mesh_executor_v3 import _replay_material_topology
        return _replay_material_topology(scene,receipt)
    # The seeded v1 candidate's exact IRIS scene hash, parent support,
    # component incidence and geometry were already measured by Mesh court.
    # There is NO independent TESSA triangle token sequence to replay.
    if receipt.get("topology_candidate_abi") == "ONE_IRIS_SEEDED_MESH_V1":
        fields = (
            "tessa_candidate_mechanics_local_features",
            "tessa_seed_vertex_parent_indices",
            "tessa_seed_vertex_parent_weights",
        )
        if (
            any(k not in scene for k in fields)
            or receipt.get("tessa_mesh_candidate_authority")
                != "UNQUALIFIED_IRIS_SEEDED_SURFACE_ONLY"
            or receipt.get("tessa_seed_original_vertex_count", 0) < 3
            or receipt.get("tessa_seed_original_face_count", 0) < 1
            or scene["tessa_seed_vertex_parent_indices"].shape
                != (scene["tessa_candidate_rest_vertices"].shape[1], 2)
        ):
            raise RuntimeError("RSS_VNEXT_RAW_MESH_SEEDED_PARENT_REPLAY_REQUIRED")
        return
    from dataclasses import fields
    from models.tessa.v3.config_v3 import TESSAStructuralizerConfigV3
    from models.tessa.v2.court_v2 import _codec_config, evaluate_decoded_topology_v2
    from models.tessa.v1.sequence_codec_v1 import decode_tessa_asset_sequence_v1

    raw = receipt.get("tessa_decoder_config")
    allowed = {f.name for f in fields(TESSAStructuralizerConfigV3)}
    if type(raw) is not dict or set(raw) != allowed:
        raise RuntimeError("RSS_VNEXT_RAW_MESH_TESSA_CONFIG_NOT_PINNED")
    cfg = TESSAStructuralizerConfigV3(**raw)
    cfg.validate()
    token_rows = scene["tessa_topology_token_ids"]
    if (
        token_rows.dtype.kind not in "iu" or token_rows.shape[0] != 1
        or token_rows.shape[1] > 131072
    ):
        raise RuntimeError("RSS_VNEXT_RAW_MESH_TESSA_TOKEN_DOMAIN")
    tokens = tuple(map(int, token_rows[0]))
    court = evaluate_decoded_topology_v2(tokens, config=cfg)
    if (
        not court.grammar_valid or court.zero_area_face_count
        or court.nonmanifold_edge_count or not court.finite_geometry
        or not court.within_scale_policy
    ):
        raise RuntimeError("RSS_VNEXT_RAW_MESH_TESSA_TOPOLOGY_COURT_FAILED")
    decoded = decode_tessa_asset_sequence_v1(tokens, cfg=_codec_config(cfg))
    base = scene["tessa_candidate_base_vertices"][0]
    faces = scene["tessa_candidate_faces"]
    components = scene["tessa_candidate_vertex_components"]
    face_components = scene["tessa_candidate_face_components"]
    if (
        not np.array_equal(faces, decoded.faces)
        or not np.array_equal(components, decoded.vertex_component_indices)
        or not np.array_equal(face_components, decoded.face_component_indices)
        or base.shape != decoded.vertices_normalized.shape
        or not np.allclose(
            base, decoded.vertices_normalized * 2.,
            rtol=0., atol=2.e-6,
        )
    ):
        raise RuntimeError("RSS_VNEXT_RAW_MESH_TESSA_TOKEN_SURFACE_MISMATCH")


def _observed_alpha(source: RSSvNextUncalibratedTwoImageSourceV1, index: int):
    if source.view_claims != ("FRONT", "BACK"):
        return None, "FRONT_AND_BACK_VIEW_CLAIMS_REQUIRED"
    if not source.source_images[index]["source_alpha_present"]:
        return None, "SOURCE_HAS_NO_OBSERVED_ALPHA"
    with Image.open(io.BytesIO(source.original_files[index])) as image:
        rgba = image.convert("RGBA")
        width, height = rgba.size
        factor = min(1., _MAX_VIEW_SIDE / max(width, height))
        new_size = (max(16, round(width * factor)), max(16, round(height * factor)))
        if new_size != rgba.size:
            rgba = rgba.resize(new_size, resample=Image.Resampling.NEAREST)
        alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
        mask = alpha >= 128
    count = int(np.count_nonzero(mask))
    if count < 20 or count > mask.size * .95:
        return None, "SOURCE_ALPHA_IS_EMPTY_OR_FULL_FRAME"
    return mask, None


def _project_fitted(
    xyz: np.ndarray, source_mask: np.ndarray, view_index: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    height, width = source_mask.shape
    pixels_y, pixels_x = np.where(source_mask)
    # User FRONT/BACK is an orientation hypothesis, not a calibration record.
    uv = xyz[:, :2].copy()
    uv[:, 0] *= (1. if view_index == 0 else -1.)
    uv[:, 1] *= -1.
    low = uv.min(axis=0)
    high = uv.max(axis=0)
    span = high - low
    observed_low = np.array([pixels_x.min(), pixels_y.min()], dtype=np.float64)
    observed_high = np.array([pixels_x.max() + 1, pixels_y.max() + 1], dtype=np.float64)
    image_span = observed_high - observed_low
    if min(span) < 1e-5 or min(image_span) < 2:
        raise RuntimeError("RSS_VNEXT_RAW_MESH_FITTED_PROJECTION_DEGENERATE")
    scale = float(min(image_span / span))
    if scale < 1e-7 or not math.isfinite(scale):
        raise RuntimeError("RSS_VNEXT_RAW_MESH_CAMERA_SCALE_INVALID")
    offset = .5 * (observed_low + observed_high) - scale * (.5 * (low + high))
    projected = uv * scale + offset
    return projected, {
        "camera_authority": "FITTED_UNCALIBRATED_ORTHOGRAPHIC_HYPOTHESIS",
        "view_claim": ("FRONT", "BACK")[view_index],
        "screen_scale_px_per_model_unit": scale,
        "screen_offset_xy_px": [float(x) for x in offset],
        "source_camera_was_observed": False,
    }


def _measure_source_views(
    source: RSSvNextUncalibratedTwoImageSourceV1,
    xyz: np.ndarray, faces: np.ndarray,
) -> tuple[bool, list[dict[str, Any]]]:
    views = []
    for i in range(2):
        source_mask, blocker = _observed_alpha(source, i)
        if blocker is not None:
            views.append({"view_index": i, "accepted": False, "blocker": blocker,
                          "original_bytes_sha256": sha256(source.original_files[i]).hexdigest()})
            continue
        height, width = source_mask.shape
        points, hypothesis = _project_fitted(xyz, source_mask, i)
        # Bound worst-case raster work BEFORE entering the pure Python rasterizer.
        visits = 0
        triangles = []
        for tri in faces:
            p = points[tri]
            width_bbox = min(width, max(0, math.ceil(float(np.ptp(p[:, 0])) + 2)))
            height_bbox = min(height, max(0, math.ceil(float(np.ptp(p[:, 1])) + 2)))
            visits += width_bbox * height_bbox
            if visits > _MAX_FACE_RASTER_VISITS:
                raise RuntimeError("RSS_VNEXT_RAW_MESH_RASTER_RESOURCE_LIMIT")
            triangles.append(tuple(tuple(float(x) for x in xy) for xy in p))
        rendered = rasterize_triangles_half_integer_top_left(
            triangles, width=width, height=height,
        )
        foreground = source_mask.astype(np.uint8).tobytes(order="C")
        stats = coverage_metrics(foreground, rendered, width=width, height=height)
        components = source_connected_component_recall_metrics(
            foreground, rendered, width=width, height=height,
            minimum_foreground_fraction=.005,
        )
        raster = np.frombuffer(rendered, dtype=np.uint8).reshape(height, width).astype(bool)
        if not raster.any():
            edge_p95 = float("inf")
        else:
            _, edge_p95, _ = silhouette_distance_metrics(source_mask, raster)
        accepted = (
            stats["recall"] >= _THRESHOLDS["min_recall"]
            and stats["precision"] >= _THRESHOLDS["min_precision"]
            and stats["largest_coherent_hole_fraction"] <= _THRESHOLDS["max_hole"]
            and stats["interior_uncovered_fraction"] <= _THRESHOLDS["max_interior_uncovered"]
            and components["eligible_component_count"] > 0
            and components["minimum_eligible_component_recall"] >= _THRESHOLDS["min_component_recall"]
            and edge_p95 <= _THRESHOLDS["max_edge_p95"]
        )
        views.append({
            "view_index": i,
            "accepted": bool(accepted),
            "original_bytes_sha256": sha256(source.original_files[i]).hexdigest(),
            "raster_source_alpha_sha256": sha256(foreground).hexdigest(),
            "predicted_raster_sha256": sha256(rendered).hexdigest(),
            "raster_resolution": [width, height],
            "measured": stats,
            "component_recall": components,
            "silhouette_edge_p95_px": edge_p95,
            "camera_hypothesis": hypothesis,
            "source_depth_observed": False,
            "source_rgb_surface_ownership_qualified": False,
        })
    return all(row["accepted"] for row in views), views


def _quality_metrics(xyz: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    tri = xyz[faces]
    e01 = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=-1)
    e12 = np.linalg.norm(tri[:, 2] - tri[:, 1], axis=-1)
    e20 = np.linalg.norm(tri[:, 0] - tri[:, 2], axis=-1)
    long = np.maximum.reduce((e01, e12, e20))
    area2 = np.linalg.norm(np.cross(
        tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0],
    ), axis=-1)
    if (
        len(faces) < 1 or np.any(area2 <= 1e-10)
        or not np.isfinite(area2).all()
        or not np.isfinite(long).all()
    ):
        return {"passed": False, "reason": "DEGENERATE_OR_NONFINITE_SURFACE"}
    max_aspect = float((long * long / area2).max())
    angles = []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u = tri[:, b] - tri[:, a]
        v = tri[:, c] - tri[:, a]
        dot = np.einsum("ij,ij->i", u, v)
        denominator = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
        angle = np.degrees(np.arccos(
            np.clip(dot / np.maximum(denominator, 1e-12), -1., 1.),
        ))
        angles.append(float(angle.min()))
    minimum = min(angles)
    return {
        "passed": bool(minimum >= 7.5 and max_aspect <= 16.),
        "minimum_angle_deg": minimum,
        "maximum_aspect_longest_over_min_altitude": max_aspect,
        "policy_min_angle_deg": 7.5,
        "policy_max_aspect": 16.,
    }


def measure_v8_indexed_bind_quality_v1(xyz: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    """Static indexed carrier validity is not remeshing or solver quality.

    Preserve the archive's area floor and report the legacy shape quality
    thresholds separately. Finite skinny triangles are valid raw addresses;
    they are not evidence of physical or simulation mesh quality.
    """
    shape=_quality_metrics(xyz,faces)
    if shape.get("reason")=="DEGENERATE_OR_NONFINITE_SURFACE":
        return dict(passed=False,shape_quality=shape,
            policy="FINITE_NONDEGENERATE_INDEXED_CARRIER_V1",physical_mesh_quality_qualified=False)
    return dict(passed=True,shape_quality=shape,
        policy="FINITE_NONDEGENERATE_INDEXED_CARRIER_V1",
        shape_quality_repair_advisory=not shape["passed"],
        physical_mesh_quality_qualified=False)


def _candidate_from_tessa(
    *, xyz: np.ndarray, faces: np.ndarray, component_ids: np.ndarray,
    receipt: dict[str, Any], scene_digest: str,
    incidence_representatives: np.ndarray | None = None,
    bind_reference_v8: bool = False,
) -> tuple[Any, Any, Any, Any]:
    # The source of this geometric mesh is the learned TESSA proposal, not a
    # source-ray reconstruction. The screen-space court alone decides admission.
    from compiler.realsas_compiler_core.product_authority_v1 import (
        canonical_mesh_candidate_lineage_hash as candidate_hash,
    )
    identity = content_sha256({
        "schema": "RealSaS.RSSvNext.RawMeshCandidateSource.v1",
        "source_binding": receipt["source_binding_sha256"],
        "scene_digest": scene_digest,
        "checkpoint": receipt["checkpoint_sha256"],
    })
    n = xyz.shape[0]
    vertex_ids = tuple("RSSV:%08d" % i for i in range(n))
    from compiler.realsas_compiler_core.canonical_material_incidence_v1 import REPRESENTATIVE_KEY
    material=receipt.get("topology_candidate_abi")=="EXPLICIT_MATERIAL_MESH_V1"
    if material!=(incidence_representatives is not None):
        raise RuntimeError("MATERIAL_CANONICAL_INCIDENCE_PRESENCE_DRIFT")
    if material:
        reps=incidence_representatives
        if (reps.shape!=(n,) or reps.dtype!=np.int64 or np.any(reps<0)
            or np.any(reps>=n) or not np.array_equal(reps[reps],reps)
            or not np.array_equal(xyz[reps],xyz)):
            raise RuntimeError("MATERIAL_CANONICAL_INCIDENCE_DOMAIN")
    surface_ids = tuple("RSSS:%s:%08d" % (identity[:16], i) for i in range(n))
    component_names = {
        int(comp): "RSSC:%s:%d" % (identity[:16], int(comp))
        for comp in np.unique(component_ids)
    }
    source = RiggingSurfaceIR(
        surface_nodes=tuple(
            SurfaceNode(
                surface_id=surface_ids[i],
                P=tuple(float(x) for x in xyz[i]),
                support_views=(),
                provenance_refs=(scene_digest,),
                source_observation_ids=(),
                metadata={"neural_geometry_not_source_3d_truth": True},
            )
            for i in range(n)
        ),
        geometry_lineage_hash=identity,
        builder_id="RSS_VNEXT_TESSA_LEARNED_PROPOSAL_BASIS",
        metadata={"source_surface_qualified": False},
    )
    # O(V+C) rather than scanning all vertices once for each component.
    members = {comp: [] for comp in component_names}
    for i, comp in enumerate(component_ids):
        members[int(comp)].append(surface_ids[i])
    partition = build_mechanical_partition(
        surface=source,
        components=tuple(
            ComponentRegionIR(
                component_id=component_names[comp],
                surface_ids=tuple(members[comp]),
                evidence_refs=(scene_digest,),
                metadata={"mechanical_separability": "UNKNOWN"},
            ) for comp in sorted(component_names)
        ),
        boundary_constraints=(),
        metadata={"component_ids_from_tessa": True},
    )
    carrier_policy = build_component_carrier_policy(
        partition=partition,
        decisions=tuple(
            ComponentCarrierDecisionIR(
                component_id=component_names[comp], carrier_class="MESH",
                evidence_refs=(scene_digest,),
                metadata={"source_3d_truth": False},
            ) for comp in sorted(component_names)
        ),
    )
    surface_vertices = tuple(
        CanonicalMeshVertexCandidateIR(
            candidate_vertex_id=vertex_ids[i],
            support_binding=SurfaceSupportBinding(
                mode="IDENTITY_SURFACE_NODE",
                coefficients=((surface_ids[i], 1.),),
                metadata={"support": "TESSA_PREDICTED_3D_POSITION"},
            ),
            component_id=component_names[int(component_ids[i])],
            P=tuple(float(v) for v in xyz[i]),
            metadata={"vertex_index": i, "model_generated_geometry": True,
                **({REPRESENTATIVE_KEY:vertex_ids[int(reps[i])]} if material else {})},
        )
        for i in range(n)
    )
    face_ids = tuple(tuple(vertex_ids[int(index)] for index in face) for face in faces)
    edge_ids = tuple(sorted({
        tuple(sorted((vertex_ids[int(a)], vertex_ids[int(b)])))
        for face in faces
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0]))
    }))
    candidate = CanonicalMeshCandidateIR(
        vertices=surface_vertices, faces=face_ids, edges=edge_ids,
        surface_binding_hash=source.geometry_lineage_hash,
        partition_binding_hash=partition.partition_lineage_hash,
        carrier_policy_binding_hash=carrier_policy.carrier_policy_lineage_hash,
        producer_id=("RSS_VNEXT_V8_INDEXED_BIND_SURFACE" if bind_reference_v8
                     else "RSS_VNEXT_RAW_TWO_SOURCE_TESSA"),
        producer_policy_hash=content_sha256({"schema": ("RSSvNext.V8BindObservationMeshPolicy.v1"
            if bind_reference_v8 else "RSSvNext.RawTwoViewMeshPolicy.v1")}),
        candidate_lineage_hash="",
        metadata={"source_3d_independently_observed": False,
                  "original_scene_cas_sha256": scene_digest},
    )
    candidate = replace(
        candidate, candidate_lineage_hash=candidate_hash(candidate),
    )
    validate_canonical_mesh_candidate(
        candidate, surface=source, partition=partition,
        carrier_policy=carrier_policy,
    )
    return candidate, source, partition, carrier_policy


def admit_raw_two_view_mesh_v1(
    *,
    source: RSSvNextUncalibratedTwoImageSourceV1,
    scene: dict[str, np.ndarray],
    receipt: dict[str, Any],
    scene_digest: str,
) -> tuple[Any | None, Any | None, dict[str, Any]]:
    """Return only an independently measured canonical static carrier or FAIL.

    A learned checkpoint may propose any topology. It cannot label its own
    normals/silhouettes as source observations; this court recomputes actual
    original-alpha comparisons from immutable input file bytes.
    """
    if scene["tessa_candidate_rest_vertices"].shape[1] > _MAX_VERTICES or (
        scene["tessa_candidate_faces"].shape[0] > _MAX_FACES
    ):
        raise RuntimeError("RSS_VNEXT_RAW_MESH_STATIC_RESOURCE_LIMIT")
    material_incidence=_replay_tessa(scene, receipt)
    xyz = scene["tessa_candidate_rest_vertices"][0].astype(np.float64)
    faces = scene["tessa_candidate_faces"].astype(np.int64)
    components = scene["tessa_candidate_vertex_components"].astype(np.int64)
    quality = _quality_metrics(xyz, faces)
    qualified, views = _measure_source_views(source, xyz, faces)
    qualified = bool(qualified and quality["passed"])
    witness = {
        "schema": "RealSaS.RSSvNext.RawTwoObservedViewStaticAdmission.v1",
        "source_binding_sha256": source.source_binding_sha256,
        "scene_content_sha256": scene_digest,
        "unified_checkpoint_sha256": receipt["checkpoint_sha256"],
        "original_camera_calibrated": False,
        "camera_hypotheses_are_observed": False,
        "original_alpha_only_observation": True,
        "source_3d_depth_observed": False,
        "source_rgb_surface_ownership_qualified": False,
        "hidden_geometry_qualified": False,
        "view_results": views,
        "mesh_static_conditioning": quality,
        "source_static_silhouette_qualified": bool(qualified),
        "product_revision_minted": False,
    }
    if material_incidence is not None:
        # Scene CAS binds the exact raw-address relation. Canonical mesh
        # retains raw vertex/face IDs; no mechanical component merge.
        witness["material_incidence_replay"]=material_incidence
        witness["material_incidence_representatives"]=scene[
            "tessa_material_incidence_representatives"].tolist()
    if not qualified:
        return None, None, witness
    candidate, _, _, _ = _candidate_from_tessa(
        xyz=xyz, faces=faces, component_ids=components,
        receipt=receipt, scene_digest=scene_digest,
        incidence_representatives=scene["tessa_material_incidence_representatives"]
            if material_incidence is not None else None,
    )
    addresses = build_surface_addressing(candidate)
    static = StaticCanonicalMeshQualificationIR(
        candidate_mesh_binding_hash=candidate.candidate_lineage_hash,
        surface_addressing_binding_hash=addresses.addressing_hash,
        appearance_domain_binding_hash="",
        geometry_gate_binding_hash=content_sha256(witness),
        partition_binding_hash=candidate.partition_binding_hash,
        qualification_report={
            "status": "PASS_STATIC_CANONICAL_CARRIER",
            "static_quality_policy_passed": quality["passed"],
            "source_fidelity_qualification_passed": True,
            "source_fidelity_scope": "TWO_ORIGINAL_ALPHA_MASKS_WITH_FITTED_CAMERA_HYPOTHESES",
            "source_3d_geometry_qualified": False,
            "source_original_camera_qualified": False,
            "source_rgb_surface_ownership_qualified": False,
            "source_hidden_surface_truth_claimed": False,
            "demo_geometry_lineage": False,
        },
        qualification_hash="",
        metadata={
            "source_geometry_unobserved": True,
            "two_original_source_silhouettes_recomputed": True,
            "camera_hypotheses_not_calibrated": True,
        },
    )
    static = replace(static, qualification_hash=static_mesh_qualification_hash(static))
    carrier = build_mechanical_carrier_evidence_v1(
        candidate, static_qualification=static, surface_addressing=addresses,
    )
    mesh = mint_canonical_mesh_v1(
        candidate, static_qualification=static, carrier_evidence=carrier,
        proposal_evidence_refs=(
            receipt["checkpoint_sha256"],
            scene_digest,
            content_sha256(witness),
        ),
    )
    return mesh, static, witness


def measure_bind_reference_static_v1(*,source,bind_xyz,reference_xyz,faces):
    """Separate bind quality from reference appearance diagnostic.

    Reference pose is a generated hypothesis, not necessarily the input pose.
    Never grant source silhouette admission merely because fitted masks match.
    Caller must independently replay the reference coordinates and qualify
    their relation to original source pose before a static mint.
    """
    b=np.asarray(bind_xyz,dtype=np.float64)
    a=np.asarray(reference_xyz,dtype=np.float64)
    f=np.asarray(faces)
    if (b.ndim!=2 or b.shape[-1]!=3 or a.shape!=b.shape
            or not 1<=len(b)<=_MAX_VERTICES
            or f.ndim!=2 or f.shape[-1]!=3 or not 1<=len(f)<=_MAX_FACES
            or not np.issubdtype(f.dtype,np.integer) or np.any(f<0) or np.any(f>=len(b))
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise RuntimeError("RSS_VNEXT_V8_BIND_REFERENCE_STATIC_DOMAIN")
    bind_quality=_quality_metrics(b,f)
    reference_quality=_quality_metrics(a,f)
    if bind_quality["passed"] and reference_quality["passed"]:
        matched,views=_measure_source_views(source,a,f)
    else:
        matched,views=False,[]
    # JSON evidence must never contain a nonfinite number.
    for view in views:
        if not math.isfinite(view.get("silhouette_edge_p95_px",0.)):
            view["silhouette_edge_p95_px"]=None
    report=dict(schema="RealSaS.RSSvNext.BindReferenceStaticDiagnostic.v1",
        source_binding_sha256=source.source_binding_sha256,
        bind_xyz_sha256=content_sha256(b.tolist()),
        reference_xyz_sha256=content_sha256(a.tolist()),
        oriented_faces_sha256=content_sha256(f.tolist()),
        bind_quality=bind_quality,reference_quality=reference_quality,
        reference_fitted_alpha_match=bool(matched),view_results=views,
        original_pose_matches_reference_qualified=False,
        original_camera_calibrated=False,source_static_silhouette_qualified=False,
        hidden_geometry_qualified=False,static_mesh_admission=False)
    report["diagnostic_sha256"]=content_sha256(report)
    return report




@dataclass(frozen=True)
class SingleObservationStaticPolicyV1:
    """Explicit release-owned provisional one-alpha static admission policy.

    Orthographic yaw hypotheses only. No pitch/perspective calibration,
    generated matte, depth, RGB ownership or source-native rig authority.
    """
    yaw_degrees: tuple[int, ...]
    max_view_side: int
    max_total_face_raster_visits: int
    schema: str = "RealSaS.RSSvNext.SingleObservationStaticPolicy.v1"

    def validate(self):
        if (self.schema!="RealSaS.RSSvNext.SingleObservationStaticPolicy.v1"
                or type(self.yaw_degrees) is not tuple
                or not 1<=len(self.yaw_degrees)<=16
                or any(type(x) is not int or not 0<=x<360 for x in self.yaw_degrees)
                or len(set(self.yaw_degrees))!=len(self.yaw_degrees)
                or not {0,180}.issubset(self.yaw_degrees)
                or type(self.max_view_side) is not int or not 64<=self.max_view_side<=384
                or type(self.max_total_face_raster_visits) is not int
                or not 1<=self.max_total_face_raster_visits<=48_000_000):
            raise ValueError("RSS_VNEXT_SINGLE_STATIC_POLICY_DOMAIN")

    def binding_fields(self):
        self.validate()
        return dict(**asdict(self),thresholds=dict(_THRESHOLDS),
            alpha_threshold=128,component_min_foreground_fraction=.005,
            bind_minimum_angle_deg=7.5,bind_maximum_aspect=16.,
            bind_shape_threshold_scope="ADVISORY_NOT_STATIC_ADDRESS_REJECTION",
            bind_carrier_policy="FINITE_NONDEGENERATE_INDEXED_CARRIER_V1",
            bind_minimum_double_area_exclusive=1e-10,
            indexed_topology_policy="RAW_INDEXED_CORNER_FANS_STATIC_CARRIER_V1",
            scope="PROVISIONAL_ONE_ORIGINAL_ALPHA_WITH_FITTED_CAMERA_HYPOTHESIS")


def _single_original_alpha(source,policy):
    from PIL import ImageOps
    from compiler.realsas_compiler_core.rss_vnext_uncalibrated_upload_v1 import RSSvNextUncalibratedSingleImageSourceV1
    if type(source) is not RSSvNextUncalibratedSingleImageSourceV1:
        raise ValueError("RSS_VNEXT_SINGLE_STATIC_SOURCE_TYPE")
    manifest=source.manifest()
    if not manifest["source_image"]["source_alpha_present"]:
        return None,"SOURCE_HAS_NO_OBSERVED_ALPHA"
    with Image.open(io.BytesIO(source.original_file)) as image:
        rgba=ImageOps.exif_transpose(image).convert("RGBA")
        width,height=rgba.size
        factor=min(1.,policy.max_view_side/max(width,height))
        size=(max(16,round(width*factor)),max(16,round(height*factor)))
        if size!=rgba.size:
            rgba=rgba.resize(size,resample=Image.Resampling.NEAREST)
        mask=np.asarray(rgba.getchannel("A"),dtype=np.uint8)>=128
    count=int(mask.sum())
    if count<20 or count>mask.size*.95:
        return None,"SOURCE_ALPHA_IS_EMPTY_OR_FULL_FRAME"
    return mask,None


def single_observation_input_preflight_v1(*,source,policy):
    """Exact original eligibility only; no segmentation or geometry proof."""
    if type(policy) is not SingleObservationStaticPolicyV1:
        raise ValueError("RSS_VNEXT_SINGLE_STATIC_POLICY_REQUIRED")
    policy.validate()
    mask,blocker=_single_original_alpha(source,policy)
    result=dict(schema="RealSaS.RSSvNext.SingleObservationInputPreflight.v1",
        source_binding_sha256=source.source_binding_sha256,
        original_bytes_sha256=sha256(source.original_file).hexdigest(),
        policy_sha256=content_sha256(policy.binding_fields()),
        scope="MEANINGFUL_ORIGINAL_ALPHA_REQUIRED",
        original_alpha_eligible=blocker is None,blocker=blocker,
        generated_alpha_used=False,foreground_extracted=False,
        camera_calibrated=False,mesh_admission=False,product_admission=False)
    if mask is not None:
        result.update(raster_resolution=[mask.shape[1],mask.shape[0]],
            original_foreground_pixels=int(mask.sum()),
            original_mask_sha256=sha256(mask.astype(np.uint8).tobytes(order="C")).hexdigest())
    return dict(result,preflight_sha256=content_sha256(result))


def measure_single_observation_alpha_v1(*,source,observation_xyz,faces,policy):
    """Render the posed hypothesis against ONE immutable original alpha."""
    if type(policy) is not SingleObservationStaticPolicyV1:
        raise ValueError("RSS_VNEXT_SINGLE_STATIC_POLICY_REQUIRED")
    policy.validate()
    xyz=np.asarray(observation_xyz,dtype=np.float64);f=np.asarray(faces)
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or len(xyz)<3 or not np.isfinite(xyz).all()
            or f.ndim!=2 or f.shape[1]!=3 or not len(f)
            or not np.issubdtype(f.dtype,np.integer) or np.any(f<0) or np.any(f>=len(xyz))):
        raise ValueError("RSS_VNEXT_SINGLE_STATIC_OBSERVATION_DOMAIN")
    mask,blocker=_single_original_alpha(source,policy)
    result=dict(schema="RealSaS.RSSvNext.SingleObservationAlphaCourt.v1",
        source_binding_sha256=source.source_binding_sha256,
        original_bytes_sha256=sha256(source.original_file).hexdigest(),
        policy_sha256=content_sha256(policy.binding_fields()),original_observation_count=1,
        source_camera_calibrated=False,source_depth_observed=False,
        source_rgb_surface_ownership_qualified=False,hidden_geometry_qualified=False,
        accepted=False,selected_hypothesis=None,hypotheses=[])
    if blocker:
        return dict(result,blocker=blocker)
    height,width=mask.shape
    foreground=mask.astype(np.uint8).tobytes(order="C")
    result.update(raster_resolution=[width,height],raster_source_alpha_sha256=sha256(foreground).hexdigest())
    yaws=((0,) if source.view_claim=="FRONT" else (180,) if source.view_claim=="BACK" else policy.yaw_degrees)
    visits=0
    for yaw in yaws:
        angle=math.radians(yaw)
        # Y-up anatomical reference/observation coordinates. Rotate only
        # about the vertical axis; fitted translation/scale are hypotheses.
        rotated=xyz.copy()
        rotated[:,0]=math.cos(angle)*xyz[:,0]+math.sin(angle)*xyz[:,2]
        try:
            points,camera=_project_fitted(rotated,mask,0)
        except RuntimeError as exc:
            result["hypotheses"].append(dict(yaw_degrees=yaw,accepted=False,blocker=str(exc)))
            continue
        camera.update(view_claim=source.view_claim,yaw_degrees=yaw,
            camera_authority="FITTED_SINGLE_OBSERVATION_ORTHOGRAPHIC_HYPOTHESIS")
        p=points[f]
        spans=np.ptp(p,axis=1)
        # Cap in float before integer conversion; total work across search,
        # not a fresh budget for each candidate.
        boxes=np.minimum(np.ceil(spans+2),np.array([width,height]))
        visits+=int(np.prod(boxes,axis=1).sum())
        if visits>policy.max_total_face_raster_visits:
            return dict(result,blocker="SINGLE_OBSERVATION_RASTER_RESOURCE_LIMIT",
                total_face_raster_visits=visits)
        triangles=[tuple(tuple(float(x) for x in xy) for xy in tri) for tri in p]
        rendered=rasterize_triangles_half_integer_top_left(triangles,width=width,height=height)
        stats=coverage_metrics(foreground,rendered,width=width,height=height)
        components=source_connected_component_recall_metrics(foreground,rendered,width=width,height=height,
            minimum_foreground_fraction=.005)
        raster=np.frombuffer(rendered,dtype=np.uint8).reshape(height,width).astype(bool)
        edge=None
        if raster.any():
            _,value,_=silhouette_distance_metrics(mask,raster)
            if math.isfinite(value): edge=float(value)
        accepted=(edge is not None and edge<=_THRESHOLDS["max_edge_p95"]
            and stats["recall"]>=_THRESHOLDS["min_recall"]
            and stats["precision"]>=_THRESHOLDS["min_precision"]
            and stats["largest_coherent_hole_fraction"]<=_THRESHOLDS["max_hole"]
            and stats["interior_uncovered_fraction"]<=_THRESHOLDS["max_interior_uncovered"]
            and components["eligible_component_count"]>0
            and components["minimum_eligible_component_recall"]>=_THRESHOLDS["min_component_recall"])
        result["hypotheses"].append(dict(yaw_degrees=yaw,accepted=bool(accepted),camera_hypothesis=camera,
            predicted_raster_sha256=sha256(rendered).hexdigest(),measured=stats,
            component_recall=components,silhouette_edge_p95_px=edge))
    passing=[r for r in result["hypotheses"] if r["accepted"]]
    if passing:
        # Deterministic best passing overlap. No pose or camera uniqueness.
        selected=max(passing,key=lambda r:(r["measured"]["recall"]+r["measured"]["precision"],
            -r["silhouette_edge_p95_px"],-r["yaw_degrees"]))
        result.update(accepted=True,selected_hypothesis=selected)
    else:
        result["blocker"]="SINGLE_OBSERVATION_ALPHA_FIT_HOLD"
    result["total_face_raster_visits"]=visits
    return result


def admit_final_record_single_observation_mesh_v1(*,source,arrays,receipt,scene_digest,
        binding,budget,axis_config,source_rgba_sha256,mira_decoder,policy):
    """Actual Mesh-owned replay + static qualification + existing canonical mint.

    Only bind vertices are minted. The observation hypothesis is independently
    LBS-replayed and compared with original alpha. No source geometry claim.
    No coordinate weld, remesh, skin averaging or new model architecture.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from .rss_vnext_final_record_archive_v1 import replay_final_record_archive_v1
    if (receipt.get("source_binding_sha256")!=source.source_binding_sha256
            or receipt.get("scene_content_sha256")!=scene_digest
            or receipt.get("checkpoint_sha256")!=binding.checkpoint_sha256
            or receipt.get("original_rgba_sha256")!=source_rgba_sha256):
        raise ValueError("FINAL_RECORD_STATIC_PARENT_DRIFT")
    report,t=replay_final_record_archive_v1(arrays,receipt["archive"],binding=binding,budget=budget,
        axis_config=axis_config,source_rgba_sha256=source_rgba_sha256,
        expected_archive_sha256=receipt["archive_sha256"],mira_decoder=mira_decoder,return_tensors=True)
    if report.get("fsq_independently_redecoded") is not True:
        raise ValueError("FINAL_RECORD_INDEPENDENT_MIRA_REPLAY_REQUIRED")
    witness=dict(schema="RealSaS.RSSvNext.SingleObservationBindStaticAdmission.v1",
        source_binding_sha256=source.source_binding_sha256,scene_content_sha256=scene_digest,
        unified_checkpoint_sha256=binding.checkpoint_sha256,archive_sha256=receipt["archive_sha256"],
        replay=report,static_mesh_admission=False,source_static_silhouette_qualified=False,
        original_camera_calibrated=False,hidden_geometry_qualified=False,source_3d_depth_observed=False,
        source_rgb_surface_ownership_qualified=False,product_revision_minted=False)
    if policy is None:
        return None,None,dict(witness,blocker="SINGLE_OBSERVATION_STATIC_POLICY_NOT_AUTHORIZED")
    if type(policy) is not SingleObservationStaticPolicyV1:
        raise ValueError("RSS_VNEXT_SINGLE_STATIC_POLICY_REQUIRED")
    policy.validate()
    if "original_input_preflight" in receipt and receipt["original_input_preflight"]!=single_observation_input_preflight_v1(source=source,policy=policy):
        raise ValueError("FINAL_RECORD_ORIGINAL_PREFLIGHT_DRIFT")
    b=t["bind_xyz"].double().numpy();f=t["faces"].numpy()
    observation=t["observation_xyz"].double().numpy()
    quality=measure_v8_indexed_bind_quality_v1(b,f)
    witness.update(bind_quality=quality,policy_sha256=content_sha256(policy.binding_fields()),
        bind_xyz_sha256=receipt["archive"]["tensors"]["bind_xyz"]["sha256"],
        observation_xyz_sha256=receipt["archive"]["tensors"]["observation_xyz"]["sha256"],
        oriented_faces_sha256=receipt["archive"]["tensors"]["faces"]["sha256"])
    from compiler.realsas_compiler_core.canonical_component_surface_topology_v1 import (
        measure_indexed_carrier_corner_topology_v1,qualify_canonical_indexed_carrier_topology_v1,
    )
    indexed=measure_indexed_carrier_corner_topology_v1(f.tolist(),len(b))
    fans=indexed["summary"]
    if fans!=report["corner_fans"]:
        raise ValueError("FINAL_RECORD_INDEPENDENT_CORNER_FAN_DRIFT")
    witness["indexed_carrier_corner_topology"]=indexed
    if any(fans[k] for k in ("isolated_vertex_count","ambiguous_edge_count",
                            "duplicate_unordered_face_count")) or indexed["noncycle_boundary_fan_count"]:
        return None,None,dict(witness,blocker="FINAL_RECORD_CANONICAL_INDEXED_TOPOLOGY_HOLD")
    if not quality["passed"]:
        return None,None,dict(witness,blocker="FINAL_RECORD_BIND_STATIC_QUALITY_HOLD")
    obs=measure_single_observation_alpha_v1(source=source,observation_xyz=observation,faces=f,policy=policy)
    witness["observation_alpha_court"]=obs
    if not obs["accepted"]:
        return None,None,dict(witness,blocker=obs["blocker"])
    # Connectivity by exact native indices. Coincident positions retain
    # distinct IDs, including separated material components.
    a=f.reshape(-1);z=np.roll(f,-1,axis=1).reshape(-1)
    _,components=connected_components(coo_matrix((np.ones(len(a),dtype=np.uint8),(a,z)),
        shape=(len(b),len(b))).tocsr(),directed=False,return_labels=True)
    candidate,_,_,_=_candidate_from_tessa(xyz=b,faces=f,component_ids=components,
        receipt=receipt,scene_digest=scene_digest,bind_reference_v8=True)
    witness.update(source_static_silhouette_qualified=True,static_mesh_admission=True,
        qualification_scope="ONE_ORIGINAL_ALPHA_POSED_LBS_FITTED_CAMERA_NOT_3D_TRUTH",
        candidate_mesh_binding_hash=candidate.candidate_lineage_hash)
    addresses=build_surface_addressing(candidate)
    static=StaticCanonicalMeshQualificationIR(candidate_mesh_binding_hash=candidate.candidate_lineage_hash,
        surface_addressing_binding_hash=addresses.addressing_hash,appearance_domain_binding_hash="",
        geometry_gate_binding_hash=content_sha256(witness),partition_binding_hash=candidate.partition_binding_hash,
        qualification_report=dict(status="PASS_STATIC_CANONICAL_CARRIER",static_quality_policy_passed=True,
            source_fidelity_qualification_passed=True,source_fidelity_scope=witness["qualification_scope"],
            indexed_bind_carrier_validated=True,bind_shape_quality_policy_passed=quality["shape_quality"]["passed"],
            physical_mesh_quality_qualified=False,
            source_3d_geometry_qualified=False,source_original_camera_qualified=False,
            source_rgb_surface_ownership_qualified=False,source_hidden_surface_truth_claimed=False,
            demo_geometry_lineage=False),
        qualification_hash="",metadata=dict(source_geometry_unobserved=True,
            one_original_source_silhouette_recomputed=True,camera_hypotheses_not_calibrated=True,
            bind_vertices_not_observation_vertices=True))
    static=replace(static,qualification_hash=static_mesh_qualification_hash(static))
    carrier=build_mechanical_carrier_evidence_v1(candidate,static_qualification=static,surface_addressing=addresses)
    mesh=mint_canonical_mesh_v1(candidate,static_qualification=static,carrier_evidence=carrier,
        proposal_evidence_refs=(binding.checkpoint_sha256,scene_digest,content_sha256(witness)))
    if qualify_canonical_indexed_carrier_topology_v1(mesh)!=indexed:
        raise ValueError("FINAL_RECORD_CANONICAL_CORNER_ADDRESS_DRIFT")
    return mesh,static,witness

__all__ = ["admit_raw_two_view_mesh_v1","measure_bind_reference_static_v1",
    "SingleObservationStaticPolicyV1","measure_single_observation_alpha_v1",
    "admit_final_record_single_observation_mesh_v1"]
