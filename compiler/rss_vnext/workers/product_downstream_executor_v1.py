from __future__ import annotations

"""CAS-native downstream product consumers.

All model releases registered on the upstream Attempt remain visible in the\nPlatform execution envelope; these downstream workers neither load an extra\ncheckpoint nor treat inherited model release refs as a request for inference.\n\nThese are executable MODULE boundaries, not a substitute for RSS.vNext source
qualification. All inputs are typed, content-addressed, and independently
reopened; a successful compilation of a graphics/motion *candidate* cannot
authorize ProductRevision. Proof deliberately abstains until the source,
runtime, pose/appearance and edit-consequence gates are implemented.
"""

from dataclasses import asdict, replace
from hashlib import sha256
import json
from typing import Any, Callable, Mapping


GRAPHICS_CONTRACT = "RealSaS.ProductGraphicsCompile.v1"
MOTION_CONTRACT = "RealSaS.ProductMotionCompile.v2"
PROOF_CONTRACT = "RealSaS.ProductProofCompile.v1"


def _require(request: dict, expected_id: str, contract: str) -> None:
    meta = request.get("capability_metadata")
    if (
        type(request) is not dict
        or request.get("kind") != "MODULE"
        or request.get("capability_id") != expected_id
        or type(meta) is not dict
        or meta.get("executor_contract") != contract
        or meta.get("required_models", []) != []
    ):
        raise RuntimeError("PRODUCT_DOWNSTREAM_CONTRACT_OR_MODEL_DRIFT:" + expected_id)


def _read(
    request: dict, read_object: Callable, kind: str, version: str,
) -> dict[str, Any]:
    refs = [
        row for row in request.get("input_artifacts") or ()
        if type(row) is dict and row.get("artifact_type") == kind
        and row.get("schema_version") == version
    ]
    if len(refs) != 1:
        raise RuntimeError("PRODUCT_DOWNSTREAM_INPUT_CARDINALITY:" + kind)
    ref = refs[0]
    raw = read_object(ref)
    if (
        type(raw) is not bytes or type(ref.get("size_bytes")) is not int
        or len(raw) != ref["size_bytes"]
        or sha256(raw).hexdigest() != ref.get("content_sha256")
    ):
        raise RuntimeError("PRODUCT_DOWNSTREAM_INPUT_CAS_DRIFT:" + kind)
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("PRODUCT_DOWNSTREAM_INPUT_JSON_INVALID:" + kind) from exc
    if type(value) is not dict:
        raise RuntimeError("PRODUCT_DOWNSTREAM_INPUT_OBJECT_REQUIRED:" + kind)
    return value


def _seal(
    value: Mapping[str, Any] | object, *, role: str, kind: str,
    version: str, put_bytes: Callable,
) -> dict[str, Any]:
    payload = value.to_dict() if hasattr(value, "to_dict") else value
    raw = (json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    ref = put_bytes(raw)
    if (
        type(ref) is not dict or ref.get("content_sha256") != sha256(raw).hexdigest()
        or ref.get("size_bytes") != len(raw)
        or type(ref.get("storage_key")) is not str
    ):
        raise RuntimeError("PRODUCT_DOWNSTREAM_OUTPUT_CAS_DRIFT:" + kind)
    return {
        "role":role, "artifact_type":kind, "schema_version":version,
        "storage_key":ref["storage_key"],
        "content_sha256":ref["content_sha256"],
        "size_bytes":ref["size_bytes"],
        "authority_class":"COMPILER_CANDIDATE_NOT_PRODUCT_REVISION",
    }


def _canonical_parents(request, read_object):
    from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import canonical_mesh_from_dict_v1
    from compiler.realsas_compiler_core.canonical_rig_ir_v2 import canonical_rig_from_dict_v2
    from compiler.realsas_compiler_core.canonical_skin_ir_v2 import canonical_skin_from_dict_v2
    from compiler.realsas_compiler_core.canonical_mechanics_ir_v1 import canonical_mechanics_from_dict_v1

    mesh = canonical_mesh_from_dict_v1(
        _read(request,read_object,"RealSaS.CanonicalMeshIR","v1"))
    rig = canonical_rig_from_dict_v2(
        _read(request,read_object,"RealSaS.CanonicalRigIR","v2"))
    skin = canonical_skin_from_dict_v2(
        _read(request,read_object,"RealSaS.CanonicalSkinIR","v2"))
    mechanics = canonical_mechanics_from_dict_v1(
        _read(request,read_object,"RealSaS.CanonicalMechanicsIR","v1"))
    if (
        rig.mesh_lineage_hash != mesh.mesh_lineage_hash
        or skin.mesh_lineage_hash != mesh.mesh_lineage_hash
        or skin.deform_structure_hash != rig.deform_structure_hash
        or mechanics.mesh_lineage_hash != mesh.mesh_lineage_hash
        or mechanics.rig_lineage_hash != rig.rig_lineage_hash
        or mechanics.skin_lineage_hash != skin.skin_lineage_hash
    ):
        raise RuntimeError("PRODUCT_DOWNSTREAM_CANONICAL_PARENT_DRIFT")
    return mesh,rig,skin,mechanics


def _read_graphics_mechanics_intervention_v1(request, read_object, mesh, rig, skin, mechanics):
    """Strict ancestor CAS court, never a source-contact or secondary-motion pass."""
    refs = [
        row for row in request.get("input_artifacts") or ()
        if type(row) is dict and row.get("artifact_type") == "RealSaS.MechanicsInterventionCourt"
        and row.get("schema_version") == "v1"
    ]
    requirement = (request.get("capability_metadata") or {}).get(
        "mechanics_intervention_required", False,
    )
    if type(requirement) is not bool or len(refs) > 1:
        raise RuntimeError("PRODUCT_GRAPHICS_MECHANICS_INTERVENTION_CARDINALITY")
    if not refs:
        if requirement:
            raise RuntimeError("PRODUCT_GRAPHICS_MECHANICS_INTERVENTION_REQUIRED")
        return None
    from compiler.realsas_compiler_core.hashing import content_sha256

    receipt = _read(
        request, read_object, "RealSaS.MechanicsInterventionCourt", "v1",
    )
    unsealed = dict(receipt)
    claimed_hash = unsealed.pop("court_hash", None)
    if (
        receipt.get("schema") != "RealSaS.MechanicsInterventionCourt.v1"
        or receipt.get("status") != "MEASURED_COMPILER_CONTROL_INTERVENTIONS_NOT_SOURCE_BEHAVIOR"
        or claimed_hash != content_sha256(unsealed)
        or receipt.get("canonical_mesh_lineage_hash") != mesh.mesh_lineage_hash
        or receipt.get("canonical_rig_lineage_hash") != rig.rig_lineage_hash
        or receipt.get("canonical_skin_lineage_hash") != skin.skin_lineage_hash
        or receipt.get("canonical_mechanics_lineage_hash") != mechanics.mechanics_lineage_hash
    ):
        raise RuntimeError("PRODUCT_GRAPHICS_MECHANICS_INTERVENTION_PARENT_OR_HASH_DRIFT")
    probes = receipt.get("probes")
    control_ids = [row.canonical_control_id for row in rig.controls]
    if (
        type(probes) is not list or len(probes) != len(control_ids)
        or any(type(row) is not dict or row.get("control_id") != control_ids[i]
               for i, row in enumerate(probes))
        or type(receipt.get("control_count")) is not int
        or receipt["control_count"] != len(control_ids)
        or type(receipt.get("anchor_count")) is not int
        or receipt["anchor_count"] != len(rig.attachment_anchors)
        or type(receipt.get("full_mesh_deformation_probe_count")) is not int
        or not 1 <= receipt["full_mesh_deformation_probe_count"] <= len(control_ids)
        or receipt.get("full_mesh_deformation_complete") is not (
            receipt["full_mesh_deformation_probe_count"] == len(control_ids)
        )
    ):
        raise RuntimeError("PRODUCT_GRAPHICS_MECHANICS_INTERVENTION_CONTROL_OR_SOCKET_COVERAGE")
    for claim in (
        "source_attachment_contact_qualified", "learned_secondary_motion_qualified",
        "collision_qualified", "source_pose_quality_qualified",
        "edit_consequence_qualified", "product_revision_minted",
    ):
        if receipt.get(claim) is not False:
            raise RuntimeError("PRODUCT_GRAPHICS_MECHANICS_INTERVENTION_FALSE_AUTHORITY:" + claim)
    return receipt


def _raw_source_rgb_candidate_from_cas_v1(
    request: dict, read_object: Callable, mesh,
) -> tuple[bytes, dict[str, Any]]:
    """Read original upload CAS and derive an explicitly unqualified
    image-plane color/face correspondence, not a rendered UV texture."""
    from compiler.realsas_compiler_core.rss_vnext_uncalibrated_upload_v1 import (
        decode_uncalibrated_two_image_source_v1,
    )
    from compiler.realsas_compiler_services.platform_worker.rss_vnext_cas_parent_v1 import (
        read_rss_vnext_parent_cas_v1,
    )
    from compiler.rss_vnext.workers.rss_vnext_source_rgb_projection_candidate_v1 import (
        build_raw_source_rgb_image_plane_candidates_v1,
    )
    source_type = "RealSaS.RSSvNextUncalibratedTwoImageSource"
    refs = [
        row for row in request.get("input_artifacts") or ()
        if type(row) is dict and row.get("artifact_type") == source_type
    ]
    if (
        len(refs) not in (1, 2)
        or any(ref.get("schema_version") != "v1" for ref in refs)
        or any(
            (r.get("content_sha256"), r.get("size_bytes"), r.get("storage_key"))
            != (refs[0].get("content_sha256"), refs[0].get("size_bytes"),
                refs[0].get("storage_key"))
            for r in refs[1:]
        )
    ):
        raise RuntimeError("PRODUCT_GRAPHICS_ORIGINAL_RGB_CAS_SOURCE_CARDINALITY")
    source = decode_uncalibrated_two_image_source_v1(
        read_rss_vnext_parent_cas_v1(
            refs[0], read_object, limit=70 * 1024 * 1024,
        )
    )
    return build_raw_source_rgb_image_plane_candidates_v1(source=source, mesh=mesh)


def _raw_same_h_graphics_vertex_logits_v1(
    request: dict, read_object: Callable, mesh,
):
    """Read exact Shape CAS vertex graphics field, never run a second model."""
    import numpy as np
    from compiler.realsas_compiler_services.platform_worker.rss_vnext_cas_parent_v1 import (
        read_rss_vnext_parent_cas_v1,
    )
    from compiler.rss_vnext.workers.rss_vnext_mesh_executor_v3 import (
        RAW_SCENE, RAW_RECEIPT, SCENE_REQUIRED, MESH_KEYS, AXIS_MIRA_KEYS,
        RAW_GRAPHICS_KEYS, SURFACE_EXTRA_KEYS, _archive,
    )
    refs = request.get("input_artifacts") or ()
    scenes = [
        row for row in refs if type(row) is dict
        and row.get("artifact_type") == RAW_SCENE
    ]
    receipts = [
        row for row in refs if type(row) is dict
        and row.get("artifact_type") == RAW_RECEIPT
    ]
    if (
        len(scenes) != 1 or len(receipts) != 1
        or scenes[0].get("schema_version") != "v1"
        or receipts[0].get("schema_version") != "v1"
    ):
        raise RuntimeError("SOURCE_RGB_NEURAL_GRAPHICS_CAS_CARDINALITY")
    scene_ref = scenes[0]
    receipt_blob = read_rss_vnext_parent_cas_v1(
        receipts[0], read_object, limit=2 * 1024 * 1024,
    )
    try:
        receipt = json.loads(receipt_blob)
    except (UnicodeError, ValueError) as exc:
        raise RuntimeError("SOURCE_RGB_NEURAL_GRAPHICS_RECEIPT_INVALID") from exc
    if (
        type(receipt) is not dict
        or receipt.get("scene_content_sha256") != scene_ref["content_sha256"]
        or receipt.get("original_camera_calibrated") is not False
        or receipt.get("product_revision_minted") is not False
    ):
        raise RuntimeError("SOURCE_RGB_NEURAL_GRAPHICS_SCENE_RECEIPT_DRIFT")
    scene = _archive(
        read_rss_vnext_parent_cas_v1(
            scene_ref, read_object, limit=256 * 1024 * 1024,
        ),
        required=SCENE_REQUIRED | {"tessa_candidate_graphics_logits"},
        allowed=SCENE_REQUIRED | MESH_KEYS | AXIS_MIRA_KEYS | RAW_GRAPHICS_KEYS | SURFACE_EXTRA_KEYS,
    )
    field = scene["tessa_candidate_graphics_logits"]
    roles = scene["tessa_candidate_presentation_role_logits"]
    role_schema = receipt.get("tessa_mesh_candidate_role_schema_id")
    id_index = {
        row.canonical_mesh_vertex_id: i
        for i, row in enumerate(mesh.vertices)
    }
    canonical_faces = np.asarray([
        [id_index[vertex_id] for vertex_id in face]
        for face in mesh.faces
    ], dtype=np.int64)
    if (
        field.ndim != 3 or field.shape[0] != 1
        or field.shape[1] != len(mesh.vertices)
        or field.shape[2] != 5
        or not np.isfinite(field).all()
        or roles.ndim != 3
        or roles.shape[:2] != (1, len(mesh.vertices))
        or not 2 <= roles.shape[2] <= 16
        or not np.isfinite(roles).all()
        or type(role_schema) is not str or not role_schema
        or any(
            row.source_candidate_vertex_id != f"RSSV:{i:08d}"
            for i, row in enumerate(mesh.vertices)
        )
        or not np.array_equal(scene["tessa_candidate_faces"], canonical_faces)
    ):
        raise RuntimeError("SOURCE_RGB_NEURAL_GRAPHICS_VERTEX_ADDRESS_DRIFT")
    appearance={}
    lattice=scene.get("tessa_candidate_surface_appearance_logits")
    declaration=receipt.get("surface_appearance_lattice")
    if lattice is not None or declaration is not None:
        from models.rss_vnext.surface_appearance_lattice_v1 import (
            POLICY, MATERIAL_POLICY, lattice_subdivision_v1,
        )
        expected_policy=MATERIAL_POLICY if receipt.get("topology_candidate_abi")=="EXPLICIT_MATERIAL_MESH_V1" else POLICY
        n=lattice_subdivision_v1(len(canonical_faces))
        samples=(n+1)*(n+2)//2
        if (lattice is None or type(declaration) is not dict
            or declaration.get("policy")!=expected_policy
            or declaration.get("subdivision")!=n
            or declaration.get("source_authority") is not False
            or declaration.get("query_count")!=len(canonical_faces)*samples
            or lattice.shape!=(len(canonical_faces),samples,5)
            or lattice.dtype!=np.float32
            or declaration.get("logits_sha256")!=sha256(lattice.tobytes(order="C")).hexdigest()
            or not np.array_equal(scene["tessa_candidate_rest_vertices"][0],
                                  np.asarray([v.P for v in mesh.vertices],dtype=np.float32))):
            raise RuntimeError("SOURCE_RGB_SURFACE_APPEARANCE_ADDRESS_DRIFT")
        appearance={"surface_appearance_logits":lattice,
                    "surface_appearance_subdivision":n,
                    "surface_appearance_policy":expected_policy}
    material=scene.get("tessa_candidate_material_opacity_logits")
    material_info=receipt.get("surface_material_opacity_lattice")
    if material is not None or material_info is not None:
        if (not appearance or material is None or type(material_info) is not dict
            or material.shape!=lattice.shape[:2] or material.dtype!=np.float32
            or material_info.get("policy")!=("MATERIAL_ADDRESSED_SURFACE_OPACITY_V1"
                if receipt.get("topology_candidate_abi")=="EXPLICIT_MATERIAL_MESH_V1"
                else "SAME_H_SURFACE_MATERIAL_OPACITY_PREVIEW_V1")
            or material_info.get("subdivision")!=n
            or material_info.get("source_authority") is not False
            or material_info.get("logits_sha256")!=sha256(material.tobytes(order="C")).hexdigest()):
            raise RuntimeError("SOURCE_RGB_SURFACE_MATERIAL_ADDRESS_DRIFT")
        appearance["surface_material_opacity_logits"]=material
    return (
        field[0].copy(), roles[0].copy(), role_schema,
        scene_ref["content_sha256"], appearance,
    )


def _raw_stage_b_generated_rgb_from_cas_v1(
    request: dict, read_object: Callable, *, require: bool = False,
):
    """Consume the exact Shape v4 generated-image CAS, never six source views.

    Source/scene/receipt hashes must join. The optional absence is kept only
    for older explicit calibrated/test routes; an actual Shape v4 raw carrier
    with a published generated-views receipt MUST have its corresponding CAS.
    """
    from compiler.realsas_compiler_services.platform_worker.rss_vnext_cas_parent_v1 import (
        read_rss_vnext_parent_cas_v1,
    )
    from compiler.rss_vnext.workers.rss_vnext_mesh_executor_v3 import (
        RAW_VIEWS, RAW_RECEIPT, VIEWS_REQUIRED, _archive,
        _validate_generated_views,
    )
    rows=request.get("input_artifacts") or ()
    view_refs=[r for r in rows if type(r) is dict
               and r.get("artifact_type")==RAW_VIEWS]
    receipt_refs=[r for r in rows if type(r) is dict
                  and r.get("artifact_type")==RAW_RECEIPT]
    if not view_refs and not require:
        return None
    if (
        len(view_refs)!=1 or len(receipt_refs)!=1
        or view_refs[0].get("schema_version")!="v1"
        or receipt_refs[0].get("schema_version")!="v1"
    ):
        raise RuntimeError("PRODUCT_GRAPHICS_GENERATED_VIEW_CAS_CARDINALITY")
    try:
        receipt=json.loads(read_rss_vnext_parent_cas_v1(
            receipt_refs[0],read_object,limit=2*1024*1024,
        ))
    except (UnicodeError,ValueError,KeyError,TypeError) as exc:
        raise RuntimeError("PRODUCT_GRAPHICS_GENERATED_RECEIPT_INVALID") from exc
    if (
        type(receipt) is not dict
        or receipt.get("generated_views_content_sha256")!=view_refs[0].get("content_sha256")
        or receipt.get("generated_view_count")!=6
        or receipt.get("original_camera_calibrated") is not False
        or receipt.get("generated_views_as_original_source") is not False
        or receipt.get("product_revision_minted") is not False
        or type(receipt.get("source_binding_sha256")) is not str
        or len(receipt["source_binding_sha256"])!=64
    ):
        raise RuntimeError("PRODUCT_GRAPHICS_GENERATED_SOURCE_RECEIPT_DRIFT")
    views=_archive(
        read_rss_vnext_parent_cas_v1(
            view_refs[0], read_object, limit=256*1024*1024,
        ), required=VIEWS_REQUIRED,allowed=VIEWS_REQUIRED,
    )
    _validate_generated_views(views)
    return {
        "generated_view_rgba":views["generated_rgba"],
        "generated_virtual_cameras":views["generated_virtual_cameras"],
        "generated_views_content_sha256":view_refs[0]["content_sha256"],
        "generated_source_binding_sha256":receipt["source_binding_sha256"],
    }


def _seal_binary_candidate_v1(
    body: bytes, *, role: str, kind: str, put_bytes: Callable,
) -> dict[str, Any]:
    from compiler.rss_vnext.workers.rss_vnext_source_rgb_projection_candidate_v1 import (
        MAX_ARTIFACT_BYTES as MAX_RGB_CAS,
    )
    from compiler.rss_vnext.workers.rss_vnext_uv_texture_atlas_v1 import (
        MAX_ARTIFACT_BYTES as MAX_UV_CAS,
    )
    from compiler.rss_vnext.workers.rss_vnext_native_preview_package_v1 import (
        _MAX_PREVIEW_BYTES,
    )
    budget = (
        _MAX_PREVIEW_BYTES if kind == "RealSaS.RSSvNextNativeInteractivePuppetPreview"
        else MAX_UV_CAS if kind == "RealSaS.RSSvNextMeshUVTextureAtlasCandidate"
        else MAX_RGB_CAS
    )
    if not body or len(body) > budget:
        raise RuntimeError("PRODUCT_GRAPHICS_SOURCE_RGB_CAS_BUDGET")
    ref = put_bytes(body)
    if (
        type(ref) is not dict
        or ref.get("content_sha256") != sha256(body).hexdigest()
        or ref.get("size_bytes") != len(body)
        or type(ref.get("storage_key")) is not str
    ):
        raise RuntimeError("PRODUCT_GRAPHICS_SOURCE_RGB_CAS_WRITE_DRIFT")
    return {
        "role": role, "artifact_type": kind, "schema_version": "v1",
        "storage_key": ref["storage_key"],
        "content_sha256": ref["content_sha256"],
        "size_bytes": ref["size_bytes"],
        "authority_class": "COMPILER_CANDIDATE_NOT_PRODUCT_REVISION",
    }


def _read_dynamic_integrity_proof_v1(
    request: dict, read_object: Callable, mesh, rig, skin, mechanics,
):
    """Proof independently reruns moving LBS/collision from CAS parents.

    A rehashed JSON receipt alone is not collision evidence. Bad/missing
    witnesses must not be promoted to PASS by source claims or neural labels.
    """
    rows = [
        row for row in request.get("input_artifacts") or ()
        if type(row) is dict
        and row.get("artifact_type") == "RealSaS.MechanicsDynamicIntegrityCourt"
        and row.get("schema_version") == "v1"
    ]
    if len(rows) > 1:
        raise RuntimeError("PRODUCT_PROOF_DYNAMIC_INTEGRITY_CARDINALITY")
    if not rows:
        return None
    from compiler.realsas_compiler_core.mechanics_dynamic_integrity_court_v1 import (
        validate_mechanics_dynamic_integrity_court_v1,
    )
    receipt = _read(
        request, read_object, "RealSaS.MechanicsDynamicIntegrityCourt", "v1",
    )
    return validate_mechanics_dynamic_integrity_court_v1(
        receipt, mesh=mesh, rig=rig, skin=skin, mechanics=mechanics,
    )


def _replay_raw_source_graphics_proof_v1(
    request: dict, read_object: Callable, *, mesh, rig, skin,
    mechanics, compiled, intervention,
) -> dict[str, Any] | None:
    """Independently replay original alpha + neural typed Graphics at Proof.

    A compiled candidate hash and even a newly rehashed receipt are insufficient:
    replay the two *original uploaded image bytes*, the one-checkpoint Shape
    scene, the TESSA source-alpha Mesh qualification, and anonymous typed
    face graph from CAS. The public product remains FAIL until source RGB,
    moving occlusion, renderer, contact and edit evidence are independently
    qualified; this court only seals the static candidate's actual lineage.
    """
    raw_type = "RealSaS.RSSvNextUncalibratedTwoImageSource"
    receipt_type = "RealSaS.RSSvNextGraphicsNativeCandidateReceipt"
    refs = request.get("input_artifacts") or ()
    raws = [
        r for r in refs if type(r) is dict and r.get("artifact_type") == raw_type
    ]
    supplied = [
        r for r in refs if type(r) is dict
        and r.get("artifact_type") == receipt_type
    ]
    if not raws:
        if any(
            type(row) is dict and row.get("artifact_type")
            == "RealSaS.RSSvNextNativeInteractivePuppetPreview"
            for row in refs
        ):
            raise RuntimeError("PRODUCT_PROOF_ORPHAN_NATIVE_INTERACTIVE_PREVIEW")
        if any(
            type(row) is dict and row.get("artifact_type")
            == "RealSaS.RSSvNextMeshUVTextureAtlasCandidate"
            for row in refs
        ):
            raise RuntimeError("PRODUCT_PROOF_ORPHAN_RAW_UV_TEXTURE_ATLAS")
        if any(
            type(row) is dict and row.get("artifact_type")
            == "RealSaS.RSSvNextSourceRGBImagePlaneCandidates"
            for row in refs
        ):
            raise RuntimeError("PRODUCT_PROOF_ORPHAN_RAW_SOURCE_RGB_CANDIDATE")
        if supplied or compiled.metadata.get("origin") == (
            "RAW_TWO_IMAGE_UNIFIED_H_TYPED_GRAPHICS_CANDIDATES"
        ):
            raise RuntimeError("PRODUCT_PROOF_ORPHAN_RAW_GRAPHICS_RECEIPT")
        return None
    if (
        len(raws) not in (1, 2)
        or len(supplied) != 1
        or supplied[0].get("schema_version") != "v1"
        or any(r.get("schema_version") != "v1" for r in raws)
    ):
        raise RuntimeError("PRODUCT_PROOF_RAW_GRAPHICS_PARENT_CARDINALITY")
    from .rss_vnext_graphics_consumer_v1 import _raw_two_image_graphics_v1
    from compiler.realsas_compiler_core.graphics_v1 import (
        compiled_graphics_hash_v1,
    )
    from compiler.realsas_compiler_core.hashing import content_sha256
    # The caller already reopened all canonical parents and the persisted
    # Graphics/Runtime graph. This is a *second* compiler evaluation from
    # source CAS, never a second ModelRelease/inference invocation.
    replayed_graph, replayed_receipt = _raw_two_image_graphics_v1(
        request, canonical_mesh=mesh, canonical_rig=rig,
        canonical_skin=skin, read_object=read_object,
    )
    if intervention is not None:
        bound = replace(replayed_graph, metadata={
            **replayed_graph.metadata,
            "canonical_mechanics_lineage_hash": mechanics.mechanics_lineage_hash,
            "mechanics_intervention_court_hash": intervention["court_hash"],
            "mechanical_socket_pose_probes_consumed": intervention["control_count"],
            "source_attachment_contact_qualified": False,
            "secondary_motion_qualified": False,
        }, graph_hash="")
        replayed_graph = replace(
            bound, graph_hash=compiled_graphics_hash_v1(bound),
        )
        replayed_receipt = {
            **replayed_receipt,
            "candidate_graph_hash": replayed_graph.graph_hash,
            "mechanics_intervention_court_hash": intervention["court_hash"],
        }
        replayed_receipt.pop("receipt_hash", None)
        replayed_receipt["receipt_hash"] = content_sha256(replayed_receipt)
    if (
        compiled.graph_hash != replayed_graph.graph_hash
        or content_sha256(compiled.to_dict()) != content_sha256(replayed_graph.to_dict())
    ):
        raise RuntimeError("PRODUCT_PROOF_RAW_GRAPHICS_SOURCE_REPLAY_MISMATCH")
    claimed_receipt = _read(
        request, read_object, receipt_type, "v1",
    )
    if (
        claimed_receipt.get("schema") !=
        "RealSaS.RSSvNext.GraphicsNativeCandidateReceipt.v1"
        or claimed_receipt.get("receipt_hash") != content_sha256({
            key: value for key, value in claimed_receipt.items()
            if key != "receipt_hash"
        })
        or content_sha256(claimed_receipt) != content_sha256(replayed_receipt)
        or claimed_receipt.get("candidate_graph_hash") != compiled.graph_hash
        or claimed_receipt.get("graphics_source_observation_qualified") is not False
        or claimed_receipt.get("source_hidden_surface_qualified") is not False
        or claimed_receipt.get("pose_conditioned_visibility_qualified") is not False
        or claimed_receipt.get("attachment_socket_authority") is not False
        or claimed_receipt.get("product_revision_minted") is not False
    ):
        raise RuntimeError("PRODUCT_PROOF_RAW_GRAPHICS_RECEIPT_REPLAY_MISMATCH")
    from compiler.realsas_compiler_services.platform_worker.rss_vnext_cas_parent_v1 import (
        read_rss_vnext_parent_cas_v1,
    )
    from compiler.rss_vnext.workers.rss_vnext_source_rgb_projection_candidate_v1 import (
        ARTIFACT_TYPE, MAX_ARTIFACT_BYTES,
        decode_raw_source_rgb_image_plane_candidates_v1,
    )
    rgb_refs = [
        row for row in request.get("input_artifacts") or ()
        if type(row) is dict and row.get("artifact_type") == ARTIFACT_TYPE
    ]
    if len(rgb_refs) != 1 or rgb_refs[0].get("schema_version") != "v1":
        raise RuntimeError("PRODUCT_PROOF_RAW_SOURCE_RGB_CAS_CARDINALITY")
    raw_rgb = read_rss_vnext_parent_cas_v1(
        rgb_refs[0], read_object, limit=MAX_ARTIFACT_BYTES,
    )
    _, claimed_rgb_manifest = decode_raw_source_rgb_image_plane_candidates_v1(raw_rgb)
    expected_rgb, expected_rgb_manifest = _raw_source_rgb_candidate_from_cas_v1(
        request, read_object, mesh,
    )
    if (
        raw_rgb != expected_rgb
        or claimed_rgb_manifest != expected_rgb_manifest
        or claimed_rgb_manifest.get("mesh_lineage_hash") != mesh.mesh_lineage_hash
    ):
        raise RuntimeError("PRODUCT_PROOF_RAW_SOURCE_RGB_PIXEL_FACE_REPLAY_MISMATCH")
    from compiler.rss_vnext.workers.rss_vnext_uv_texture_atlas_v1 import (
        ARTIFACT_TYPE as UV_ATLAS_TYPE,
        MAX_ARTIFACT_BYTES as MAX_UV_BYTES,
    )
    from compiler.rss_vnext.workers.rss_vnext_native_uv_transport_v1 import (
        compile_product_uv_candidate_v1, reopen_product_uv_candidate_v1, PAGED_CAS_MAGIC,
    )
    uv_refs = [
        row for row in request.get("input_artifacts") or ()
        if type(row) is dict and row.get("artifact_type") == UV_ATLAS_TYPE
    ]
    if len(uv_refs) != 1 or uv_refs[0].get("schema_version") != "v1":
        raise RuntimeError("PRODUCT_PROOF_RAW_UV_TEXTURE_ATLAS_CARDINALITY")
    uv_bytes = read_rss_vnext_parent_cas_v1(
        uv_refs[0], read_object, limit=MAX_UV_BYTES,
    )
    _, uv_claim = reopen_product_uv_candidate_v1(uv_bytes)
    graphics_logits, role_logits, role_schema, graphics_scene_digest, appearance = (
        _raw_same_h_graphics_vertex_logits_v1(
            request, read_object, mesh,
        )
    )
    generated_stage_b = _raw_stage_b_generated_rgb_from_cas_v1(
        request, read_object, require=True,
    )
    uv_expected, uv_receipt = compile_product_uv_candidate_v1(
        source_rgb_candidates=expected_rgb, mesh=mesh,
        paged=uv_bytes.startswith(PAGED_CAS_MAGIC),
        native_preview_required=True,
        adaptive_flat=uv_claim.get("adaptive_uv_policy")=="FLAT_INFERRED_ONLY_UV_COMPACTION_V1",
        adaptive_detail=uv_claim.get("adaptive_uv_policy")=="DETAIL_RESIDUAL_UV_ALLOCATION_V1",
        graphics_vertex_logits=graphics_logits,
        graphics_scene_content_sha256=graphics_scene_digest,
        presentation_role_vertex_logits=role_logits,
        presentation_role_schema_id=role_schema,
        **appearance, **generated_stage_b,
    )
    if (
        uv_bytes != uv_expected
        or uv_claim != uv_receipt
        or uv_claim["canonical_mesh_lineage_hash"] != mesh.mesh_lineage_hash
        or uv_claim["original_rgb_candidate_sha256"] != sha256(raw_rgb).hexdigest()
    ):
        raise RuntimeError("PRODUCT_PROOF_RAW_UV_TEXTURE_ATLAS_SOURCE_REPLAY_MISMATCH")
    from compiler.realsas_compiler_core.graphics_runtime_v1 import (
        build_runtime_graphics_v1,
    )
    from compiler.rss_vnext.workers.rss_vnext_native_preview_package_v1 import (
        _MAX_PREVIEW_BYTES,
        compile_rss_vnext_native_preview_package_v1,
        select_rss_vnext_native_preview_camera_v1,
        select_rss_vnext_eight_way_virtual_cameras_v1,
    )
    from compiler.realsas_compiler_core.runtime_package_v2 import (
        read_rss_v2_bytes_v1,
    )
    preview_refs = [
        row for row in request.get("input_artifacts") or ()
        if type(row) is dict and row.get("artifact_type") ==
        "RealSaS.RSSvNextNativeInteractivePuppetPreview"
    ]
    if len(preview_refs)!=1 or preview_refs[0].get("schema_version")!="v1":
        raise RuntimeError("PRODUCT_PROOF_NATIVE_PUPPET_PREVIEW_CARDINALITY")
    preview_blob = read_rss_vnext_parent_cas_v1(
        preview_refs[0], read_object, limit=_MAX_PREVIEW_BYTES,
    )
    # This is an untrusted CAS preview. Decode only its requested profile;
    # independently RECOMPILE the complete mesh, controls, cameras, renderer
    # program and archive from source parents. An arbitrary forged profile,
    # camera or modified package still fails byte-for-byte comparison.
    preview_entries = read_rss_v2_bytes_v1(preview_blob)
    if "manifest.txt" not in preview_entries:
        raise RuntimeError("PRODUCT_PROOF_NATIVE_PREVIEW_MANIFEST_REQUIRED")
    preview_manifest = {}
    for line in preview_entries["manifest.txt"].decode("utf-8").splitlines():
        if "=" not in line:
            raise RuntimeError("PRODUCT_PROOF_NATIVE_PREVIEW_MANIFEST_INVALID")
        k, v = line.split("=", 1)
        if k in preview_manifest:
            raise RuntimeError("PRODUCT_PROOF_NATIVE_PREVIEW_MANIFEST_DUPLICATE")
        preview_manifest[k] = v
    selected_profile = preview_manifest.get(
        "presentation_profile", "SINGLE_CAMERA_2D",
    )
    if selected_profile not in ("SINGLE_CAMERA_2D", "EIGHT_YAW_45"):
        raise RuntimeError("PRODUCT_PROOF_NATIVE_PREVIEW_PROFILE_UNSUPPORTED")
    virtual_camera = (
        select_rss_vnext_eight_way_virtual_cameras_v1(mesh)
        if selected_profile == "EIGHT_YAW_45" else
        select_rss_vnext_native_preview_camera_v1(mesh)
    )
    from compiler.rss_vnext.workers.rss_vnext_native_preview_package_v1 import CANONICAL_POSE_STORAGE, STREAMED_POSE_STORAGE
    pose_storage=preview_manifest.get("pose_storage_policy")
    if pose_storage is not None and (pose_storage not in (CANONICAL_POSE_STORAGE,STREAMED_POSE_STORAGE) or selected_profile!="EIGHT_YAW_45"):
        raise RuntimeError("PRODUCT_PROOF_NATIVE_PREVIEW_POSE_STORAGE_UNSUPPORTED")
    from compiler.rss_vnext.workers.rss_vnext_texture_archive_codec_v1 import POLICY as TEXTURE_STORAGE_POLICY
    texture_storage=preview_manifest.get("texture_storage_policy")
    if texture_storage is not None and texture_storage!=TEXTURE_STORAGE_POLICY:
        raise RuntimeError("PRODUCT_PROOF_NATIVE_PREVIEW_TEXTURE_STORAGE_UNSUPPORTED")
    preview_replay,_ = compile_rss_vnext_native_preview_package_v1(
        mesh=mesh,rig=rig,skin=skin,
        graphics=build_runtime_graphics_v1(compiled,face_count=len(mesh.faces)),
        uv_atlas_cas=uv_expected,
        virtual_camera=virtual_camera,
        control_frames=((),), canonical_pose_storage=pose_storage is not None,
        frame_block_storage=pose_storage==STREAMED_POSE_STORAGE,
        lossless_texture_transport=texture_storage is not None,
    )
    if preview_blob != preview_replay:
        raise RuntimeError("PRODUCT_PROOF_NATIVE_PUPPET_PREVIEW_REPLAY_MISMATCH")
    return {
        "original_two_image_source_binding_replayed": True,
        "original_alpha_static_mesh_qualification_recomputed": True,
        "original_rgb_source_pixel_face_candidates_recomputed": True,
        "original_rgb_image_plane_sample_count": expected_rgb_manifest["sample_count"],
        "original_rgb_image_plane_cas_sha256": sha256(raw_rgb).hexdigest(),
        "mesh_uv_atlas_compiled_from_real_original_rgb": True,
        "mesh_uv_texture_atlas_recomputed_independently": True,
        "mesh_uv_texture_atlas_cas_sha256": sha256(uv_bytes).hexdigest(),
        "native_interactive_preview_recomputed_independently": True,
        "native_interactive_preview_cas_sha256": sha256(preview_blob).hexdigest(),
        "native_preview_product_revision_minted": False,
        "mesh_uv_texture_atlas_size": uv_claim["atlas_size"],
        "mesh_uv_texture_surface_owner_source_qualified": False,
        "mesh_uv_draw_order_is_separately_compiled": True,
        "original_rgb_surface_owner_source_qualified": False,
        "same_checkpoint_typed_graphics_recomputed": True,
        "original_source_rgb_appearance_qualified": False,
        "source_camera_observed": False,
        "dynamic_source_visibility_qualified": False,
        "source_attachment_contact_qualified": False,
        "graphics_receipt_hash": replayed_receipt["receipt_hash"],
        "compiled_graphics_graph_hash": replayed_graph.graph_hash,
    }


def execute_graphics_capability_v1(
    request: dict[str, Any], *, read_object: Callable, put_bytes: Callable,
    final_record_consumer=None,
) -> dict[str, Any]:
    _require(request, "product.graphics", GRAPHICS_CONTRACT)
    # A presentation profile is an OUTPUT decision, not a new expert,
    # semantic ontology or fixed requirement to render eight directions.
    policy = request.get("capability_metadata") or {}
    preview_presentation_profile = policy.get(
        "preview_presentation_profile", "SINGLE_CAMERA_2D",
    )
    if type(preview_presentation_profile) is not str or (
        preview_presentation_profile not in ("SINGLE_CAMERA_2D", "EIGHT_YAW_45")
    ):
        raise RuntimeError("PRODUCT_GRAPHICS_PREVIEW_PRESENTATION_PROFILE_INVALID")
    uv_page_policy = policy.get("preview_uv_policy","AUTO")
    if uv_page_policy not in ("AUTO","PAGED","ADAPTIVE","DETAIL") or type(uv_page_policy) is not str:
        raise RuntimeError("PRODUCT_GRAPHICS_PREVIEW_UV_POLICY_INVALID")
    mesh,rig,skin,mechanics = _canonical_parents(request,read_object)
    intervention = _read_graphics_mechanics_intervention_v1(
        request, read_object, mesh, rig, skin, mechanics,
    )

    from compiler.realsas_compiler_core.graphics_v1 import (
        GraphicsStaticRelationEvidenceV1, GraphicsViewRelationEvidenceV1,
        GraphicsEvidenceV1, graphics_evidence_hash_v1,
        compile_graphics_on_canonical_puppet_v1, compiled_graphics_hash_v1,
    )
    from compiler.realsas_compiler_core.graphics_runtime_v1 import build_runtime_graphics_v1

    # In the active one-trigger product route, Shape v3 already emitted the
    # shared Semantic/Graphics scene. A manually authored GraphicsEvidence
    # source must NOT be a hidden prerequisite for product.graphics.
    supplied_refs = [
        row for row in request.get("input_artifacts") or ()
        if type(row) is dict and row.get("artifact_type") == "RealSaS.GraphicsEvidence"
        and row.get("schema_version") == "v1"
    ]
    if len(supplied_refs) > 1:
        raise RuntimeError("PRODUCT_GRAPHICS_AMBIGUOUS_EXTERNAL_EVIDENCE")
    native_receipt = None
    final_record_uv = None
    from compiler.realsas_compiler_core.rss_vnext_uncalibrated_upload_v1 import SINGLE_ARTIFACT_TYPE
    single=any(type(r) is dict and r.get("artifact_type")==SINGLE_ARTIFACT_TYPE
               for r in request.get("input_artifacts") or ())
    if single:
        if supplied_refs or final_record_consumer is None:
            raise RuntimeError("FINAL_RECORD_GRAPHICS_CONSUMER_REQUIRED")
        from .rss_vnext_final_record_appearance_v1 import compile_final_record_graphics_v1
        compiled,native_receipt,final_record_uv=compile_final_record_graphics_v1(request,
            mesh=mesh,rig=rig,skin=skin,read_object=read_object,consumer=final_record_consumer,
            uv_page_policy=uv_page_policy)
        source_kind="SINGLE_OBSERVATION_FINAL_MATERIAL_RECORD_GRAPHICS_CANDIDATES"
    elif final_record_consumer is not None:
        raise RuntimeError("FINAL_RECORD_GRAPHICS_FOREIGN_CONSUMER")
    elif supplied_refs:
        # Explicit legacy/test evidence remains a separate, inspectable
        # authority scope. It does not become source-observed appearance.
        supplied = _read(request,read_object,"RealSaS.GraphicsEvidence","v1")
        if supplied.get("schema_version") != "RealSaS.GraphicsEvidence.v1":
            raise RuntimeError("PRODUCT_GRAPHICS_EVIDENCE_SCHEMA_DRIFT")
        try:
            evidence = GraphicsEvidenceV1(
                mesh_binding_hash=supplied["mesh_binding_hash"],
                static_relations=tuple(
                    GraphicsStaticRelationEvidenceV1(**row)
                    for row in supplied["static_relations"]),
                view_relations=tuple(
                    GraphicsViewRelationEvidenceV1(**row)
                    for row in supplied["view_relations"]),
                evidence_hash=supplied["evidence_hash"],
                metadata=supplied.get("metadata") or {},
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError("PRODUCT_GRAPHICS_EVIDENCE_DECODE_INVALID") from exc
        if (
            evidence.evidence_hash != graphics_evidence_hash_v1(evidence)
            or evidence.mesh_binding_hash != mesh.mesh_lineage_hash
        ):
            raise RuntimeError("PRODUCT_GRAPHICS_EVIDENCE_HASH_OR_MESH_DRIFT")
        compiled = compile_graphics_on_canonical_puppet_v1(
            mesh=mesh,rig=rig,skin=skin,
            source_graphics_binding_hash=evidence.evidence_hash,
            evidence=evidence,
        )
        source_kind = "EXPLICIT_GRAPHICS_EVIDENCE_NOT_RSS_SOURCE_TRUTH"
    else:
        from .rss_vnext_graphics_consumer_v1 import (
            compile_rss_vnext_shape_native_graphics_v1,
        )
        compiled, native_receipt = compile_rss_vnext_shape_native_graphics_v1(
            request, canonical_mesh=mesh, canonical_rig=rig,
            canonical_skin=skin, read_object=read_object,
        )
        source_kind = "SINGLE_RSSVNEXT_SHAPE_INFERENCE_REGION_CANDIDATES"

    if intervention is not None:
        from compiler.realsas_compiler_core.hashing import content_sha256

        # The compiler's Graphics result is content-addressed to the exact
        # non-rest solver/socket witness. Neither neural attachment affinity
        # nor a static raster can substitute for source contact authority.
        bound = replace(
            compiled,
            metadata={
                **compiled.metadata,
                "canonical_mechanics_lineage_hash": mechanics.mechanics_lineage_hash,
                "mechanics_intervention_court_hash": intervention["court_hash"],
                "mechanical_socket_pose_probes_consumed": intervention["control_count"],
                "source_attachment_contact_qualified": False,
                "secondary_motion_qualified": False,
            },
            graph_hash="",
        )
        compiled = replace(bound, graph_hash=compiled_graphics_hash_v1(bound))
        if native_receipt is not None:
            native_receipt = {
                **native_receipt,
                "candidate_graph_hash": compiled.graph_hash,
                "mechanics_intervention_court_hash": intervention["court_hash"],
            }
            native_receipt.pop("receipt_hash", None)
            native_receipt["receipt_hash"] = content_sha256(native_receipt)
    raw_source_rgb = None
    raw_source_rgb_summary = None
    raw_texture_atlas = None
    raw_texture_manifest = None
    if final_record_uv is not None:
        raw_source_rgb,raw_source_rgb_summary,raw_texture_atlas,raw_texture_manifest=final_record_uv
    elif compiled.metadata.get("origin") == "RAW_TWO_IMAGE_UNIFIED_H_TYPED_GRAPHICS_CANDIDATES":
        raw_source_rgb, raw_source_rgb_summary = _raw_source_rgb_candidate_from_cas_v1(
            request, read_object, mesh,
        )
        from compiler.rss_vnext.workers.rss_vnext_native_uv_transport_v1 import (
            compile_product_uv_candidate_v1,
        )
        graphics_logits, role_logits, role_schema, graphics_scene_digest, appearance = (
            _raw_same_h_graphics_vertex_logits_v1(
                request, read_object, mesh,
            )
        )
        stage_b_generated = _raw_stage_b_generated_rgb_from_cas_v1(
            request, read_object, require=True,
        )
        raw_texture_atlas, raw_texture_manifest = compile_product_uv_candidate_v1(
            source_rgb_candidates=raw_source_rgb, mesh=mesh,
            paged=uv_page_policy in ("PAGED","ADAPTIVE","DETAIL") or len(mesh.faces)>4096,
            native_preview_required=True,
            adaptive_flat=uv_page_policy=="ADAPTIVE",
            adaptive_detail=uv_page_policy=="DETAIL",
            graphics_vertex_logits=graphics_logits,
            graphics_scene_content_sha256=graphics_scene_digest,
            presentation_role_vertex_logits=role_logits,
            presentation_role_schema_id=role_schema,
            **appearance, **stage_b_generated,
        )
    rendered = build_runtime_graphics_v1(compiled,face_count=len(mesh.faces))
    native_preview_bytes = None
    native_preview_manifest = None
    if raw_texture_atlas is not None:
        from compiler.rss_vnext.workers.rss_vnext_native_preview_package_v1 import (
            compile_rss_vnext_native_preview_package_v1,
            select_rss_vnext_native_preview_camera_v1,
            select_rss_vnext_eight_way_virtual_cameras_v1,
        )
        native_preview_bytes, native_preview_manifest = (
            compile_rss_vnext_native_preview_package_v1(
                mesh=mesh, rig=rig, skin=skin, graphics=rendered,
                uv_atlas_cas=raw_texture_atlas,
                virtual_camera=(
                    select_rss_vnext_eight_way_virtual_cameras_v1(mesh)
                    if preview_presentation_profile == "EIGHT_YAW_45"
                    else select_rss_vnext_native_preview_camera_v1(mesh)
                ),
                control_frames=((),),
                canonical_pose_storage=preview_presentation_profile=="EIGHT_YAW_45",
                frame_block_storage=preview_presentation_profile=="EIGHT_YAW_45",
                lossless_texture_transport=preview_presentation_profile=="EIGHT_YAW_45",
            )
        )
    outputs = [
        _seal(compiled,role="compiled_graphics",kind="RealSaS.CompiledGraphics",
              version="v1",put_bytes=put_bytes),
        _seal(rendered,role="runtime_graphics_candidate",
              kind="RealSaS.RuntimeGraphics",version="v1",put_bytes=put_bytes),
    ]
    if native_receipt is not None:
        outputs.append(_seal(
            native_receipt,
            role="rss_graphics_native_candidate_receipt",
            kind="RealSaS.RSSvNextGraphicsNativeCandidateReceipt",
            version="v1", put_bytes=put_bytes,
        ))
    if raw_source_rgb is not None:
        outputs.append(_seal_binary_candidate_v1(
            raw_source_rgb,
            role="rss_original_rgb_fitted_face_candidates",
            kind="RealSaS.RSSvNextSourceRGBImagePlaneCandidates",
            put_bytes=put_bytes,
        ))
    if raw_texture_atlas is not None:
        outputs.append(_seal_binary_candidate_v1(
            raw_texture_atlas,
            role="rss_canonical_mesh_uv_texture_atlas_candidate",
            kind="RealSaS.RSSvNextMeshUVTextureAtlasCandidate",
            put_bytes=put_bytes,
        ))
    if native_preview_bytes is not None:
        outputs.append(_seal_binary_candidate_v1(
            native_preview_bytes,
            role="rss_native_interactive_puppet_preview",
            kind="RealSaS.RSSvNextNativeInteractivePuppetPreview",
            put_bytes=put_bytes,
        ))
    return {
        "capability_id":"product.graphics","status":"PASS",
        "outputs":outputs,"failure":None,
        "diagnostics":{
            "schema":"RealSaS.ProductGraphicsDiagnostics.v1",
            "mesh_lineage_hash":mesh.mesh_lineage_hash,
            "mechanics_lineage_hash":mechanics.mechanics_lineage_hash,
            "graphics_graph_hash":compiled.graph_hash,
            "graphics_runtime_hash":rendered.runtime_graphics_hash,
            "source_appearance_qualified":False,
            "source_original_rgb_image_plane_candidate_present": raw_source_rgb is not None,
            "source_original_rgb_image_plane_sample_count": (
                raw_source_rgb_summary["sample_count"]
                if raw_source_rgb_summary is not None else 0
            ),
            "source_rgb_surface_ownership_qualified": False,
            "mesh_uv_texture_atlas_candidate_present": raw_texture_atlas is not None,
            "native_interactive_puppet_preview_present": native_preview_bytes is not None,
            "native_preview_presentation_profile": (
                preview_presentation_profile if native_preview_bytes is not None
                else None
            ),
            "native_preview_product_revision_minted": False,
            "native_preview_virtual_camera_not_source_observed": True,
            "native_preview_root_pose_source": "DETERMINISTIC_REST_NO_ANIMATION",
            "native_preview_mesh_hash": (
                native_preview_manifest["canonical_mesh_lineage_hash"]
                if native_preview_manifest is not None else None
            ),
            "mesh_uv_texture_atlas_size": (
                raw_texture_manifest["atlas_size"] if raw_texture_manifest is not None else None
            ),
            "mesh_uv_texture_page_count": (
                raw_texture_manifest.get("page_count",1) if raw_texture_manifest is not None else 0
            ),
            "mesh_uv_adaptive_policy": (raw_texture_manifest.get("adaptive_uv_policy")
                if raw_texture_manifest is not None else None),
            "mesh_uv_adaptive_saved_texels": (raw_texture_manifest.get("adaptive_saved_texels",0)
                if raw_texture_manifest is not None else 0),
            "mesh_uv_detail_upgraded_face_count": (raw_texture_manifest.get("detail_upgraded_face_count",0)
                if raw_texture_manifest is not None else 0),
            "mesh_uv_detail_probe_count": (raw_texture_manifest.get("detail_probe_count",0)
                if raw_texture_manifest is not None else 0),
            "mesh_uv_detail_residual_before_sum": (raw_texture_manifest.get("detail_accepted_residual_before_sum",0.)
                if raw_texture_manifest is not None else 0.),
            "mesh_uv_detail_residual_after_sum": (raw_texture_manifest.get("detail_accepted_residual_after_sum",0.)
                if raw_texture_manifest is not None else 0.),
            "mesh_uv_adaptive_reduced_face_count": (raw_texture_manifest.get("adaptive_reduced_face_count",0)
                if raw_texture_manifest is not None else 0),
            "mesh_uv_texture_page_sizes": (
                raw_texture_manifest.get("page_atlas_sizes") if raw_texture_manifest is not None else None
            ),
            "mesh_uv_original_observation_count": (
                raw_texture_manifest.get("source_view_count",2) if raw_texture_manifest is not None else None
            ),
            "mesh_uv_texels_per_original_view": (
                raw_texture_manifest["source_view_color_texel_counts"]
                if raw_texture_manifest is not None else [0, 0]
            ),
            "mesh_uv_source_conflict_texels": (
                raw_texture_manifest["source_view_conflict_texel_count"]
                if raw_texture_manifest is not None else 0
            ),
            "mesh_uv_texture_surface_ownership_qualified": False,
            "mesh_uv_semantic_role_evidence_consumed": (
                bool(raw_texture_manifest.get(
                    "semantic_role_sublayer_is_model_candidate_not_source_truth",
                )) if raw_texture_manifest is not None else False
            ),
            "mesh_uv_semantic_role_schema_id": (
                raw_texture_manifest.get("semantic_role_schema_id")
                if raw_texture_manifest is not None else None
            ),
            "mesh_uv_semantic_role_abstentions": (
                raw_texture_manifest.get("semantic_face_abstention_count")
                if raw_texture_manifest is not None else None
            ),
            "mesh_uv_semantic_role_is_source_truth": False,
            "mesh_uv_neural_graphics_candidate_texels": (
                raw_texture_manifest["neural_graphics_color_texel_count"]
                if raw_texture_manifest is not None else 0
            ),
            "mesh_uv_surface_appearance_policy": (
                raw_texture_manifest.get("surface_appearance_policy")
                if raw_texture_manifest is not None else None),
            "mesh_uv_surface_appearance_subdivision": (
                raw_texture_manifest.get("surface_appearance_subdivision")
                if raw_texture_manifest is not None else None),
            "mesh_uv_neural_graphics_is_generated": True,
            "mesh_uv_stage_b_generated_rgb_candidate_present": (
                raw_texture_manifest is not None and
                raw_texture_manifest.get("generated_rgb_uv_donor_present") is True
            ),
            "mesh_uv_stage_b_generated_rgb_texels": (
                raw_texture_manifest.get("generated_view_candidate_texels",0)
                if raw_texture_manifest is not None else 0
            ),
            "mesh_uv_stage_b_generated_rgb_original_truth": False,
            "mesh_uv_neural_graphics_source_scene_digest": (
                raw_texture_manifest["neural_graphics_scene_content_sha256"]
                if raw_texture_manifest is not None else None
            ),
            "graphics_draw_order_independent_of_uv_atlas": True,
            "graphics_source_kind":source_kind,
            "mechanics_intervention_court_hash": (
                intervention["court_hash"] if intervention is not None else None
            ),
            "mechanical_socket_pose_probes_consumed": (
                intervention["control_count"] if intervention is not None else 0
            ),
            "mechanical_source_contact_qualified":False,
            "source_visibility_qualified":False,
            "pose_conditioned_occlusion_qualified":False,
            "attachment_socket_qualified":False,
            "product_revision_minted":False,
        }
    }


def execute_motion_capability_v2(
    request: dict[str, Any], *, read_object: Callable, put_bytes: Callable,
) -> dict[str, Any]:
    _require(request, "product.motion", MOTION_CONTRACT)
    from compiler.realsas_compiler_core.canonical_rig_ir_v2 import canonical_rig_from_dict_v2
    from compiler.realsas_compiler_core.canonical_mechanics_ir_v1 import canonical_mechanics_from_dict_v1
    from compiler.realsas_compiler_core.control_motion_ir_v1 import (
        ControlMotionClipProposalIRV1, control_motion_proposal_from_dict_v1,
        qualify_control_motion_v1, seal_control_motion_proposal_v1,
    )
    from compiler.realsas_compiler_core.canonical_motion_ir_v2 import mint_canonical_motion_v2

    rig = canonical_rig_from_dict_v2(
        _read(request,read_object,"RealSaS.CanonicalRigIR","v2"))
    mechanics = canonical_mechanics_from_dict_v1(
        _read(request,read_object,"RealSaS.CanonicalMechanicsIR","v1"))
    proposed = [
        row for row in request.get("input_artifacts") or ()
        if type(row) is dict
        and row.get("artifact_type") == "RealSaS.ControlMotionClipProposalIR"
    ]
    source_refs=[
        row for row in request.get("input_artifacts") or ()
        if type(row) is dict
        and row.get("artifact_type") == "RealSaS.SourceRigMotion"
    ]
    # Native Blender extractor and older source-rig manifests are alternate
    # typed SOURCE candidates, never implicit extra clips in one product role.
    native_v2_refs=[
        row for row in request.get("input_artifacts") or ()
        if type(row) is dict
        and row.get("artifact_type") == "RealSaS.MotionSourceClip"
    ]
    binding_refs=[
        row for row in request.get("input_artifacts") or ()
        if type(row) is dict
        and row.get("artifact_type") == "RealSaS.ControlMotionRetargetBinding"
    ]
    count_sources=len(source_refs)+len(native_v2_refs)
    if (len(proposed)>1 or count_sources>1 or len(binding_refs)>1
        or bool(count_sources)!=bool(binding_refs)
        or (proposed and (count_sources or binding_refs))
    ):
        raise RuntimeError("PRODUCT_MOTION_SOURCE_AMBIGUOUS_OR_ABSENT")
    auxiliary_motion_coverage=None
    semantic_retarget_report=None
    if len(proposed)==1:
        proposal = control_motion_proposal_from_dict_v1(
            _read(request,read_object,"RealSaS.ControlMotionClipProposalIR","v1"))
        motion_source = "EXTERNAL_CONTROL_MOTION_PROPOSAL"
    elif count_sources==1 and len(binding_refs)==1:
        from compiler.realsas_compiler_core.source_motion_to_controls_v1 import (
            retarget_source_motion_to_canonical_controls_v1,
        )
        if native_v2_refs:
            from compiler.realsas_compiler_core.source_motion_clip_v2_bridge_v1 import (
                bridge_motion_source_clip_v2_to_source_rig_motion_v1,
            )
            native=_read(request,read_object,"RealSaS.MotionSourceClip","v2")
            source=bridge_motion_source_clip_v2_to_source_rig_motion_v1(native)
            motion_source="EXTRACTED_CLIP_V2_EXPLICIT_RETARGET_CANDIDATE"
        else:
            source=_read(request,read_object,"RealSaS.SourceRigMotion","v1")
            motion_source="EXPLICIT_SOURCE_RIG_RETARGET_CANDIDATE_NOT_SOURCE_TRUTH"
        binding=_read(request,read_object,"RealSaS.ControlMotionRetargetBinding","v1")
        if (
            source.get("schema_version")!="RealSaS.SourceRigMotion.v1"
            or binding.get("schema_version")!="RealSaS.ControlMotionRetargetBinding.v1"
        ):
            raise RuntimeError("PRODUCT_MOTION_SOURCE_RETARGET_INPUT_SCHEMA_DRIFT")
        if "semantic_correspondence" in binding:
            if "target_joint_to_source" in binding or "target_joint_to_control" in binding:
                raise RuntimeError("PRODUCT_MOTION_RETARGET_BINDING_AMBIGUOUS")
            from compiler.realsas_compiler_core.motion_semantic_retarget_binding_v1 import (
                resolve_semantic_retarget_binding_v1,
            )
            semantic_retarget_report=resolve_semantic_retarget_binding_v1(
                rig=rig,source_payload=source,request=binding["semantic_correspondence"])
            target_joint_to_source=semantic_retarget_report["target_joint_to_source"]
            target_joint_to_control=semantic_retarget_report["target_joint_to_control"]
        else:
            target_joint_to_source=binding["target_joint_to_source"]
            target_joint_to_control=binding["target_joint_to_control"]
        # When caller requests an auxiliary motion guarantee,
        # require exact source clips, AXIS PART chain ownership and ALL
        # selected auxiliary joints to have pre-existing FK controls.
        # No source bone/wing name or contact is discovered here.
        coverage_request=binding.get("humanoid_auxiliary_motion_coverage")
        if coverage_request is not None:
            if (type(coverage_request) is not dict
                or set(coverage_request)!={"part_bindings","required_categories"}):
                raise RuntimeError(
                    "PRODUCT_MOTION_AUXILIARY_COVERAGE_REQUEST_INVALID"
                )
            from compiler.realsas_compiler_core.humanoid_auxiliary_motion_coverage_v1 import (
                qualify_humanoid_auxiliary_retarget_coverage_v1,
            )
            auxiliary_motion_coverage=qualify_humanoid_auxiliary_retarget_coverage_v1(
                rig=rig, source_payload=source,
                target_joint_to_source=target_joint_to_source,
                target_joint_to_control=target_joint_to_control,
                part_bindings=coverage_request["part_bindings"],
                required_categories=coverage_request["required_categories"],
            )
        # Explicit correspondences are required; no nearest joint mapping
        # and no hidden animation library source enters Compiler.
        proposal=retarget_source_motion_to_canonical_controls_v1(
            source,rig=rig,mechanics=mechanics,
            target_joint_to_source=target_joint_to_source,
            target_joint_to_control=target_joint_to_control,
            object_rotation=binding["object_rotation"],
            target_body_scale=binding["target_body_scale"],
            clip_id=binding["clip_id"],display_name=binding["display_name"],
            intent=binding["intent"],loop=binding["loop"],
            twist_distribution=binding.get("twist_distribution"),
            control_frame_policy=binding.get("control_frame_policy"),
            segment_proportion_policy=binding.get("segment_proportion_policy"),
            contact_root_correction=binding.get("contact_root_correction"),
            contact_fk_ik=binding.get("contact_fk_ik"),
            source_contact_request=binding.get("source_contact_request"),
            source_contact_binding=binding.get("source_contact_binding"),
        )
        if semantic_retarget_report is not None:
            from dataclasses import replace
            proposal=seal_control_motion_proposal_v1(replace(
                proposal,metadata={**proposal.metadata,
                    "semantic_retarget_binding_report":semantic_retarget_report},
            ))
    elif not proposed and not count_sources and not binding_refs and (
        (request.get("capability_metadata") or {}).get("default_rest_hold_policy")
        == "DETERMINISTIC_ZERO_TRACK_REST_HOLD_V1"
    ):
        # A control-ready puppet must be able to stand still. No invented
        # animation, breathing cycle, artist motion, learned pose or retargeting
        # is hidden behind a compelling-looking Idle clip.
        proposal = seal_control_motion_proposal_v1(ControlMotionClipProposalIRV1(
            proposal_clip_id="POLICY_REST_HOLD",
            display_name="Rest Hold",
            intent="REST_HOLD_POLICY",
            duration_seconds=1.0,
            loop=True,
            tracks=(),
            rig_lineage_hash=rig.rig_lineage_hash,
            control_program_hash=rig.control_program_hash,
            mechanics_lineage_hash=mechanics.mechanics_lineage_hash,
            metadata={
                "representation_policy":"DETERMINISTIC_ZERO_TRACK_REST_HOLD_V1",
                "authored_motion_present":False,
                "animated_idle_quality_proven":False,
                "source_motion_authority":False,
            },
        ))
        motion_source = "COMPILER_POLICY_REST_HOLD_NOT_ANIMATED_IDLE"
    else:
        raise RuntimeError("PRODUCT_MOTION_SOURCE_AMBIGUOUS_OR_ABSENT")
    qualified = qualify_control_motion_v1(proposal,rig=rig,mechanics=mechanics)
    motion = mint_canonical_motion_v2(qualified)
    outputs = [
        _seal(qualified,role="qualified_control_motion",
              kind="RealSaS.QualifiedControlMotionIR",version="v1",put_bytes=put_bytes),
        _seal(motion,role="canonical_motion",
              kind="RealSaS.CanonicalMotionIR",version="v2",put_bytes=put_bytes),
    ]
    return {
        "capability_id":"product.motion","status":"PASS",
        "outputs":outputs,"failure":None,
        "diagnostics":{
            "schema":"RealSaS.ProductMotionDiagnostics.v2",
            "rig_lineage_hash":rig.rig_lineage_hash,
            "mechanics_lineage_hash":mechanics.mechanics_lineage_hash,
            "motion_lineage_hash":motion.motion_lineage_hash,
            "clip_count":1,
            "motion_source_kind":motion_source,
            "semantic_retarget_binding_report":semantic_retarget_report,
            "twist_distribution_report":proposal.metadata.get("twist_distribution_report"),
            "control_frame_adaptation_report":proposal.metadata.get("control_frame_adaptation_report"),
            "segment_proportion_report":proposal.metadata.get("segment_proportion_report"),
            "contact_root_correction_report":proposal.metadata.get("contact_root_correction_report"),
            "contact_fk_ik_report":proposal.metadata.get("contact_fk_ik_report"),
            "source_contact_evidence_report":proposal.metadata.get("source_contact_evidence_report"),
            "source_contact_binding_report":proposal.metadata.get("source_contact_binding_report"),
            "auxiliary_retarget_coverage_checked":auxiliary_motion_coverage is not None,
            "auxiliary_retarget_coverage_status":(
                auxiliary_motion_coverage["status"]
                if auxiliary_motion_coverage is not None else "NOT_REQUESTED"
            ),
            "auxiliary_mapped_joint_count":(
                auxiliary_motion_coverage["mapped_auxiliary_joint_count"]
                if auxiliary_motion_coverage is not None else 0
            ),
            "source_motion_independently_verified":False,
            "product_revision_minted":False,
        }
    }


def _reopen_unpromoted_source_pose_graphics_courts_v1(
    request: dict[str, Any], read_object: Callable, *,
    mesh, rig, skin, compiled, motion,
    trusted_source_native_pixel_replayer: Callable | None = None,
) -> dict[str, Any]:
    """Reopen optional measured frame courts without laundering source trust.

    This stage can verify CAS structure and the active canonical parents,
    but it has no independently trusted source/native witness registries or
    raw external source pixels. An attested CAS document is *not* independent
    evidence by itself; no positive receipt from here clears release gaps.
    """
    from compiler.realsas_compiler_core.rss_vnext_source_pose_graphics_court_v1 import (
        reopen_source_pose_graphics_court_v1,
    )
    from compiler.realsas_compiler_core.rss_vnext_temporal_graphics_evidence_audit_v1 import (
        audit_independently_replayed_graphics_samples_v1,
    )
    kind="RealSaS.RSSvNextSourcePoseGraphicsCourt"
    refs=[
        row for row in request.get("input_artifacts") or ()
        if type(row) is dict and row.get("artifact_type")==kind
    ]
    if len(refs)>64 or any(row.get("schema_version")!="v1" for row in refs):
        raise RuntimeError("PRODUCT_PROOF_SOURCE_POSE_GRAPHICS_COURT_CARDINALITY_OR_SCHEMA")
    if trusted_source_native_pixel_replayer is not None and not callable(
        trusted_source_native_pixel_replayer
    ):
        raise RuntimeError("PRODUCT_PROOF_TRUSTED_GRAPHICS_REPLAYER_CALLABLE")
    courts=[]
    replayed_count=0
    positively_verified_count=0
    independently_replayed_positive_courts=[]
    addresses=set()
    for ref in refs:
        payload=_read({
            "input_artifacts":[ref],
        },read_object,kind,"v1")
        court=reopen_source_pose_graphics_court_v1(
            payload,
            canonical_mesh_lineage_hash=mesh.mesh_lineage_hash,
            canonical_rig_lineage_hash=rig.rig_lineage_hash,
            canonical_skin_lineage_hash=skin.skin_lineage_hash,
            compiled_graphics_hash=compiled.graph_hash,
            canonical_motion_lineage_hash=motion.motion_lineage_hash,
        )
        key=(court.source_view_index,court.frame_index,court.source_target_kind)
        if key in addresses:
            raise RuntimeError("PRODUCT_PROOF_SOURCE_POSE_GRAPHICS_DUPLICATE_FRAME")
        addresses.add(key)
        if trusted_source_native_pixel_replayer is not None:
            replayed=trusted_source_native_pixel_replayer(court)
            if (
                type(replayed) is not type(court)
                or replayed != court
            ):
                raise RuntimeError("PRODUCT_PROOF_RAW_SOURCE_GRAPHICS_REPLAY_DRIFT")
            replayed_count += 1
            positively_verified_count += int(
                replayed.source_registered_pixels_passed
            )
            if replayed.source_registered_pixels_passed:
                independently_replayed_positive_courts.append(replayed)
        courts.append(court)
    return {
        "typed_source_pose_graphics_frame_receipts_reopened":len(courts),
        "source_pose_graphics_local_positive_claim_count":sum(
            bool(c.source_registered_pixels_passed) for c in courts
        ),
        "registered_source_rest_views_claimed":sorted({
            c.source_view_index for c in courts
            if c.source_registered_pixels_passed
            and c.source_target_kind=="ORIGINAL_SOURCE_REST_RGBA"
        }),
        "registered_artist_motion_views_claimed":sorted({
            c.source_view_index for c in courts
            if c.source_registered_pixels_passed
            and c.source_target_kind=="ARTIST_VALIDATED_POSTMOTION_RGBA"
        }),
        "independent_native_and_source_pixel_replay_in_proof":(
            replayed_count > 0 and replayed_count == len(courts)
        ),
        "independently_raw_replayed_frame_count":replayed_count,
        "independently_raw_positive_frame_count":positively_verified_count,
        "independent_temporal_sample_inventory":
            audit_independently_replayed_graphics_samples_v1(
                independently_replayed_positive_courts,
                canonical_motion_duration_seconds=float(motion.duration_seconds),
            ),
        "source_graphics_product_authority_promoted":False,
        "known_pixels_are_not_full_hidden_surface_or_motion_proof":True,
    }


def execute_proof_capability_v1(
    request: dict[str, Any], *, read_object: Callable, put_bytes: Callable,
    trusted_source_native_pixel_replayer: Callable | None = None,
    trusted_native_edit_replayer: Callable | None = None,
) -> dict[str, Any]:
    _require(request, "product.proof", PROOF_CONTRACT)
    # A structurally valid canonical tuple is not independent source proof,
    # but even a permanently FAIL-closed Proof must not tolerate fraudulent
    # rehashed parent content in the final Engine execution envelope.
    from compiler.realsas_compiler_core.canonical_motion_ir_v2 import (
        canonical_motion_from_dict_v2,
    )
    from compiler.realsas_compiler_core.graphics_reopen_v1 import (
        reopen_compiled_graphics_v1,
    )
    from compiler.realsas_compiler_core.hashing import content_sha256

    mesh, rig, skin, mechanics = _canonical_parents(request, read_object)
    graphics_payload = _read(
        request, read_object, "RealSaS.CompiledGraphics", "v1",
    )
    motion = canonical_motion_from_dict_v2(
        _read(request, read_object, "RealSaS.CanonicalMotionIR", "v2")
    )
    compiled, rebuilt_runtime = reopen_compiled_graphics_v1(
        graphics_payload, face_count=len(mesh.faces),
    )
    if (
        compiled.canonical_mesh_binding_hash != mesh.mesh_lineage_hash
        or compiled.canonical_mesh_skin_binding_hash != skin.skin_lineage_hash
        or motion.rig_lineage_hash != rig.rig_lineage_hash
        or motion.control_program_hash != rig.control_program_hash
        or motion.mechanics_lineage_hash != mechanics.mechanics_lineage_hash
    ):
        raise RuntimeError("PRODUCT_PROOF_CANONICAL_PARENT_LINEAGE_DRIFT")
    metadata = request.get("capability_metadata") or {}
    if "trusted_source_native_pixel_replayer" in metadata:
        raise RuntimeError("PRODUCT_PROOF_TRUSTED_GRAPHICS_REPLAYER_HOST_ONLY")
    if (
        "trusted_native_edit_replayer" in metadata
        or "trusted_native_edit_replayer" in request
    ):
        raise RuntimeError("PRODUCT_PROOF_TRUSTED_EDIT_REPLAYER_HOST_ONLY")
    require_runtime = metadata.get("runtime_graphics_required", False)
    if type(require_runtime) is not bool:
        raise RuntimeError("PRODUCT_PROOF_RUNTIME_GRAPHICS_POLICY_TYPE")
    runtime_refs = [
        row for row in request.get("input_artifacts") or ()
        if type(row) is dict and row.get("artifact_type") == "RealSaS.RuntimeGraphics"
        and row.get("schema_version") == "v1"
    ]
    if len(runtime_refs) > 1 or (require_runtime and len(runtime_refs) != 1):
        raise RuntimeError("PRODUCT_PROOF_RUNTIME_GRAPHICS_CARDINALITY")
    if runtime_refs:
        reopened_runtime = _read(
            request, read_object, "RealSaS.RuntimeGraphics", "v1",
        )
        if (
            reopened_runtime.get("schema_version") != "RealSaS.RuntimeGraphics.v1"
            or reopened_runtime.get("runtime_graphics_hash")
            != rebuilt_runtime.runtime_graphics_hash
            or content_sha256(reopened_runtime) != content_sha256(rebuilt_runtime.to_dict())
        ):
            raise RuntimeError("PRODUCT_PROOF_RUNTIME_GRAPHICS_REPLAY_DRIFT")
    intervention = _read_graphics_mechanics_intervention_v1(
        request, read_object, mesh, rig, skin, mechanics,
    )
    if intervention is not None and (
        compiled.metadata.get("canonical_mechanics_lineage_hash")
        != mechanics.mechanics_lineage_hash
        or compiled.metadata.get("mechanics_intervention_court_hash")
        != intervention["court_hash"]
    ):
        raise RuntimeError("PRODUCT_PROOF_GRAPHICS_MECHANICS_WITNESS_DRIFT")
    raw_replay = _replay_raw_source_graphics_proof_v1(
        request, read_object, mesh=mesh, rig=rig, skin=skin,
        mechanics=mechanics, compiled=compiled,
        intervention=intervention,
    )
    dynamic_integrity = _read_dynamic_integrity_proof_v1(
        request, read_object, mesh, rig, skin, mechanics,
    )
    dynamic_required = metadata.get("dynamic_integrity_court_required", False)
    if type(dynamic_required) is not bool:
        raise RuntimeError("PRODUCT_PROOF_DYNAMIC_INTEGRITY_POLICY_TYPE")
    geometry_valid = (
        dynamic_integrity is not None
        and dynamic_integrity.complete_face_and_control_coverage
        and dynamic_integrity.no_new_self_intersections
        and dynamic_integrity.all_probe_vertices_finite
    )
    source_pose_graphics=_reopen_unpromoted_source_pose_graphics_courts_v1(
        request,read_object,mesh=mesh,rig=rig,skin=skin,
        compiled=compiled,motion=motion,
        trusted_source_native_pixel_replayer=trusted_source_native_pixel_replayer,
    )
    from .rss_vnext_product_edit_native_evidence_bridge_v1 import (
        reopen_product_proof_user_edit_native_evidence_v1,
    )
    native_user_edit = reopen_product_proof_user_edit_native_evidence_v1(
        request, read_object,
        canonical_mesh=mesh, canonical_rig=rig, canonical_skin=skin,
        expected_original_native_preview_sha256=(
            raw_replay["native_interactive_preview_cas_sha256"]
            if raw_replay is not None else None
        ),
        trusted_native_edit_replayer=trusted_native_edit_replayer,
    )
    # This court has rechecked the whole present canonical graph and pose
    # authority. ProductPASS still requires independent source pixels/rays,
    # native parity, time-varying collision/contact and edit consequences.
    missing = (
        *(() if geometry_valid else ("DYNAMIC_COLLISION_AND_DEFORMATION_INTEGRITY",)),
        "SOURCE_APPEARANCE_AND_POSE_VISIBILITY",
        "NATIVE_GRAPHICS_RENDERER_PARITY",
        "CONTACT_AND_ATTACHMENT_BEHAVIOR",
        "EDIT_CONSEQUENCE_AND_RUNTIME_RSS_REOPEN",
        "SOURCE_AND_MODEL_RELEASE_ADMISSION",
    )
    diagnostics = {
        "schema": "RealSaS.ProductProofDiagnostics.v1",
        "parent_artifacts_replayed": True,
        "typed_canonical_mesh_rig_skin_reopened": True,
        "typed_motion_reopened": True,
        "graphics_runtime_face_order_recomputed": True,
        "persisted_graphics_runtime_replayed": bool(runtime_refs),
        "mechanics_intervention_court_hash": (
            intervention["court_hash"] if intervention is not None else None
        ),
        "dynamic_integrity_court_hash": (
            dynamic_integrity.court_hash if dynamic_integrity is not None else None
        ),
        "dynamic_integrity_complete": bool(
            dynamic_integrity and dynamic_integrity.complete_face_and_control_coverage
        ),
        "dynamic_collision_nonregression_qualified": bool(geometry_valid),
        "dynamic_integrity_required_by_release": dynamic_required,
        "dynamic_integrity_recomputed_in_proof": dynamic_integrity is not None,
        "graphics_graph_hash": compiled.graph_hash,
        "motion_lineage_hash": motion.motion_lineage_hash,
        "canonical_parent_binding_hash": content_sha256({
            "mesh": mesh.mesh_lineage_hash,
            "rig": rig.rig_lineage_hash,
            "skin": skin.skin_lineage_hash,
            "mechanics": mechanics.mechanics_lineage_hash,
            "graphics": compiled.graph_hash,
            "motion": motion.motion_lineage_hash,
        }),
        "raw_original_source_graphics_replay": raw_replay,
        "raw_two_image_replay_completed": raw_replay is not None,
        "source_pose_graphics_courts":source_pose_graphics,
        "source_visibility_independent_witness_present":bool(
            source_pose_graphics["independently_raw_positive_frame_count"]
        ),
        "source_contact_independent_witness_present": False,
        "independent_native_user_edit_evidence": native_user_edit,
        "native_user_edit_independent_sample_present": bool(
            native_user_edit["independently_native_replayed_edit_frame_count"]
        ),
        "missing_independent_witnesses": list(missing),
        "product_pass_authority": False,
        "product_revision_minted": False,
    }
    return {
        "capability_id": "product.proof",
        "status": "FAIL",
        "outputs": [],
        "failure": {
            "code": "PRODUCT_PROOF_INDEPENDENT_WITNESSES_MISSING",
            "class": "QUALIFICATION",
            "reported_owner_module_id": "product.proof",
            "diagnostics": diagnostics,
        },
        "diagnostics": diagnostics,
    }


__all__ = [
    "GRAPHICS_CONTRACT","MOTION_CONTRACT","PROOF_CONTRACT",
    "execute_graphics_capability_v1","execute_motion_capability_v2",
    "execute_proof_capability_v1",
]
