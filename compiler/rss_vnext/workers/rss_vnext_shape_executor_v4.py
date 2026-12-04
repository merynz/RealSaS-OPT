from __future__ import annotations

"""One product.shape role: real raw two-image construction or calibrated V3.

The raw branch actually runs the pinned canonical diffusion -> six-view
RGB/normal diffusion -> same IRIS/TESSA/AXIS/MIRA scene. Outputs are strictly
CANDIDATES, since the raw user's original cameras and pixel->3D depth are
unknown. No synthetic source ray or pseudo-calibrated .npz is exported.

The legacy calibrated V3 branch remains executable under the V4 active role.
Downstream mesh/graphics/proof cannot silently consume raw candidates as the
calibrated V1 evidence ABI; that requires separate qualification work.
"""

from hashlib import sha256
import io
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from compiler.realsas_compiler_services.platform_worker.model_inputs import (
    materialize_model_releases,
)
from .rss_vnext_input_executor_v3 import RAW_ARTIFACT_TYPE
from .rss_vnext_shape_executor_v3 import (
    execute_rss_vnext_shape_capability_v3, MODEL_FAMILY,
    MODEL_ARCHITECTURE, CHECKPOINT_ARTIFACT_TYPE,
    _production_vision_factory,
)

EXECUTOR_CONTRACT = "RealSaS.ProductShapeInference.v4"
RAW_SCENE_ARTIFACT = "RealSaS.RSSvNextUncalibratedNeuralSceneCarrier"
RAW_GENERATED_VIEWS_ARTIFACT = "RealSaS.RSSvNextGeneratedConditioningViews"
RAW_RECEIPT_ARTIFACT = "RealSaS.RSSvNextUncalibratedConstructionReceipt"
RAW_MODEL_CONFIG_ARTIFACT = "RealSaS.RSSvNextUnifiedModelConfig"
RAW_EMBEDDED_MIRA_ARTIFACT = "RealSaS.RSSvNextEmbeddedMIRADecoder"
_MAX_RAW_NEURAL_BYTES = 256 * 1024 * 1024


def _cas_ref(
    payload: bytes, *, kind: str, role: str,
    put_bytes: Callable[[bytes], dict[str, Any]],
) -> dict[str, Any]:
    if not 1 <= len(payload) <= _MAX_RAW_NEURAL_BYTES:
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_CAS_OUTPUT_BUDGET")
    receipt = put_bytes(payload)
    if (
        type(receipt) is not dict
        or receipt.get("content_sha256") != sha256(payload).hexdigest()
        or receipt.get("size_bytes") != len(payload)
        or not receipt.get("storage_key")
    ):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_CAS_OUTPUT_DRIFT")
    return {
        "role": role, "artifact_type": kind, "schema_version": "v1",
        "storage_key": receipt["storage_key"],
        "content_sha256": receipt["content_sha256"],
        "size_bytes": receipt["size_bytes"],
        "authority_class": "LEARNED_RAW_SOURCE_SCENE_CANDIDATE_NO_ORIGINAL_CAMERA",
    }


def _tensor_archive(**arrays) -> bytes:
    extracted = {}
    for key, tensor in arrays.items():
        if tensor is None:
            raise RuntimeError("RSS_VNEXT_SHAPE_V4_REQUIRED_TENSOR_ABSENT:" + key)
        raw = tensor.detach().cpu().contiguous().numpy()
        if raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
            raise RuntimeError("RSS_VNEXT_SHAPE_V4_NONFINITE_OR_TYPED_SCENE:" + key)
        extracted[key] = raw
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **extracted)
    return buffer.getvalue()



def _raw_shape_hybrid_open_policy_v1(
    metadata: dict[str, Any], model,
):
    """Explicit source-independent per-run geometry option, never a teacher.

    The request may suggest which learned presentation role corresponds to a
    signed shell and one OPEN UDF layer. The student must independently
    predict an OPEN region slot or ABSTAIN; a caller cannot supply a source
    part index, native face ID or make the candidate product-qualified.
    """
    from models.rss_vnext.product_hybrid_open_seed_v1 import (
        ProductHybridOpenM0PolicyV1,
    )
    from models.rss_vnext.semantic_geometry_prior import (
        RSSvNextSemanticLayerSpec,
    )

    open_config = metadata.get("hybrid_open_policy")
    signed_config = metadata.get("hybrid_signed_layer")
    if open_config is None and signed_config is None:
        return None, None
    if type(open_config) is not dict or type(signed_config) is not dict:
        raise RuntimeError("RSS_VNEXT_SHAPE_HYBRID_POLICY_PAIR_REQUIRED")
    if (
        not set(open_config).issubset(ProductHybridOpenM0PolicyV1.__dataclass_fields__)
        or set(signed_config)!={"name","keep_roles"}
        or type(signed_config["name"]) is not str
        or type(signed_config["keep_roles"]) not in (list,tuple)
        or "open_presentation_roles" in open_config
           and type(open_config["open_presentation_roles"]) not in (list,tuple)
        or "resolution" in open_config
           and type(open_config["resolution"]) not in (list,tuple)
    ):
        raise RuntimeError("RSS_VNEXT_SHAPE_HYBRID_POLICY_FIELDS_INVALID")
    fields = dict(open_config)
    if "open_presentation_roles" in fields:
        fields["open_presentation_roles"]=tuple(fields["open_presentation_roles"])
    if "resolution" in fields:
        fields["resolution"]=tuple(fields["resolution"])
    try:
        open_policy=ProductHybridOpenM0PolicyV1(**fields)
        signed=RSSvNextSemanticLayerSpec(
            signed_config["name"],tuple(signed_config["keep_roles"]),
        )
        schema=model.cfg.semantic_role_schema()
        open_policy.validate()
        signed.validate(schema)
        if (
            model.cfg.tessa_surface_requirement!="REQUIRE_SIGNED_IRIS_SURFACE"
            or not set(open_policy.open_presentation_roles).issubset(schema.roles)
            or (open_policy.max_open_components == 1
                and set(signed.keep_roles).intersection(
                    open_policy.open_presentation_roles,
                ))
            or signed.name==open_policy.open_layer_name
        ):
            raise ValueError("RSS_VNEXT_SHAPE_HYBRID_POLICY_ROLE_OR_SURFACE")
    except (TypeError,ValueError) as exc:
        raise RuntimeError("RSS_VNEXT_SHAPE_HYBRID_POLICY_NOT_ADMITTED") from exc
    return open_policy,signed


def _tessa_candidate_tensors_v1(proposal: dict[str, Any], *, record_binding=None, record_budget=None) -> tuple[dict, dict]:
    """Persist *all* decoded TESSA topology/surface proposals in the H(x) CAS.

    Model inference has already happened. Dropping the topology token stream
    here would force an unpinned second decoding in Mesh or silently erase a
    valid candidate. Neither tokens nor predicted vertices imply canonical
    source, ray, drawable, skin, or product authority.
    """
    import torch
    from models.rss_vnext.animation_ready_mesh import RSSvNextStructuralMeshCandidate

    if type(proposal) is not dict:
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_TESSA_PROPOSAL_REQUIRED")
    from .rss_vnext_material_record_archive_v1 import ABI as RECORD_ABI, AUTHORITY as RECORD_AUTHORITY
    record_abi=proposal.get("topology_candidate_abi")==RECORD_ABI
    material_abi=record_abi or proposal.get("topology_candidate_abi")=="EXPLICIT_MATERIAL_MESH_V1"
    if not record_abi and "record_topology_evidence" in proposal:
        raise RuntimeError("MATERIAL_SHAPE_FOREIGN_RECORD_EVIDENCE")
    tokens = proposal.get("structural_token_proposal")
    if (
        not isinstance(tokens, torch.Tensor)
        or tokens.ndim != 2 or tokens.shape[0] != 1
        or (tokens.shape[1]!=0 if material_abi else tokens.shape[1]<1)
        or tokens.dtype not in (torch.int32, torch.int64)
    ):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_TESSA_TOKEN_DOMAIN")
    mesh = proposal.get("mesh_candidate")
    status = proposal.get("mesh_status")
    seeded_abi = proposal.get("topology_candidate_abi") == "ONE_IRIS_SEEDED_MESH_V1"
    if status not in ("ABSTAIN", "UNQUALIFIED_MESH_CANDIDATE") or (
        (status == "ABSTAIN") != (mesh is None)
    ):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_TESSA_STATUS_OR_CANDIDATE_DRIFT")
    tensors = {"tessa_topology_token_ids": tokens}
    receipt = {
        "tessa_token_count": int(tokens.shape[1]),
        "tessa_mesh_candidate_present": mesh is not None,
        "tessa_mesh_candidate_vertex_count": 0,
        "tessa_mesh_candidate_face_count": 0,
        "tessa_mesh_candidate_role_schema_id": None,
        "tessa_mesh_candidate_authority": (
            RECORD_AUTHORITY if record_abi else "UNQUALIFIED_EXPLICIT_MATERIAL_SURFACE_ONLY" if material_abi
            else "UNQUALIFIED_IRIS_SEEDED_SURFACE_ONLY" if seeded_abi
            else "UNQUALIFIED_LEARNED_PROPOSAL_ONLY"
        ),
        "topology_candidate_abi": (
            RECORD_ABI if record_abi else "EXPLICIT_MATERIAL_MESH_V1" if material_abi
            else "ONE_IRIS_SEEDED_MESH_V1" if seeded_abi
            else "LEGACY_INDEPENDENT_TESSA_GRAMMAR"
        ),
    }
    auto=proposal.get("automatic_component_inventory")
    if auto is not None:
        from models.rss_vnext.automatic_component_seed_v1 import AUTHORITY,CLOSED,OPEN
        if (mesh is None or not seeded_abi or mesh.seeded_surface is None
            or type(auto) is not dict or set(auto)!={"authority","slots","kinds","field_sha256s","product_admission_claimed"}
            or auto["authority"]!=AUTHORITY or auto["product_admission_claimed"] is not False
            or any(type(auto[k]) is not tuple for k in ("slots","kinds","field_sha256s"))
            or not 1<=len(auto["slots"])<=32
            or len(auto["slots"])!=len(set(auto["slots"]))
            or any(type(i) is not int or not 0<=i<256 for i in auto["slots"])
            or len(auto["kinds"])!=len(auto["slots"])
            or not set(auto["kinds"]).issubset({CLOSED,OPEN})
            or len(auto["field_sha256s"])!=len(auto["slots"])
            or any(type(h) is not str or len(h)!=64 or any(c not in "0123456789abcdef" for c in h) for h in auto["field_sha256s"])
            or len(auto["slots"])!=int(mesh.seeded_surface.vertex_component_ids.max())+1):
            raise RuntimeError("RSS_VNEXT_SHAPE_AUTO_COMPONENT_INVENTORY_INVALID")
        receipt["tessa_seed_automatic_component_inventory"]={
            **auto,**{k:list(auto[k]) for k in ("slots","kinds","field_sha256s")},
        }
    hybrid_kinds = proposal.get("hybrid_open_component_surface_kinds") or ()
    hybrid_authority = proposal.get("hybrid_open_surface_authority")
    hybrid_slot = proposal.get("hybrid_open_selected_slot_index")
    hybrid_slots = proposal.get("hybrid_open_selected_slot_indices") or ()
    hybrid_counts = proposal.get("hybrid_open_slot_component_counts") or ()
    hybrid_hashes = proposal.get("hybrid_open_candidate_sample_sha256s") or ()
    if mesh is None:
        if record_abi and "record_topology_evidence" in proposal:
            raise RuntimeError("MATERIAL_SHAPE_ABSTAIN_RECORD_EVIDENCE")
        if (hybrid_kinds or hybrid_authority is not None or hybrid_slot is not None
            or hybrid_slots or hybrid_counts or hybrid_hashes):
            raise RuntimeError("RSS_VNEXT_SHAPE_V4_ABSTAIN_HYBRID_AUTHORITY")
        return tensors, receipt
    if hybrid_kinds or hybrid_authority is not None or hybrid_slot is not None:
        from models.rss_vnext.product_hybrid_open_seed_v1 import AUTHORITY as OPEN_AUTH
        from models.rss_vnext.hybrid_signed_open_iris_seed_v1 import (
            SIGNED_KIND, OPEN_KIND,
        )
        if (
            not seeded_abi or mesh.seeded_surface is None
            or type(hybrid_kinds) is not tuple
            or set(hybrid_kinds) != {SIGNED_KIND, OPEN_KIND}
            or mesh.seeded_surface.vertex_layer_ids is None
            or len(hybrid_kinds)
                != int(mesh.seeded_surface.vertex_component_ids.max().item()) + 1
            or hybrid_authority != OPEN_AUTH
            or type(hybrid_slot) is not int or not 0 <= hybrid_slot < 256
            or proposal.get("hybrid_open_candidate_product_qualified") is not False
            or type(hybrid_slots) is not tuple
            or (hybrid_slots and (
                any(type(i) is not int or not 0 <= i < 256 for i in hybrid_slots)
                or len(set(hybrid_slots)) != len(hybrid_slots)
                or hybrid_slots[0] != hybrid_slot
            ))
            or type(hybrid_counts) is not tuple
            or type(hybrid_hashes) is not tuple
            or (hybrid_counts and (
                len(hybrid_counts) != len(hybrid_slots)
                or len(hybrid_hashes) != len(hybrid_slots)
                or sum(hybrid_counts) != hybrid_kinds.count(OPEN_KIND)
                or any(type(c) is not int or c < 1 for c in hybrid_counts)
                or any(type(h) is not str or len(h) != 64 for h in hybrid_hashes)
                or len(mesh.seeded_surface.layer_names) < len(hybrid_slots) + 1
                or not all(
                    name.endswith(f"_slot_{slot:03d}")
                    for name,slot in zip(
                        mesh.seeded_surface.layer_names[-len(hybrid_slots):],
                        hybrid_slots,
                    )
                )
            ))
            or (len(hybrid_slots) > 1 and not hybrid_counts)
        ):
            raise RuntimeError("RSS_VNEXT_SHAPE_V4_HYBRID_EVIDENCE_INVALID")
        receipt.update({
            "tessa_seed_component_surface_kinds": list(hybrid_kinds),
            "tessa_seed_hybrid_open_source_authority": hybrid_authority,
            "tessa_seed_hybrid_open_selected_slot": hybrid_slot,
            **({
                "tessa_seed_hybrid_open_selected_slots": list(hybrid_slots),
                "tessa_seed_hybrid_open_component_counts": list(hybrid_counts),
                "tessa_seed_hybrid_open_sample_sha256s": list(hybrid_hashes),
            } if len(hybrid_slots) > 1 else {}),
            "tessa_seed_hybrid_open_model_only": True,
            "tessa_seed_hybrid_product_qualified": False,
        })
    if (
        type(mesh) is not RSSvNextStructuralMeshCandidate
        or mesh.canonical_mesh_authority
        or mesh.source_ray_evidence is not None
        or mesh.source_authority != (
            "EXPLICIT_MATERIAL_DECODED_TOPOLOGY" if material_abi
            else "ONE_IRIS_SURFACE_TESSA_REFINEMENT_CANDIDATE" if seeded_abi
            else "LEARNED_PREDICTED_TOPOLOGY"
        )
        or mesh.signed_solid_authority != "UNQUALIFIED"
        or (not seeded_abi and
            tuple(int(v) for v in tokens[0].tolist()) != mesh.topology_token_ids)
        or (seeded_abi and (
            mesh.seeded_surface is None
            or mesh.mechanics_local_features is None
            or tokens.shape != (1, 1)
        ))
    ):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_TESSA_PREMATURE_SOURCE_AUTHORITY")
    mesh.validate()
    if record_abi:
        from .rss_vnext_material_record_archive_v1 import encode_record_archive_v1
        if "material_topology_evidence" in proposal or mesh.mechanics_local_features is None:
            raise RuntimeError("MATERIAL_SHAPE_RECORD_FOREIGN_PROOF")
        proof=proposal.get("record_topology_evidence")
        arrays,record_receipt=encode_record_archive_v1(proof,faces=mesh.faces,
            xyz=mesh.rest_vertices_iris,binding=record_binding,budget=record_budget)
        tensors.update(arrays,tessa_candidate_mechanics_local_features=mesh.mechanics_local_features)
        receipt["tessa_record_replay"]=record_receipt
    elif material_abi:
        proof=proposal.get("material_topology_evidence")
        tensor_fields=("edge_embedding","face_embedding","raw_rest_xyz",
            "incidence_embedding","incidence_representatives")
        if (not isinstance(proof,dict) or set(proof)!=set(tensor_fields)|{"max_candidates","max_wedges"}
            or mesh.mechanics_local_features is None
            or any(not isinstance(proof[k],torch.Tensor) for k in tensor_fields)):
            raise RuntimeError("MATERIAL_SHAPE_TOPOLOGY_EVIDENCE_REQUIRED")
        from models.rss_vnext.material_incidence_v1 import replay_material_incidence_geometry_v1
        replay=replay_material_incidence_geometry_v1(raw_xyz=proof["raw_rest_xyz"],
            rest_xyz=mesh.rest_vertices_iris,edge_embedding=proof["edge_embedding"],
            face_embedding=proof["face_embedding"],incidence_embedding=proof["incidence_embedding"],
            representatives=proof["incidence_representatives"],faces=mesh.faces,
            max_candidates=proof["max_candidates"],max_wedges=proof["max_wedges"])
        tensors.update(tessa_material_raw_rest_xyz=proof["raw_rest_xyz"],
            tessa_material_incidence_embedding=proof["incidence_embedding"].to(
                torch.float64 if proof["incidence_embedding"].dtype==torch.float64 else torch.float32),
            tessa_material_incidence_representatives=proof["incidence_representatives"])
        receipt["tessa_material_incidence_replay"]=replay
        tensors.update(tessa_material_edge_embedding=proof["edge_embedding"].float(),
            tessa_material_face_embedding=proof["face_embedding"].float(),
            tessa_candidate_mechanics_local_features=mesh.mechanics_local_features)
        # Preserve exact representable values; float64 evidence must not be
        # rounded by archive serialization.
        tensors["tessa_material_edge_embedding"]=proof["edge_embedding"].to(
            torch.float64 if proof["edge_embedding"].dtype==torch.float64 else torch.float32)
        tensors["tessa_material_face_embedding"]=proof["face_embedding"].to(
            torch.float64 if proof["face_embedding"].dtype==torch.float64 else torch.float32)
        receipt.update(tessa_material_max_candidates=proof["max_candidates"],
            tessa_material_max_wedges=proof["max_wedges"])
    elif proposal.get("material_topology_evidence") is not None:
        raise RuntimeError("MATERIAL_SHAPE_FOREIGN_TOPOLOGY_EVIDENCE")
    tensors.update({
        "tessa_candidate_base_vertices": mesh.base_vertices_iris,
        "tessa_candidate_rest_vertices": mesh.rest_vertices_iris,
        "tessa_candidate_faces": mesh.faces,
        "tessa_candidate_vertex_components": mesh.vertex_component_ids,
        "tessa_candidate_face_components": mesh.face_component_ids,
        "tessa_candidate_local_features": mesh.local_features,
        **({
            "tessa_candidate_mechanics_local_features":
                mesh.mechanics_local_features,
            "tessa_seed_original_faces": mesh.seeded_surface.original_faces,
            **({
                "tessa_seed_vertex_layer_ids":
                    mesh.seeded_surface.vertex_layer_ids,
            } if mesh.seeded_surface.vertex_layer_ids is not None else {}),
            "tessa_seed_vertex_parent_indices": torch.tensor(
                mesh.seeded_surface.parent_seed_edges,
                device=mesh.faces.device, dtype=torch.long,
            ),
            "tessa_seed_vertex_parent_weights": torch.tensor(
                mesh.seeded_surface.parent_seed_weights,
                device=mesh.rest_vertices_iris.device,
                dtype=mesh.rest_vertices_iris.dtype,
            ),
        } if seeded_abi else {}),
        "tessa_candidate_normals": mesh.normals,
        "tessa_candidate_semantic_logits": mesh.semantic_logits,
        "tessa_candidate_presentation_role_logits": mesh.presentation_role_logits,
        "tessa_candidate_affordance_logits": mesh.affordance_logits,
        "tessa_candidate_graphics_logits": mesh.graphics_logits,
        "tessa_candidate_static_quality_logits": mesh.static_quality_logits,
        "tessa_candidate_unsigned_distance": mesh.geometry["unsigned_distance"],
        "tessa_candidate_sign_logits": mesh.geometry["sign_logit"],
    })
    receipt.update({
        **({
            "tessa_seed_scene_sha256": mesh.seeded_surface.scene_sha256,
            "tessa_seed_surface_sha256":
                mesh.seeded_surface.original_surface_sha256,
            "tessa_seed_original_vertex_count":
                mesh.seeded_surface.original_vertex_count,
            "tessa_seed_original_face_count":
                mesh.seeded_surface.original_face_count,
            **({
                "tessa_seed_layer_names":
                    list(mesh.seeded_surface.layer_names),
                "tessa_seed_layer_roles": [
                    list(v) for v in mesh.seeded_surface.layer_roles
                ],
                "tessa_seed_layer_namespace_sha256":
                    mesh.seeded_surface.layer_namespace_sha256,
                "tessa_seed_vertex_layer_sha256": (
                    sha256((
                        str((str(
                            mesh.seeded_surface.vertex_layer_ids.detach()
                            .contiguous().cpu().numpy().dtype
                        ),tuple(mesh.seeded_surface.vertex_layer_ids.shape)))
                    ).encode() + mesh.seeded_surface.vertex_layer_ids.detach()
                    .contiguous().cpu().numpy().tobytes()).hexdigest()
                ),
            } if mesh.seeded_surface.vertex_layer_ids is not None else {}),
        } if seeded_abi else {}),
        "tessa_mesh_candidate_vertex_count": int(mesh.rest_vertices_iris.shape[1]),
        "tessa_mesh_candidate_face_count": int(mesh.faces.shape[0]),
        "tessa_mesh_candidate_role_schema_id": mesh.presentation_role_schema_id,
    })
    return tensors, receipt


def _raw_axis_mira_candidates_v1(proposal: dict[str, Any]) -> tuple[dict, dict]:
    """Retain the original unified AXIS causal events and addressed MIRA evidence.

    One generation per Shape execution; no compiler can synthesize a missing
    joint, constraint, skin code, or unseen source viewpoint. This is a proposal
    receipt with exact model lineage, never a canonical rig/skin.
    """
    from dataclasses import asdict
    import torch
    from compiler.realsas_compiler_core.rss_vnext_inference_evidence_v1 import (
        _validate_neural_control_events,
    )
    from models.rss_vnext.animation_ready_mesh import RSSvNextStructuralMeshCandidate

    mesh = proposal.get("mesh_candidate")
    state = proposal.get("control_status")
    if mesh is None:
        if (
            state != "ABSTAIN_NO_VALID_PREDICTED_MESH"
            or proposal.get("control_event_proposal")
            or proposal.get("dynamic_mesh_candidate") is not None
            or proposal.get("discrete_skin_weight_proposal") is not None
        ):
            raise RuntimeError("RSS_VNEXT_SHAPE_V4_AXIS_CONTROL_WITHOUT_MESH")
        return {}, {
            "axis_mira_control_status": state,
            "axis_mira_control_events": [],
            "axis_mira_control_event_count": 0,
            "axis_mira_control_events_sha256": None,
            "axis_mira_discrete_skin_candidate_present": False,
            "axis_mira_control_authority": "NO_CONTROL_CANDIDATE",
        }
    if type(mesh) is not RSSvNextStructuralMeshCandidate or (
        state != "UNQUALIFIED_AXISMIRA_CONTROL_CANDIDATE"
    ):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_AXIS_CONTROL_STATUS")
    events = proposal.get("control_event_proposal")
    if not isinstance(events, (tuple, list)) or not 1 <= len(events) <= 4096:
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_AXIS_CAUSAL_EVENTS_REQUIRED")
    rows = []
    for event in events:
        row = asdict(event)
        row["kind"] = int(event.kind)
        rows.append(row)
    _validate_neural_control_events(tuple(rows))
    # Raw two-image inference and calibrated inference must deliver the
    # SAME checkpoint-bound humanoid rig proposal. Do not silently strip
    # Humanoid auxiliary label evidence on the raw intake path.
    body=proposal.get("body_alignment_proposal")
    ownership=proposal.get("auxiliary_joint_category_proposal")
    humanoid_receipt={}
    if ownership is not None and body is None:
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_HUMANOID_OWNER_WITHOUT_BODY")
    if body is not None:
        from compiler.rss_vnext.core.rss_vnext_humanoid_rig_proposal_v1 import (
            SCHEMA as _H_SCHEMA,
            AUTHORITY as _H_AUTHORITY,
            validate_humanoid_rig_proposal_v1,
        )
        joint_count=sum(int(e["kind"]==2) for e in rows)
        req=proposal.get("requested_auxiliary_labels")
        humanoid_proposal={
            "schema":_H_SCHEMA,
            "authority":_H_AUTHORITY,
            "body_template_sha256":body.template_sha256,
            "body_joint_count":len(body.parents),
            "body_template_parents":list(body.parents),
            "joint_count":joint_count,
            "taxonomy_sha256":(
                proposal.get("auxiliary_joint_category_taxonomy_sha256","")
                if ownership is not None else ""
            ),
            "joint_category_logits":(
                None if ownership is None
                else ownership.category_logits[0].detach().cpu().tolist()
            ),
            "artist_requested_categories":(
                None if req is None else list(req)
            ),
            "source_semantic_authority":False,
            "attachment_physics_authority":False,
        }
        policy=proposal.get("body_role_policy","LOCKED_PREFIX_V1")
        if policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2":
            from compiler.rss_vnext.core.rss_vnext_humanoid_rig_proposal_v2 import (
                SCHEMA as _ROLE_SCHEMA, AUTHORITY as _ROLE_AUTHORITY,
                derive_body_role_coverage_v2,validate_humanoid_rig_proposal_v2,
            )
            roles,body_indices=derive_body_role_coverage_v2(rows,body.parents)
            humanoid_proposal.update({
                "schema":_ROLE_SCHEMA,
                "authority":_ROLE_AUTHORITY,
                "body_role_joint_indices":list(roles),
                "body_role_template_parents":list(body.parents),
                "body_joint_indices":list(body_indices),
                "body_joint_count":len(body_indices),
            })
            del humanoid_proposal["body_template_parents"]
            validate_humanoid_rig_proposal_v2(
                humanoid_proposal,control_events=rows,
            )
        elif policy=="LOCKED_PREFIX_V1":
            validate_humanoid_rig_proposal_v1(
                humanoid_proposal,control_events=rows,
            )
        else:
            raise RuntimeError("RSS_VNEXT_SHAPE_V4_HUMANOID_ROLE_POLICY_UNKNOWN")
        humanoid_receipt["raw_humanoid_rig_proposal"]=humanoid_proposal
    component_proposal=proposal.get("axis_component_part_proposal")
    if component_proposal is not None:
        from compiler.rss_vnext.core.rss_vnext_axis_component_part_proposal_v1 import (
            validate_axis_component_part_proposal_v1,
        )
        validate_axis_component_part_proposal_v1(
            component_proposal,
            component_ids=mesh.vertex_component_ids.detach().cpu().tolist(),
            control_events=rows,
        )
        humanoid_receipt["raw_axis_component_part_proposal"]=component_proposal
    event_bytes = json.dumps(
        rows, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    tensors = {}
    dynamic = proposal.get("dynamic_mesh_candidate")
    hard = proposal.get("discrete_skin_weight_proposal")
    hidden = proposal.get("skin_joint_hidden_states")
    joint_mask = proposal.get("joint_valid_mask")
    material=proposal.get("topology_candidate_abi")=="EXPLICIT_MATERIAL_MESH_V1"
    if material:
        if (proposal.get("material_identity_skin_replay") is not True or dynamic is not None
            or not isinstance(hard,torch.Tensor) or not isinstance(hidden,torch.Tensor)
            or not isinstance(joint_mask,torch.Tensor)
            or hard.ndim!=3 or hard.shape[:2]!=mesh.rest_vertices_iris.shape[:2]
            or hidden.shape[:2]!=(1,hard.shape[2]) or joint_mask.shape!=(1,hard.shape[2])
            or not bool(joint_mask.all()) or not bool(torch.isfinite(hard).all())
            or not torch.allclose(hard.sum(-1),torch.ones_like(hard[...,0]),atol=1.e-5,rtol=0.)):
            raise RuntimeError("MATERIAL_SHAPE_EXACT_SKIN_REPLAY_REQUIRED")
        # Historical CAS array names are retained for all existing downstream
        # consumers. This is explicitly identity transport, not a second
        # refinement pass or independently learned soft weights.
        tensors=dict(axis_mira_dynamic_vertices=mesh.rest_vertices_iris,
            axis_mira_soft_skin_weights=hard,axis_mira_discrete_skin_weights=hard,
            axis_mira_joint_hidden_states=hidden,
            axis_mira_dynamic_displacement=torch.zeros_like(mesh.rest_vertices_iris),
            axis_mira_readiness_logits=mesh.static_quality_logits,
            axis_mira_joint_valid_mask=joint_mask.to(dtype=torch.uint8))
        humanoid_receipt["material_identity_skin_replay"]=True
    elif (dynamic is None) != (hard is None) or (hard is None) != (hidden is None):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_MIRA_DYNAMIC_AND_DISCRETE_PAIR")
    if dynamic is not None:
        dynamic.validate()
        if dynamic.source_mesh is not mesh or not isinstance(hard, torch.Tensor) or (
            hard.shape != dynamic.weights.shape
            or hidden.ndim != 3
            or hidden.shape[:2] != (1, hard.shape[2])
            or joint_mask is None
        ):
            raise RuntimeError("RSS_VNEXT_SHAPE_V4_MIRA_VERTEX_OR_JOINT_DRIFT")
        tensors = {
            "axis_mira_dynamic_vertices": dynamic.vertices,
            "axis_mira_soft_skin_weights": dynamic.weights,
            "axis_mira_discrete_skin_weights": hard,
            "axis_mira_joint_hidden_states": hidden,
            "axis_mira_dynamic_displacement": dynamic.displacement,
            "axis_mira_readiness_logits": dynamic.readiness_logits,
            "axis_mira_joint_valid_mask": joint_mask.to(dtype=torch.uint8),
        }
    return tensors, {
        "axis_mira_control_status": state,
        "axis_mira_control_events": rows,
        "axis_mira_control_event_count": len(rows),
        "axis_mira_control_events_sha256": sha256(event_bytes).hexdigest(),
        "axis_mira_discrete_skin_candidate_present": hard is not None,
        "axis_mira_control_authority": "LEARNED_CAUSAL_CONTROL_NOT_CANONICAL_RIG_SKIN",
        **humanoid_receipt,
    }


def _raw_source_ref(request: dict[str, Any]) -> dict[str, Any] | None:
    refs = request.get("input_artifacts") or ()
    if not isinstance(refs, (list, tuple)) or any(type(ref) is not dict for ref in refs):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_ARTIFACT_REFS_INVALID")
    raw = [
        ref for ref in refs
        if ref.get("artifact_type") == RAW_ARTIFACT_TYPE
        and ref.get("schema_version") == "v1"
    ]
    calibrated = [
        ref for ref in refs
        if ref.get("artifact_type") == "RealSaS.RSSvNextTwoViewSource"
        and ref.get("schema_version") == "v1"
    ]
    if raw and calibrated:
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_TWO_DIFFERENT_SOURCE_AUTHORITIES")
    if not raw:
        return None
    if len(raw) != len(refs):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_EXTRA_PARENT_NOT_SOURCE")
    if len(raw) not in (1, 2) or any(
        row.get(key) != raw[0].get(key)
        for row in raw[1:]
        for key in ("content_sha256", "size_bytes", "storage_key")
    ):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_RAW_GO_DUPLICATE_OR_BYTES_DRIFT")
    return raw[0]


def execute_rss_vnext_shape_capability_v4(
    request: dict[str, Any],
    *,
    read_object: Callable[[dict[str, Any]], bytes],
    put_bytes: Callable[[bytes], dict[str, Any]],
    test_vision_encoder_factory: Callable[[], Any] | None = None,
    single_reference_runtime=None,
) -> dict[str, Any]:
    metadata = request.get("capability_metadata") or {}
    if (
        type(request) is not dict or type(metadata) is not dict
        or request.get("capability_id") != "product.shape"
        or request.get("kind") != "MODULE"
        or metadata.get("executor_contract") != EXECUTOR_CONTRACT
        or not str(request.get("execution_id") or "")
        or (request.get("goal_parameters") or {}).get("product_mode") is False
    ):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_ROLE_OR_MODE_CONTRACT")
    from compiler.realsas_compiler_core.rss_vnext_uncalibrated_upload_v1 import SINGLE_ARTIFACT_TYPE
    refs=request.get("input_artifacts") or ()
    if any(isinstance(r,dict) and r.get("artifact_type")==SINGLE_ARTIFACT_TYPE for r in refs):
        from .rss_vnext_final_record_transport_v1 import execute_single_reference_shape_v1
        return execute_single_reference_shape_v1(request,read_object=read_object,put_bytes=put_bytes,
            runtime=single_reference_runtime)
    if single_reference_runtime is not None:
        raise RuntimeError("FINAL_RECORD_RUNTIME_FOREIGN_SOURCE")
    source = _raw_source_ref(request)
    if source is None:
        # The same role accepts legacy calibrated V1 source as an explicitly
        # measured input, without changing its already-tested evidence ABI.
        legacy = {
            **request,
            "capability_metadata": {
                **metadata, "executor_contract": "RealSaS.ProductShapeInference.v3",
            },
        }
        return execute_rss_vnext_shape_capability_v3(
            legacy, read_object=read_object, put_bytes=put_bytes,
            test_vision_encoder_factory=test_vision_encoder_factory,
        )
    from compiler.realsas_compiler_core.rss_vnext_uncalibrated_upload_v1 import (
        decode_uncalibrated_two_image_source_v1,
    )
    raw = read_object(source)
    if (
        type(raw) is not bytes
        or source.get("content_sha256") != sha256(raw).hexdigest()
        or type(source.get("size_bytes")) is not int
        or source.get("size_bytes") != len(raw)
    ):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_RAW_CAS_DRIFT")
    source_object = decode_uncalibrated_two_image_source_v1(raw)
    models = list(request.get("model_releases") or ())
    if (
        len(models) != 1 or models[0].get("family") != MODEL_FAMILY
        or models[0].get("architecture_id") != MODEL_ARCHITECTURE
    ):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_SINGLE_MODEL_RELEASE_REQUIRED")
    released = materialize_model_releases(
        manifest={"run_id": "rss-vnext-" + str(request["execution_id"])},
        models=models, read_object=read_object,
    )
    if len(released) != 1:
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_MODEL_RELEASE_DRIFT")
    model_release = released[0]
    checkpoint = dict(model_release.get("checkpoint") or {})
    if (
        checkpoint.get("artifact_type") != CHECKPOINT_ARTIFACT_TYPE
        or checkpoint.get("schema_version") != "v2"
        or not isinstance(checkpoint.get("path"), str)
        or not Path(checkpoint["path"]).is_file()
    ):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_THREE_STAGE_CHECKPOINT_REQUIRED")
    vision = (
        _production_vision_factory() if test_vision_encoder_factory is None
        else test_vision_encoder_factory()
    )
    from models.rss_vnext.inference_checkpoint_v1 import load_inference_checkpoint_v1
    from models.rss_vnext.realsas_raw_two_image_inference_v1 import (
        run_uncalibrated_two_image_neural_scene_v1,
    )
    model = load_inference_checkpoint_v1(
        checkpoint["path"],
        expected_sha256=checkpoint["content_sha256"],
        vision_encoder=vision,
        product_mode=test_vision_encoder_factory is None,
    )
    bundle = getattr(model, "_pinned_neural_bundle", None)
    if bundle is None or bundle.checkpoint_sha256 != checkpoint["content_sha256"]:
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_SINGLE_NEURAL_BUNDLE_REQUIRED")
    from models.rss_vnext.realsas_product_neural_bundle_v1 import (
        RSSvNextPinnedNeuralBundleV1,
    )
    from models.rss_vnext.realsas_product_neural_bundle_v2 import (
        RSSvNextPinnedNativeSDXLMVBundleV2,
    )
    if type(bundle) not in (
        RSSvNextPinnedNeuralBundleV1,RSSvNextPinnedNativeSDXLMVBundleV2,
    ):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_UNKNOWN_GENERATOR_ABI")
    required_backend=(request.get("goal_parameters") or {}).get(
        "required_generation_backend",
    )
    native_requested="RealSaS.RSSvNext.SDXLMVAdapterPairedConstruction.v2"
    old_backend="RealSaS.RSSvNext.PairedTwoStageConstruction.v1"
    if required_backend is not None and (
        required_backend not in (native_requested,old_backend)
        or (required_backend==native_requested)
            !=isinstance(bundle,RSSvNextPinnedNativeSDXLMVBundleV2)
    ):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_GENERATION_BACKEND_RELEASE_MISMATCH")
    hybrid_open_policy,hybrid_signed_layer=(
        _raw_shape_hybrid_open_policy_v1(metadata,model)
    )
    # Studio's selected categories are author controls, not truth labels.
    # Bind them to the exact source/ModelRelease CAS receipt. An empty list
    # means explicitly NO auxiliary joints, not UNKNOWN/default auto mode.
    goal=request.get("goal_parameters") or {}
    if type(goal) is not dict:
        raise ValueError("BUSTED_HUMANOID_STUDIO_GOAL_DOMAIN")
    emit_pin=goal.get("emit_open_pin_candidate",False)
    if type(emit_pin) is not bool:
        raise ValueError("RSS_VNEXT_SHAPE_V4_OPEN_PIN_REQUEST_DOMAIN")
    requested=goal.get("requested_auxiliary_labels")
    if requested is not None:
        allowed={
            label for label,kind in zip(
                model.cfg.humanoid_auxiliary_class_labels,
                model.cfg.humanoid_auxiliary_class_kinds,
            ) if kind=="AUXILIARY"
        }
        if (
            type(requested) not in (list,tuple)
            or len(set(requested))!=len(requested)
            or any(type(label) is not str or label not in allowed
                   for label in requested)
            or not model.cfg.humanoid_body_template_sha256
        ):
            raise ValueError("BUSTED_HUMANOID_STUDIO_AUXILIARY_CONTROL_INVALID")
        requested=tuple(requested)
    material_selected=model.cfg.tessa_surface_requirement=="REQUIRE_EXPLICIT_MATERIAL"
    # The platform's historical maximum_new_tokens is a TESSA token budget,
    # not material vertex/edge capacity. Never reinterpret it as one.
    construction = run_uncalibrated_two_image_neural_scene_v1(
        raw_cas_bytes=raw,
        expected_raw_cas_sha256=source["content_sha256"],
        neural_bundle=bundle,
        max_topology_tokens=None if material_selected else metadata.get("maximum_new_tokens"),
        hybrid_open_policy=hybrid_open_policy,
        hybrid_signed_layer=hybrid_signed_layer,
        **({"emit_open_pin_candidate":True} if emit_pin else {}),
        **({"requested_auxiliary_labels":requested}
           if requested is not None else {}),
    )
    if (
        construction.source.source_binding_sha256
        != source_object.source_binding_sha256
        or construction.original_camera_features is not None
        or construction.construction.product_revision_minted
    ):
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_PREMATURE_SOURCE_AUTHORITY")
    proposal = construction.construction.proposal
    state = proposal["state"]
    if state.camera_features is not None:
        raise RuntimeError("RSS_VNEXT_SHAPE_V4_SOURCE_CAMERA_WAS_INVENTED")
    tessa_tensors, tessa_receipt = _tessa_candidate_tensors_v1(proposal)
    if material_selected:
        from models.rss_vnext.native_material_training_v1 import (
            MATERIAL_DISPATCH_POLICY_V1,MATERIAL_DISPATCH_STEPS_V1,material_dispatch_seed_v1)
        expected_dispatch=dict(policy=MATERIAL_DISPATCH_POLICY_V1,
            seed=material_dispatch_seed_v1(source_object.source_binding_sha256,state.generating_checkpoint_sha256),
            steps=MATERIAL_DISPATCH_STEPS_V1,native_source_conditioned=False)
        if (proposal.get("topology_candidate_abi")!="EXPLICIT_MATERIAL_MESH_V1"
            or proposal.get("material_dispatch")!=expected_dispatch):
            raise RuntimeError("MATERIAL_SHAPE_DISPATCH_RECEIPT_DRIFT")
        tessa_receipt["material_dispatch"]=expected_dispatch
        tessa_receipt["material_dispatch_hold_reason"]=proposal.get("mesh_failure")
    from models.rss_vnext.surface_appearance_lattice_v1 import (
        POLICY as APPEARANCE_POLICY, MATERIAL_POLICY, MATERIAL_OPACITY_POLICY,
        query_surface_appearance_lattice_v1,
    )
    # The existing pinned model and existing scene carrier are reused exactly
    # once at compile time. Legacy archives remain readable without this field.
    enable_appearance=metadata.get("surface_appearance_lattice",True)
    if type(enable_appearance) is not bool:
        raise RuntimeError("RSS_VNEXT_SHAPE_APPEARANCE_POLICY_DOMAIN")
    material_abi=proposal.get("topology_candidate_abi")=="EXPLICIT_MATERIAL_MESH_V1"
    enable_material=metadata.get("surface_material_opacity_preview",material_abi and enable_appearance)
    if (type(enable_material) is not bool or (enable_material and (
        not enable_appearance or (not material_abi and (not model.cfg.surface_material_opacity_enabled
        or model.graphics_material_opacity is None))))):
        raise RuntimeError("RSS_VNEXT_SHAPE_MATERIAL_PREVIEW_POLICY")
    mesh_candidate=proposal.get("mesh_candidate")
    if enable_appearance and mesh_candidate is not None:
        material_query=None
        if material_abi:
            features=proposal.get("material_surface_features")
            if not isinstance(features,torch.Tensor):
                raise RuntimeError("MATERIAL_SHAPE_APPEARANCE_FEATURES_REQUIRED")
            material_query=lambda ids,bary:model.tessa.material_domain.query_appearance(
                features,mesh_candidate.rest_vertices_iris,ids,bary)
        with torch.no_grad():
            appearance_result=query_surface_appearance_lattice_v1(
                rest_xyz=mesh_candidate.rest_vertices_iris,
                faces=mesh_candidate.faces.to(dtype=torch.long),
                scene_triplanes=state.scene_triplanes,
                iris=model.iris,graphics_head=model.graphics,
                material_opacity_head=model.graphics_material_opacity if enable_material and not material_abi else None,
                material_query=material_query,material_opacity=material_abi and enable_material,
            )
        subdivision,appearance=appearance_result[:2]
        if enable_material:
            opacity=appearance_result[2]
            tessa_tensors["tessa_candidate_material_opacity_logits"]=opacity
            tessa_receipt["surface_material_opacity_lattice"]={
                "policy":MATERIAL_OPACITY_POLICY if material_abi else "SAME_H_SURFACE_MATERIAL_OPACITY_PREVIEW_V1",
                "logits_sha256":sha256(opacity.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
                "source_authority":False,"subdivision":subdivision,
            }
        tessa_tensors["tessa_candidate_surface_appearance_logits"]=appearance
        tessa_receipt["surface_appearance_lattice"]={
            "policy":MATERIAL_POLICY if material_abi else APPEARANCE_POLICY,"subdivision":subdivision,
            "query_count":int(appearance.shape[0]*appearance.shape[1]),
            "logits_sha256":sha256(appearance.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
            "source_authority":False,
        }
    from dataclasses import asdict
    tessa_decoder_config = asdict(model.cfg.tessa)
    axis_tensors, axis_receipt = _raw_axis_mira_candidates_v1(proposal)
    scene_bytes = _tensor_archive(
        **tessa_tensors,
        **axis_tensors,
        scene_triplanes=state.scene_triplanes,
        query_xyz=state.query_xyz,
        local_features=state.local_features,
        semantic_logits=state.semantic_logits,
        graphics_logits=state.graphics_logits,
        presentation_role_logits=state.presentation_role_logits,
        region_relation_logits=state.region_relation_logits,
        region_relation_valid_mask=state.region_relation_valid_mask.to(dtype=torch.uint8),
        presentation_role_probabilities=state.presentation_role_probabilities,
        source_semantic_patch_logits=state.source_semantic_patch_logits,
        source_semantic_log_uncertainty=state.source_semantic_log_uncertainty,
    )
    generated_bytes = _tensor_archive(
        canonical_rgba=construction.construction.canonical_rgba,
        generated_rgba=construction.construction.generated_rgba,
        generated_normals=construction.construction.generated_normals,
        generated_virtual_cameras=construction.construction.generated_cameras,
    )
    scene_ref = _cas_ref(
        scene_bytes, kind=RAW_SCENE_ARTIFACT,
        role="rss_uncalibrated_neural_scene", put_bytes=put_bytes,
    )
    views_ref = _cas_ref(
        generated_bytes, kind=RAW_GENERATED_VIEWS_ARTIFACT,
        role="rss_predicted_conditioning_views", put_bytes=put_bytes,
    )
    from models.rss_vnext.model_config_archive_v1 import (
        encode_rss_vnext_unified_model_config_v1,
    )
    from models.rss_vnext.embedded_mira_decoder_v1 import (
        encode_embedded_mira_decoder_v1,
    )
    model_config_bytes = encode_rss_vnext_unified_model_config_v1(
        model.cfg, checkpoint_sha256=checkpoint["content_sha256"],
    )
    embedded_mira_bytes = encode_embedded_mira_decoder_v1(
        model, parent_unified_checkpoint_sha256=checkpoint["content_sha256"],
    )
    config_ref = _cas_ref(
        model_config_bytes, kind=RAW_MODEL_CONFIG_ARTIFACT,
        role="rss_uncalibrated_unified_model_config",
        put_bytes=put_bytes,
    )
    mira_ref = _cas_ref(
        embedded_mira_bytes, kind=RAW_EMBEDDED_MIRA_ARTIFACT,
        role="rss_uncalibrated_embedded_mira_decoder",
        put_bytes=put_bytes,
    )
    from .rss_vnext_raw_anchor_face_evidence_v1 import (
        encode_raw_neural_socket_faces_v1,
    )
    anchor_face_candidate = encode_raw_neural_socket_faces_v1(
        proposal,
        scene_content_sha256=scene_ref["content_sha256"],
        checkpoint_sha256=checkpoint["content_sha256"],
    )
    config_ref["authority_class"] = "PINNED_UNIFIED_MODEL_CONFIG_NO_PRODUCT_AUTHORITY"
    mira_ref["authority_class"] = "PINNED_EMBEDDED_MIRA_SUBMODULE_NO_SKIN_AUTHORITY"
    receipt = {
        "schema": "RealSaS.RSSvNext.UncalibratedConstructionReceipt.v1",
        "source_content_sha256": source["content_sha256"],
        "source_binding_sha256": source_object.source_binding_sha256,
        "source_rights_claim_sha256": source_object.source_rights_claim_sha256,
        "source_rights_verified": False,
        "model_release_behavior_identity_sha256": model_release["behavior_identity_sha256"],
        "checkpoint_sha256": checkpoint["content_sha256"],
        "two_stage_checkpoint_binding_sha256": (
            construction.construction.construction_checkpoint_binding_sha256
        ),
        "generation_backend_abi": construction.generation_backend_abi,
        "native_stage_ab_checkpoint_pair": (
            construction.generation_backend_abi
            == "RealSaS.RSSvNext.SDXLMVAdapterPairedConstruction.v2"
        ),
        "generated_texture_cameras_are_original": False,
        "derived_conditioning_sha256": construction.derived_conditioning_sha256,
        "scene_content_sha256": scene_ref["content_sha256"],
        "unified_model_config_content_sha256": config_ref["content_sha256"],
        "embedded_mira_decoder_content_sha256": mira_ref["content_sha256"],
        "generated_views_content_sha256": views_ref["content_sha256"],
        "original_camera_calibrated": False,
        "original_pixel_count": 2,
        "generated_view_count": 6,
        "source_ray_evidence_qualified": False,
        "generated_views_as_original_source": False,
        "canonical_mesh_qualified": False,
        "product_revision_minted": False,
        "mesh_status": proposal["mesh_status"],
        **tessa_receipt,
        "tessa_decoder_config": tessa_decoder_config,
        **axis_receipt,
        "raw_model_socket_face_candidate": anchor_face_candidate,
    }
    if emit_pin:
        from .rss_vnext_raw_open_pin_evidence_v1 import encode_raw_open_pin_v1
        receipt["raw_model_open_pin_candidate"]=encode_raw_open_pin_v1(
            proposal,scene_content_sha256=scene_ref["content_sha256"],
            checkpoint_sha256=checkpoint["content_sha256"])
    receipt_ref = _cas_ref(
        (json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False)
         + "\n").encode(),
        kind=RAW_RECEIPT_ARTIFACT,
        role="rss_uncalibrated_construction_receipt",
        put_bytes=put_bytes,
    )
    return {
        "capability_id": "product.shape",
        "status": "PASS",
        "failure": None,
        "outputs": [scene_ref, views_ref, receipt_ref, config_ref, mira_ref],
        "diagnostics": {
            "schema": "RealSaS.RSSvNext.ProductShapeDiagnostics.v4",
            "mode": "TWO_UNCALIBRATED_ORIGINAL_IMAGES_TO_GENERATED_H",
            "source_binding_sha256": source_object.source_binding_sha256,
            "unified_checkpoint_sha256": checkpoint["content_sha256"],
            "generation_backend_abi": construction.generation_backend_abi,
            "native_generation_pretrained_quality_qualified": False,
            "original_camera_calibrated": False,
            "source_visibility_qualified": False,
            "native_parity_qualified": False,
            "source_contact_qualified": False,
            "mechanics_qualified": False,
            "canonical_mesh_qualified": False,
            "product_revision_minted": False,
            "mesh_court_pending_unprojected_source": True,
        },
    }


__all__ = [
    "EXECUTOR_CONTRACT",
    "RAW_SCENE_ARTIFACT", "RAW_GENERATED_VIEWS_ARTIFACT",
    "RAW_RECEIPT_ARTIFACT", "RAW_MODEL_CONFIG_ARTIFACT",
    "RAW_EMBEDDED_MIRA_ARTIFACT", "execute_rss_vnext_shape_capability_v4",
]
