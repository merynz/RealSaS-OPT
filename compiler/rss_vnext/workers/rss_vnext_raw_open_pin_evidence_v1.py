from __future__ import annotations

"""Carry actual model OPEN pin logits without thresholding or re-inference."""
import base64
import numpy as np
from compiler.realsas_compiler_core.hashing import content_sha256
from compiler.realsas_compiler_core.mechanics_open_pin_evidence_v1 import (
    RAW_SCHEMA,SCHEMA,boundary_indices_v1,validate_raw_scores_v1,
    replay_canonical_open_pin_v1,
)
from .rss_vnext_raw_anchor_face_evidence_v1 import _mesh_digest_from_cas


def encode_raw_open_pin_v1(proposal,*,scene_content_sha256,checkpoint_sha256):
    from models.rss_vnext.product_open_pin_vertex_head_v1 import OpenPinVertexNeuralOutputV1,AUTHORITY
    from models.rss_vnext.attachment_face_correspondence_v1 import (
        mesh_topology_digest_v1,axis_sequence_digest_v1,
    )
    from models.axis.rig_program_model_v6 import AXISSequenceV6
    pred=proposal.get("open_pin_vertex_candidate")
    mesh=proposal.get("mesh_candidate")
    if mesh is None or not proposal.get("control_event_proposal"):
        if pred is not None:
            raise RuntimeError("OPEN_PIN_ABSTAIN_WITH_OUTPUT")
        return None
    if (type(pred) is not OpenPinVertexNeuralOutputV1 or pred.authority!=AUTHORITY
        or pred.source_pin_truth_qualified is not False or pred.automatic_physics_activation is not False
        or pred.mesh_topology_digest!=mesh_topology_digest_v1(mesh)
        or pred.axis_sequence_digest!=axis_sequence_digest_v1(AXISSequenceV6.from_events(
            proposal["control_event_proposal"],device=mesh.faces.device))
        or pred.pin_logits.shape!=(len(pred.anchor_event_indices),len(pred.open_boundary_mask))
        or not pred.open_boundary_mask.equal(__import__("models.rss_vnext.product_open_pin_vertex_head_v1",fromlist=["open_hem_boundary_mask_v1"]).open_hem_boundary_mask_v1(mesh))
        or not pred.vertex_component_ids.equal(mesh.vertex_component_ids)
        or not pred.face_component_ids.equal(mesh.face_component_ids)):
        raise RuntimeError("OPEN_PIN_MODEL_OUTPUT_BINDING")
    ids=pred.open_boundary_mask.nonzero().flatten().cpu().tolist()
    scores=pred.pin_logits[:,ids].detach().float().cpu().numpy().astype("<f4",copy=False)
    raw=dict(schema=RAW_SCHEMA,scene_content_sha256=scene_content_sha256,
        checkpoint_sha256=checkpoint_sha256,mesh_topology_sha256=pred.mesh_topology_digest,
        axis_sequence_sha256=pred.axis_sequence_digest,
        boundary_indices=ids,anchor_event_indices=list(pred.anchor_event_indices),
        scores_f32le_base64=base64.b64encode(scores.tobytes()).decode("ascii"),
        source_pin_truth_qualified=False,automatic_physics_activation=False)
    raw["candidate_hash"]=content_sha256(raw)
    validate_raw_scores_v1(raw)
    return raw


def compile_raw_open_pin_v1(raw,*,scene,receipt,mesh,rig,socket_replay):
    ids,events=validate_raw_scores_v1(raw)
    faces=scene["tessa_candidate_faces"]
    if (raw.get("scene_content_sha256")!=receipt.get("scene_content_sha256")
        or raw.get("checkpoint_sha256")!=receipt.get("checkpoint_sha256")
        or raw.get("mesh_topology_sha256")!=_mesh_digest_from_cas(scene)
        or raw.get("axis_sequence_sha256")!=receipt["raw_model_socket_face_candidate"]["axis_sequence_sha256"]
        or ids!=boundary_indices_v1(faces.tolist())):
        raise RuntimeError("OPEN_PIN_RAW_SCENE_BINDING")
    from .rss_vnext_raw_anchor_face_evidence_v1 import validate_raw_neural_socket_faces_v1
    validate_raw_neural_socket_faces_v1(receipt["raw_model_socket_face_candidate"],
        scene=scene,construction_receipt=receipt)
    socket_rows=socket_replay["canonical_rest_frame_replay"]["rows"]
    anchors={x["anchor_event_index"]:x["canonical_anchor_id"] for x in socket_rows}
    by_source={v.source_candidate_vertex_id:v.canonical_mesh_vertex_id for v in mesh.vertices}
    if set(events)!=set(anchors):
        raise RuntimeError("OPEN_PIN_RAW_ANCHOR_BINDING")
    wire=dict(schema=SCHEMA,mesh_lineage_hash=mesh.mesh_lineage_hash,
        rig_lineage_hash=rig.rig_lineage_hash,raw_candidate=dict(raw),
        canonical_boundary_vertex_ids=[by_source["RSSV:%08d"%i] for i in ids],
        canonical_anchor_ids=[anchors[i] for i in events],
        source_pin_truth_qualified=False,automatic_physics_activation=False)
    wire["replay_hash"]=content_sha256(wire)
    return replay_canonical_open_pin_v1(wire,mesh=mesh,rig=rig,socket_rows=socket_rows)
