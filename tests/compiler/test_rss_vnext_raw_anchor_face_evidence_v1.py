from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest

from compiler.realsas_compiler_core.hashing import content_sha256
from compiler.rss_vnext.workers.rss_vnext_raw_anchor_face_evidence_v1 import (
    encode_raw_neural_socket_faces_v1,
    validate_raw_neural_socket_faces_v1,
)
from tests.models.test_rss_vnext_socket_face_archive_v1 import (
    _actual_student, _events,
)


def _fixture():
    proposal, _, _, _ = _actual_student()
    mesh = proposal["mesh_candidate"]
    scene = {
        "tessa_topology_token_ids": np.array(
            mesh.topology_token_ids, dtype=np.int64,
        )[None],
        "tessa_candidate_faces": mesh.faces.detach().cpu().numpy(),
        "tessa_candidate_vertex_components":
            mesh.vertex_component_ids.detach().cpu().numpy(),
        "tessa_candidate_face_components":
            mesh.face_component_ids.detach().cpu().numpy(),
    }
    receipt = {
        "scene_content_sha256": "c"*64,
        "checkpoint_sha256": "a"*64,
        "axis_mira_control_events": [
            {**asdict(e), "kind": int(e.kind)} for e in _events()
        ],
    }
    predicted = encode_raw_neural_socket_faces_v1(
        proposal, scene_content_sha256=receipt["scene_content_sha256"],
        checkpoint_sha256=receipt["checkpoint_sha256"],
    )
    return predicted, scene, receipt


def test_raw_learned_faces_can_be_replayed_by_compiler_without_model():
    predicted, scene, receipt = _fixture()
    report = validate_raw_neural_socket_faces_v1(
        predicted, scene=scene, construction_receipt=receipt,
    )
    assert report["state"] == "UNQUALIFIED_GENERATED_SOCKET_FACE_CANDIDATES"
    assert report["candidate_count"] == 1
    assert not report["attachment_qualified"]
    assert not predicted["source_contact_qualified"]
    assert not predicted["parent_rest_frame_qualified"]


def test_resigned_wrong_tessa_face_and_axis_direction_cannot_be_promoted():
    predicted, scene, receipt = _fixture()
    changed = dict(predicted)
    changed["rows"] = [{**row} for row in changed["rows"]]
    changed["rows"][0]["held_face_index"] = 999
    changed["candidate_hash"] = content_sha256({
        k:v for k,v in changed.items() if k!="candidate_hash"
    })
    with pytest.raises(RuntimeError,match="FACE_OR_DIRECTION_INVALID"):
        validate_raw_neural_socket_faces_v1(
            changed,scene=scene,construction_receipt=receipt,
        )
    tampered = {**receipt,"axis_mira_control_events": [
        {**row} for row in receipt["axis_mira_control_events"]
    ]}
    tampered["axis_mira_control_events"][8]["pointer_b"] = -1
    with pytest.raises(RuntimeError,match="AXIS_EVENT_BINDING_DRIFT|SOCKET_ADDRESS_INVALID"):
        validate_raw_neural_socket_faces_v1(
            predicted,scene=scene,construction_receipt=tampered,
        )


def test_rehashed_source_mesh_face_reindex_drifts_without_qualified_repair():
    predicted, scene, receipt = _fixture()
    altered={k:v.copy() for k,v in scene.items()}
    altered["tessa_candidate_face_components"][0] += 1
    with pytest.raises(RuntimeError,match="TESSA_FACE_BINDING_DRIFT"):
        validate_raw_neural_socket_faces_v1(
            predicted,scene=altered,construction_receipt=receipt,
        )


def test_abstain_does_not_invent_contact_or_face_zero():
    candidate = encode_raw_neural_socket_faces_v1(
        {"mesh_candidate":None, "control_event_proposal":None},
        scene_content_sha256="c"*64, checkpoint_sha256="a"*64,
    )
    report=validate_raw_neural_socket_faces_v1(
        candidate,scene={},construction_receipt={
            "scene_content_sha256":"c"*64,"checkpoint_sha256":"a"*64,
        },
    )
    assert report["state"] == "ABSTAIN_NO_VALID_GENERATED_SOCKET_FACE_CANDIDATE"
    assert report["candidate_count"]==0
    assert candidate["rows"]==[]


def test_raw_product_no_typed_relation_socket_pair_is_replayable():
    from dataclasses import replace
    proposal, _, _, _ = _actual_student()
    _, scene, receipt = _fixture()
    proposal["anchor_face_candidate"]=replace(
        proposal["anchor_face_candidate"],region_relation_logits=None,
    )
    candidate=encode_raw_neural_socket_faces_v1(
        proposal,scene_content_sha256=receipt["scene_content_sha256"],
        checkpoint_sha256=receipt["checkpoint_sha256"],
    )
    row=candidate["rows"][0]
    assert row["state"]=="UNQUALIFIED_PREDICTED_PAIR_NO_TYPED_RELATION"
    assert row["predicted_directed_relation"] is None
    report=validate_raw_neural_socket_faces_v1(candidate,scene=scene,
                                             construction_receipt=receipt)
    assert report["candidate_count"]==1 and not report["attachment_qualified"]
    row["predicted_directed_relation"]=0.5
    candidate["candidate_hash"]=content_sha256({
        k:v for k,v in candidate.items() if k!="candidate_hash"
    })
    with pytest.raises(RuntimeError,match="RELATION_EVIDENCE_DOMAIN"):
        validate_raw_neural_socket_faces_v1(candidate,scene=scene,
                                          construction_receipt=receipt)


def test_raw_canonical_socket_surface_addresses_replay_and_never_grant_attachment():
    from dataclasses import replace
    from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import (
        CanonicalMeshIR,CanonicalMeshVertexIR,canonical_mesh_lineage_hash_v1,
    )
    from compiler.rss_vnext.workers.rss_vnext_raw_anchor_face_evidence_v1 import (
        compile_raw_socket_canonical_surface_proposals_v1,
    )
    proposal,_,_,_=_actual_student()
    mesh=proposal["mesh_candidate"]
    scene={
        "tessa_topology_token_ids":np.asarray(mesh.topology_token_ids,dtype=np.int64)[None],
        "tessa_candidate_faces":mesh.faces.detach().cpu().numpy(),
        "tessa_candidate_vertex_components":mesh.vertex_component_ids.detach().cpu().numpy(),
        "tessa_candidate_face_components":mesh.face_component_ids.detach().cpu().numpy(),
        "tessa_candidate_rest_vertices":mesh.rest_vertices_iris.detach().cpu().numpy(),
    }
    receipt={"scene_content_sha256":"c"*64,"checkpoint_sha256":"a"*64,
             "axis_mira_control_events":[{**asdict(e),"kind":int(e.kind)} for e in _events()]}
    candidate=encode_raw_neural_socket_faces_v1(
        proposal,scene_content_sha256="c"*64,checkpoint_sha256="a"*64,
    )
    # Fixture-only canonical address space; actual worker independently
    # re-admits its canonical parent before calling the same bridge.
    vertices=tuple(CanonicalMeshVertexIR(
        canonical_mesh_vertex_id=f"MV:{i}",support_binding=None,
        component_id=str(scene["tessa_candidate_vertex_components"][i]),
        P=tuple(map(float,p)),source_candidate_vertex_id="RSSV:%08d"%i,
    ) for i,p in enumerate(scene["tessa_candidate_rest_vertices"][0]))
    faces=tuple(tuple(vertices[int(i)].canonical_mesh_vertex_id for i in f)
                for f in scene["tessa_candidate_faces"])
    cm=CanonicalMeshIR(vertices=vertices,faces=faces,edges=(),
        source_evidence_binding_hash="a",partition_binding_hash="b",
        carrier_policy_binding_hash="c",static_qualification_hash="d",
        carrier_evidence_hash="e",carrier_topology_hash="f",carrier_geometry_hash="g",
        proposal_evidence_refs=(),source_candidate_lineage_hash="h",mesh_lineage_hash="")
    cm=replace(cm,mesh_lineage_hash=canonical_mesh_lineage_hash_v1(cm))
    result=compile_raw_socket_canonical_surface_proposals_v1(
        candidate,scene=scene,construction_receipt=receipt,canonical_mesh=cm,
    )
    row=result["rows"][0]
    assert row["state"]=="ADDRESSED_CANONICAL_SURFACE_PAIR_HYPOTHESIS"
    assert row["held"]["component_id"]!=row["holder"]["component_id"]
    for name in ("held","holder"):
        a=row[name]
        tri=scene["tessa_candidate_rest_vertices"][0,scene["tessa_candidate_faces"][a["canonical_face_index"]]]
        assert np.allclose(np.asarray(a["barycentric"])@tri,a["rest_point"])
        assert np.isclose(sum(a["barycentric"]),1.)
    assert not result["attachment_qualified"] and not result["executable_attachment_authority"]
    bad=replace(cm,faces=tuple(reversed(cm.faces)),mesh_lineage_hash="")
    bad=replace(bad,mesh_lineage_hash=canonical_mesh_lineage_hash_v1(bad))
    with pytest.raises(RuntimeError,match="FACE_REINDEX_DRIFT"):
        compile_raw_socket_canonical_surface_proposals_v1(
            candidate,scene=scene,construction_receipt=receipt,canonical_mesh=bad,
        )
