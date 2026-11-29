from __future__ import annotations

from hashlib import sha256
from dataclasses import replace
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from compiler.realsas_compiler_core.rss_vnext_uncalibrated_upload_v1 import (
    RSSvNextUncalibratedTwoImageSourceV1,
    encode_uncalibrated_two_image_source_v1,
)
from compiler.rss_vnext.workers.rss_vnext_input_executor_v3 import (
    RAW_ARTIFACT_TYPE, EXECUTOR_CONTRACT as INPUT_V3,
    execute_rss_vnext_input_capability_v3,
)
from compiler.rss_vnext.workers.rss_vnext_shape_executor_v4 import (
    EXECUTOR_CONTRACT as SHAPE_V4,
    execute_rss_vnext_shape_capability_v4,
)
from tests.models.test_rss_vnext_uncalibrated_neural_scene_v1 import _bundle
from models.rss_vnext.animation_ready_mesh import RSSvNextStructuralMeshCandidate
from compiler.rss_vnext.workers.rss_vnext_shape_executor_v4 import (
    _tensor_archive, _tessa_candidate_tensors_v1, _raw_axis_mira_candidates_v1,
)


class MemoryCAS:
    def __init__(self):
        self.objects = {}

    def put_bytes(self, blob: bytes):
        h = sha256(blob).hexdigest()
        self.objects[h] = blob
        return {"storage_key": h, "content_sha256": h, "size_bytes": len(blob)}

    def read_object(self, ref):
        return self.objects[ref["storage_key"]]


def _png(color, size):
    buffer = io.BytesIO()
    Image.new("RGBA", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _source(cas: MemoryCAS):
    original = (
        _png((120, 35, 10, 255), (46, 32)),
        _png((9, 66, 188, 250), (22, 57)),
    )
    source = RSSvNextUncalibratedTwoImageSourceV1(
        original_files=original, source_rights_claim_sha256="a" * 64,
        view_claims=("FRONT", "BACK"),
    )
    packed = encode_uncalibrated_two_image_source_v1(source)
    return {
        **cas.put_bytes(packed),
        "artifact_type": RAW_ARTIFACT_TYPE,
        "schema_version": "v1",
    }, original


def _input_req(ref):
    return {
        "capability_id": "product.input",
        "kind": "MODULE",
        "execution_id": "raw-input-test",
        "model_releases": [],
        "capability_metadata": {"executor_contract": INPUT_V3},
        "input_artifacts": [ref],
    }


def _shape_req(ref):
    return {
        "capability_id": "product.shape",
        "kind": "MODULE",
        "execution_id": "raw-shape-test",
        "capability_metadata": {
            "executor_contract": SHAPE_V4,
            "maximum_new_tokens": 6,
        },
        "goal_parameters": {"product_mode": True},
        "input_artifacts": [ref],
        "model_releases": [{
            "family": "RSSVNEXT",
            "architecture_id": "RSS.vNext.UnifiedCharacterCompiler.v1",
        }],
    }


def test_input_role_copies_exact_original_cas_and_requires_no_camera():
    cas = MemoryCAS()
    ref, original = _source(cas)
    result = execute_rss_vnext_input_capability_v3(
        _input_req(ref), read_object=cas.read_object,
        put_bytes=cas.put_bytes,
    )
    assert result["status"] == "PASS"
    output = result["outputs"][0]
    assert output["artifact_type"] == RAW_ARTIFACT_TYPE
    assert output["content_sha256"] == ref["content_sha256"]
    assert cas.read_object(output) == cas.read_object(ref)
    assert result["diagnostics"]["source_camera_calibrated"] is False
    assert result["diagnostics"]["generated_view_count"] == 0
    assert result["diagnostics"]["source_rights_verified"] is False
    assert result["diagnostics"]["product_revision_minted"] is False
    assert len(original) == 2


def test_raw_shape_runs_two_actual_generators_and_persists_only_candidate_cas(
    tmp_path, monkeypatch,
):
    torch.manual_seed(420)
    torch.set_num_threads(1)
    cas = MemoryCAS()
    ref, _ = _source(cas)
    bundle = _bundle(tmp_path)
    bundle.model._pinned_neural_bundle = bundle
    checkpoint = tmp_path / "single-release.pt"
    checkpoint.write_bytes(b"test-only-byte-pinned-injected-by-test")
    release = [{
        "family": "RSSVNEXT",
        "architecture_id": "RSS.vNext.UnifiedCharacterCompiler.v1",
        "behavior_identity_sha256": "c" * 64,
        "checkpoint": {
            "artifact_type": "RealSaS.RSSvNextUnifiedInferenceCheckpoint",
            "schema_version": "v2",
            "path": str(checkpoint),
            "content_sha256": "b" * 64,
        },
    }]
    import compiler.rss_vnext.workers.rss_vnext_shape_executor_v4 as executor
    import models.rss_vnext.inference_checkpoint_v1 as loader

    monkeypatch.setattr(executor, "materialize_model_releases", lambda **kwargs: release)
    monkeypatch.setattr(
        loader, "load_inference_checkpoint_v1",
        lambda *args, **kwargs: bundle.model,
    )
    raw_request = _shape_req(ref)
    # Go may present original and product.input's byte-identical output as
    # distinct semantic artifact IDs. The candidate executor must require
    # byte identity and never treat the copied bytes as a third observation.
    raw_request["input_artifacts"].append({**ref, "artifact_id": "copy"})
    result = execute_rss_vnext_shape_capability_v4(
        raw_request, read_object=cas.read_object,
        put_bytes=cas.put_bytes,
        test_vision_encoder_factory=lambda: object(),
    )
    assert result["status"] == "PASS"
    assert result["failure"] is None
    assert len(result["outputs"]) == 5
    assert set(r["artifact_type"] for r in result["outputs"]) == {
        "RealSaS.RSSvNextUncalibratedNeuralSceneCarrier",
        "RealSaS.RSSvNextGeneratedConditioningViews",
        "RealSaS.RSSvNextUncalibratedConstructionReceipt",
        "RealSaS.RSSvNextUnifiedModelConfig",
        "RealSaS.RSSvNextEmbeddedMIRADecoder",
    }
    assert not any(
        x["artifact_type"] == "RealSaS.RSSvNextInferenceEvidence"
        for x in result["outputs"]
    )
    receipt = json.loads(cas.read_object(result["outputs"][2]))
    assert receipt["original_camera_calibrated"] is False
    assert receipt["generated_view_count"] == 6
    assert receipt["original_pixel_count"] == 2
    assert receipt["source_ray_evidence_qualified"] is False
    assert receipt["product_revision_minted"] is False
    assert receipt["unified_model_config_content_sha256"] == (
        result["outputs"][3]["content_sha256"]
    )
    assert receipt["embedded_mira_decoder_content_sha256"] == (
        result["outputs"][4]["content_sha256"]
    )
    from models.rss_vnext.model_config_archive_v1 import (
        decode_rss_vnext_unified_model_config_v1, _digest,
    )
    from models.rss_vnext.embedded_mira_decoder_v1 import (
        load_embedded_mira_decoder_v1,
    )
    cfg = decode_rss_vnext_unified_model_config_v1(
        cas.read_object(result["outputs"][3]),
        expected_checkpoint_sha256="b" * 64,
        expected_config_sha256=_digest(bundle.model.cfg),
    )
    decoder, binding = load_embedded_mira_decoder_v1(
        cas.read_object(result["outputs"][4]),
        expected_parent_unified_checkpoint_sha256="b" * 64,
        expected_subcheckpoint_sha256=result["outputs"][4]["content_sha256"],
        expected_model_config_sha256=_digest(cfg),
        model_config=cfg,
    )
    assert binding.checkpoint_hash == result["outputs"][4]["content_sha256"]
    assert decoder.training is False
    assert receipt["axis_mira_control_status"] in (
        "ABSTAIN_NO_VALID_PREDICTED_MESH",
        "UNQUALIFIED_AXISMIRA_CONTROL_CANDIDATE",
    )
    if receipt["mesh_status"] == "ABSTAIN":
        assert receipt["axis_mira_control_event_count"] == 0
    with np.load(io.BytesIO(cas.read_object(result["outputs"][0]))) as archive:
        assert archive["scene_triplanes"].shape[1] == 3
        assert np.isfinite(archive["local_features"]).all()
        assert archive["graphics_logits"].shape[-1] == 5
        assert archive["tessa_topology_token_ids"].shape == (1, receipt["tessa_token_count"])
        assert receipt["tessa_mesh_candidate_present"] == (
            "tessa_candidate_faces" in archive.files
        )
        assert "original_source_ray_depth" not in archive.files
        if receipt["tessa_mesh_candidate_present"]:
            assert archive["tessa_candidate_rest_vertices"].shape[1] == (
                receipt["tessa_mesh_candidate_vertex_count"]
            )
            assert archive["tessa_candidate_faces"].shape[0] == (
                receipt["tessa_mesh_candidate_face_count"]
            )
            lattice=archive["tessa_candidate_surface_appearance_logits"]
            info=receipt["surface_appearance_lattice"]
            n=info["subdivision"]
            assert lattice.shape==(receipt["tessa_mesh_candidate_face_count"],(n+1)*(n+2)//2,5)
            assert info["query_count"]==lattice.shape[0]*lattice.shape[1]
            assert info["logits_sha256"]==sha256(lattice.tobytes()).hexdigest()
            assert info["source_authority"] is False
        else:
            assert "tessa_candidate_surface_appearance_logits" not in archive.files
            assert "surface_appearance_lattice" not in receipt
    with np.load(io.BytesIO(cas.read_object(result["outputs"][1]))) as archive:
        assert archive["generated_rgba"].shape[1] == 6
        assert archive["generated_normals"].shape[1] == 6
        assert archive["generated_virtual_cameras"].shape == (1, 6, 13)



def _learned_tessa_candidate_for_cas():
    # An independently constructible typed candidate: valid indexed geometry,
    # not a source camera/ray, teacher state, or admitted canonical mesh.
    return RSSvNextStructuralMeshCandidate(
        topology_token_ids=(7, 8, 9),
        source_authority="LEARNED_PREDICTED_TOPOLOGY",
        topology_court=None,
        base_vertices_iris=torch.tensor([[
            [0., 0., 0.], [0.5, 0., 0.], [0., 0.5, 0.],
        ]]),
        rest_vertices_iris=torch.tensor([[
            [0., 0., 0.], [0.5, 0., 0.], [0., 0.5, 0.],
        ]]),
        faces=torch.tensor([[0, 1, 2]], dtype=torch.int64),
        vertex_component_ids=torch.zeros(3, dtype=torch.int64),
        face_component_ids=torch.zeros(1, dtype=torch.int64),
        local_features=torch.ones(1, 3, 8),
        normals=torch.ones(1, 3, 3),
        geometry={
            "unsigned_distance": torch.ones(1, 3),
            "sign_logit": torch.zeros(1, 3),
        },
        semantic_logits=torch.zeros(1, 3, 4),
        presentation_role_logits=torch.ones(1, 3, 2),
        presentation_role_schema_id="RealSaS.Test.UnqualifiedPresentation",
        affordance_logits=torch.zeros(1, 3, 5),
        graphics_logits=torch.zeros(1, 3, 5),
        static_quality_logits=torch.zeros(1, 3, 4),
    )


def test_raw_shape_axis_mira_abstain_is_explicit_not_fabricated():
    arrays, receipt = _raw_axis_mira_candidates_v1({
        "mesh_candidate": None,
        "control_status": "ABSTAIN_NO_VALID_PREDICTED_MESH",
    })
    assert arrays == {}
    assert receipt["axis_mira_control_events"] == []
    assert receipt["axis_mira_control_event_count"] == 0
    assert receipt["axis_mira_control_authority"] == "NO_CONTROL_CANDIDATE"
    with pytest.raises(RuntimeError, match="AXIS_CONTROL_WITHOUT_MESH"):
        _raw_axis_mira_candidates_v1({
            "mesh_candidate": None,
            "control_status": "UNQUALIFIED_AXISMIRA_CONTROL_CANDIDATE",
        })


def test_raw_shape_preserves_addressed_axis_event_and_mira_discrete_weights():
    from models.rss_vnext.dynamic_refinement import RSSvNextDynamicRefinementOutput
    from models.axis.rig_program_model_v6 import RigProgramEventV6, RigTokenKindV6
    mesh = _learned_tessa_candidate_for_cas()
    soft = torch.ones(1, 3, 1)
    delta = torch.zeros(1, 3, 3)
    dynamic = RSSvNextDynamicRefinementOutput(
        vertices=mesh.rest_vertices_iris,
        weights=soft,
        displacement=delta,
        weight_delta_logits=torch.zeros(1, 3, 1),
        readiness_logits=torch.zeros(1, 3, 4),
        source_mesh=mesh,
    )
    arrays, receipt = _raw_axis_mira_candidates_v1({
        "mesh_candidate": mesh,
        "control_status": "UNQUALIFIED_AXISMIRA_CONTROL_CANDIDATE",
        "control_event_proposal": [RigProgramEventV6(kind=RigTokenKindV6.BOS)],
        "dynamic_mesh_candidate": dynamic,
        "discrete_skin_weight_proposal": soft.clone(),
        "skin_joint_hidden_states": torch.zeros(1, 1, 8),
        "joint_valid_mask": torch.ones(1, 1, dtype=torch.bool),
    })
    assert receipt["axis_mira_control_event_count"] == 1
    assert receipt["axis_mira_control_events"][0]["kind"] == int(RigTokenKindV6.BOS)
    assert receipt["axis_mira_discrete_skin_candidate_present"] is True
    assert receipt["axis_mira_control_authority"] == (
        "LEARNED_CAUSAL_CONTROL_NOT_CANONICAL_RIG_SKIN"
    )
    with np.load(io.BytesIO(_tensor_archive(**arrays)), allow_pickle=False) as archive:
        assert archive["axis_mira_discrete_skin_weights"].shape == (1, 3, 1)
        assert archive["axis_mira_joint_valid_mask"].tolist() == [[1]]
        assert archive["axis_mira_dynamic_vertices"].shape == (1, 3, 3)


def test_raw_tessa_candidate_is_preserved_without_source_promotion():
    mesh = _learned_tessa_candidate_for_cas()
    proposal = {
        "structural_token_proposal": torch.tensor([[7, 8, 9]]),
        "mesh_status": "UNQUALIFIED_MESH_CANDIDATE",
        "mesh_candidate": mesh,
    }
    arrays, receipt = _tessa_candidate_tensors_v1(proposal)
    with np.load(io.BytesIO(_tensor_archive(**arrays))) as archive:
        assert archive["tessa_topology_token_ids"].tolist() == [[7, 8, 9]]
        assert archive["tessa_candidate_faces"].tolist() == [[0, 1, 2]]
        assert archive["tessa_candidate_vertex_components"].tolist() == [0, 0, 0]
        assert archive["tessa_candidate_rest_vertices"].shape == (1, 3, 3)
        assert archive["tessa_candidate_graphics_logits"].shape == (1, 3, 5)
        assert "source_ray_evidence" not in archive.files
    assert receipt["tessa_mesh_candidate_present"] is True
    assert receipt["tessa_mesh_candidate_vertex_count"] == 3
    assert receipt["tessa_mesh_candidate_face_count"] == 1
    assert receipt["tessa_mesh_candidate_authority"] == "UNQUALIFIED_LEARNED_PROPOSAL_ONLY"


def test_raw_tessa_abstain_retains_tokens_not_fabricated_faces():
    arrays, receipt = _tessa_candidate_tensors_v1({
        "structural_token_proposal": torch.tensor([[7, 8]]),
        "mesh_status": "ABSTAIN",
        "mesh_candidate": None,
    })
    assert set(arrays) == {"tessa_topology_token_ids"}
    assert receipt["tessa_token_count"] == 2
    assert receipt["tessa_mesh_candidate_present"] is False
    with pytest.raises(RuntimeError, match="STATUS_OR_CANDIDATE"):
        _tessa_candidate_tensors_v1({
            "structural_token_proposal": torch.tensor([[7, 8]]),
            "mesh_status": "UNQUALIFIED_MESH_CANDIDATE",
            "mesh_candidate": None,
        })


def test_raw_tessa_cannot_promote_qualified_mesh_or_add_source_rays():
    mesh = _learned_tessa_candidate_for_cas()
    original = {
        "structural_token_proposal": torch.tensor([[7, 8, 9]]),
        "mesh_status": "UNQUALIFIED_MESH_CANDIDATE",
        "mesh_candidate": mesh,
    }
    with pytest.raises(RuntimeError, match="PREMATURE_SOURCE_AUTHORITY"):
        _tessa_candidate_tensors_v1({
            **original, "mesh_candidate": replace(
                mesh, canonical_mesh_authority=True,
            ),
        })
    with pytest.raises(RuntimeError, match="PREMATURE_SOURCE_AUTHORITY"):
        _tessa_candidate_tensors_v1({
            **original, "structural_token_proposal": torch.tensor([[7, 8, 10]]),
        })

def test_raw_and_calibrated_sources_cannot_be_mixed_by_shape():
    cas = MemoryCAS()
    raw, _ = _source(cas)
    req = _shape_req(raw)
    req["input_artifacts"].append({
        "artifact_type": "RealSaS.RSSvNextTwoViewSource",
        "schema_version": "v1",
        **cas.put_bytes(b"forged-calibrated-source"),
    })
    with pytest.raises(RuntimeError, match="TWO_DIFFERENT_SOURCE_AUTHORITIES"):
        execute_rss_vnext_shape_capability_v4(
            req, read_object=cas.read_object, put_bytes=cas.put_bytes,
            test_vision_encoder_factory=lambda: object(),
        )



def test_raw_shape_rejects_extra_unrecognized_parent_before_loading():
    cas = MemoryCAS()
    raw, _ = _source(cas)
    req = _shape_req(raw)
    req["input_artifacts"].append({
        "artifact_type": "RealSaS.OtherSourceEvidence",
        "schema_version": "v1",
        **cas.put_bytes(b"not-an-original-source"),
    })
    with pytest.raises(RuntimeError, match="EXTRA_PARENT_NOT_SOURCE"):
        execute_rss_vnext_shape_capability_v4(
            req, read_object=cas.read_object,
            put_bytes=cas.put_bytes,
            test_vision_encoder_factory=lambda: object(),
        )

def test_raw_source_cas_tampering_is_rejected_before_checkpoint_loading():
    cas = MemoryCAS()
    raw, _ = _source(cas)
    req = _shape_req({**raw, "content_sha256": "0" * 64})
    with pytest.raises(RuntimeError, match="RAW_CAS_DRIFT"):
        execute_rss_vnext_shape_capability_v4(
            req, read_object=cas.read_object, put_bytes=cas.put_bytes,
            test_vision_encoder_factory=lambda: object(),
        )


def test_calibrated_source_delegates_to_exact_v3_path(monkeypatch):
    import compiler.rss_vnext.workers.rss_vnext_shape_executor_v4 as executor
    sentinel = {"capability_id": "product.shape", "status": "PASS", "outputs": []}
    calls = []

    def fake_v3(req, **kwargs):
        calls.append((req, kwargs))
        return sentinel

    monkeypatch.setattr(executor, "execute_rss_vnext_shape_capability_v3", fake_v3)
    cas = MemoryCAS()
    ref = {
        "artifact_type": "RealSaS.RSSvNextTwoViewSource",
        "schema_version": "v1",
        **cas.put_bytes(b"calibrated-by-another-admission-court"),
    }
    res = execute_rss_vnext_shape_capability_v4(
        _shape_req(ref), read_object=cas.read_object,
        put_bytes=cas.put_bytes, test_vision_encoder_factory=lambda: object(),
    )
    assert res is sentinel
    assert len(calls) == 1
    assert calls[0][0]["capability_metadata"]["executor_contract"] == (
        "RealSaS.ProductShapeInference.v3"
    )


def test_raw_shape_exports_dynamic_role_evidence_for_the_real_v4_rig_consumer():
    from types import SimpleNamespace
    from models.axis.rig_program_model_v6 import RigProgramEventV6,RigTokenKindV6
    from compiler.rss_vnext.core.rss_vnext_humanoid_rig_proposal_v2 import (
        validate_humanoid_rig_proposal_v2,
    )
    # Body role 1 lies after an independent auxiliary and a body helper.
    # Old locked-prefix export cannot express this valid physical tree.
    events=[RigProgramEventV6(RigTokenKindV6.BOS)]
    for parent,role in ((-1,0),(0,-1),(0,-1),(2,1)):
        events.append(RigProgramEventV6(
            RigTokenKindV6.JOINT,pointer_a=parent,pointer_b=role,
        ))
    proposal={
        "mesh_candidate":_learned_tessa_candidate_for_cas(),
        "control_status":"UNQUALIFIED_AXISMIRA_CONTROL_CANDIDATE",
        "control_event_proposal":events,
        "body_alignment_proposal":SimpleNamespace(
            template_sha256="a"*64,parents=(-1,0),
        ),
        "body_role_policy":"ROLE_ADDRESSED_DYNAMIC_GRAPH_V2",
        "auxiliary_joint_category_proposal":SimpleNamespace(
            category_logits=torch.zeros(1,4,3),
        ),
        "auxiliary_joint_category_taxonomy_sha256":"b"*64,
    }
    _,receipt=_raw_axis_mira_candidates_v1(proposal)
    p=receipt["raw_humanoid_rig_proposal"]
    assert p["schema"]=="BUSTED.HumanoidRigCandidateEvidence.v2"
    assert p["body_role_joint_indices"]==[0,3]
    assert p["body_joint_indices"]==[0,2,3]
    assert "body_template_parents" not in p
    validated=validate_humanoid_rig_proposal_v2(
        p,control_events=receipt["axis_mira_control_events"],
        expected_template_sha256="a"*64,expected_taxonomy_sha256="b"*64,
    )
    assert validated["body_joint_indices"]==(0,2,3)
    assert validated["product_admitted"] is False
    proposal["body_role_policy"]="UNSUPPORTED"
    with pytest.raises(RuntimeError,match="ROLE_POLICY_UNKNOWN"):
        _raw_axis_mira_candidates_v1(proposal)
