"""Actual free-running inference route with controlled analytic UDF fixture.
No trained checkpoint or product approval claim.
"""
import pytest
import torch
from tests.models.test_rss_vnext_product_seeded_training_route_v1 import _scenario
from models.rss_vnext import global_udf_surface_candidate_v2 as geometry
from models.rss_vnext import global_udf_support_court_v2 as support
from models.rss_vnext.inference_evidence_export_v1 import export_inference_evidence_v1

def _kwargs(batch):
    return dict(generated_rgba=batch.product_generated_rgba,
        generated_cameras=batch.product_generated_cameras,
        generated_normals=batch.product_generated_normals,
        generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
        source_binding_sha256=batch.product_source_binding_sha256,
        global_udf_research_depth=3)

def test_geometry_first_route_reaches_live_tessa_no_slots(monkeypatch):
    net,batch,*_=_scenario(monkeypatch)
    net.eval()
    def no_slot(*a,**kw):raise AssertionError("old slot or FC path called")
    monkeypatch.setattr(net,"query_component_topology_kind_logits",no_slot)
    monkeypatch.setattr(net.fc_surface_bridge,"forward",no_slot)
    def fixture(*,model,state,depth):
        candidate=geometry.extract_global_udf_surface_v2(scene_triplanes=state.scene_triplanes,
            query_unsigned_distance=lambda x:(x[:,2]-.02).abs(),
            resolution=(8,8,8),query_chunk=256)
        return candidate,candidate.tessa_seed()
    monkeypatch.setattr(geometry,"propose_global_udf_seed_v2",fixture)
    calls=[]
    def accepted(**kw):
        calls.append(kw["faces"].clone())
        return dict(status="SAMPLED_AGREEMENT_ONLY",inventory_complete=False)
    monkeypatch.setattr(support,"audit_same_h_mesh_support_v2",accepted)
    result=net.propose_teacher_free(batch.rgba,None,**_kwargs(batch))
    assert result["mesh_status"]=="UNQUALIFIED_MESH_CANDIDATE",result["mesh_failure"]
    assert result["topology_candidate_abi"]=="RESEARCH_GLOBAL_UDF_SEEDED_MESH_V2"
    assert result["mesh_candidate"].mechanics_local_features is not None
    assert len(calls)==2
    assert "automatic_component_inventory" not in result
    assert result["global_udf_research_inventory"]["inventory_complete"] is False
    with pytest.raises(ValueError,match="RESEARCH_EXPORT_NOT_ADMITTED"):
        export_inference_evidence_v1(result,original_rgba=batch.rgba,
            original_camera_features=batch.camera_features,checkpoint_sha256="a"*64)

def test_geometry_route_abstains_instead_of_slot_fallback(monkeypatch):
    net,batch,*_=_scenario(monkeypatch)
    net.eval()
    def fail(**kw):raise ValueError("SYNTHETIC_BUDGET")
    monkeypatch.setattr(geometry,"propose_global_udf_seed_v2",fail)
    result=net.propose_teacher_free(batch.rgba,None,**_kwargs(batch))
    assert result["mesh_status"]=="ABSTAIN" and "SYNTHETIC_BUDGET" in result["mesh_failure"]
    assert result["mesh_candidate"] is None
    with pytest.raises(ValueError,match="EXCLUSIVE_GENERATED_SCENE"):
        net.propose_teacher_free(batch.rgba,None,flexicubes_extractor=object(),**_kwargs(batch))
