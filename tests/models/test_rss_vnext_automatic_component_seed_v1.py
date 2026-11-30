import pytest
import torch
import numpy as np
from models.rss_vnext.automatic_component_seed_v1 import select_component_inventory_v1,CLOSED,OPEN
from compiler.rss_vnext.workers.rss_vnext_mesh_executor_v3 import _validate_model_hybrid_m0_boundary_v1

def test_automatic_inventory_uses_only_confident_predicted_kind():
    logits=torch.tensor([[[9.,-9.,-9.],[-9.,9.,-9.],[-9.,-9.,9.]]])
    assert select_component_inventory_v1(logits)==((0,),(1,))
    assert select_component_inventory_v1(logits[:,[0,2]])==((0,),())
    assert select_component_inventory_v1(logits[:,[1,2]])==((),(0,))
    with pytest.raises(ValueError,match="UNCERTAIN"):
        select_component_inventory_v1(torch.zeros(1,2,3))
    with pytest.raises(ValueError,match="EMPTY"):
        select_component_inventory_v1(logits[:,2:])
    with pytest.raises(ValueError,match="CAPACITY"):
        select_component_inventory_v1(logits[:,1:2].expand(1,16,3))

def test_component_court_rechecks_closed_and_open_without_semantic_layers():
    tetra=np.array([[0,2,1],[0,3,2],[0,1,3],[1,2,3]])
    faces=np.concatenate([tetra,np.array([[4,5,6]])])
    ids=np.array([0,0,0,0,1,1,1])
    args=dict(original_faces=faces,original_vertex_components=ids,
        original_vertex_layers=ids,layer_count=2,component_inventory_mode=True)
    assert _validate_model_hybrid_m0_boundary_v1(**args,component_kinds=[CLOSED,OPEN])=={
        "closed":1,"open":1,"open_boundary_edges":3}
    with pytest.raises(RuntimeError,match="SIGNED_SHELL_OPEN"):
        _validate_model_hybrid_m0_boundary_v1(**args,component_kinds=[CLOSED,CLOSED])
    assert _validate_model_hybrid_m0_boundary_v1(
        original_faces=tetra,original_vertex_components=ids[:4],
        original_vertex_layers=ids[:4],layer_count=1,
        component_kinds=[CLOSED],component_inventory_mode=True,
    )["closed"]==1


def test_context_inventory_unknown_never_becomes_absence_or_open():
    from types import SimpleNamespace
    from models.rss_vnext.automatic_component_seed_v1 import propose_automatic_component_seed_v1
    from models.rss_vnext.component_conditioned_udf_v1 import KIND_UNKNOWN,KIND_OPEN
    scene=SimpleNamespace(scene_conditioning_authority="GENERATED_SIX_VIEW_SHARED_SCENE",camera_features=None)
    model=SimpleNamespace(cfg=SimpleNamespace(component_signed_field_enabled=True,component_context_sequence_enabled=True))
    model.propose_geometric_contexts_v1=lambda state,step_budget: SimpleNamespace(
        stopped=True,kinds=(KIND_UNKNOWN,KIND_OPEN),contexts=torch.zeros(1,2,8))
    with pytest.raises(ValueError,match="BUDGET_REQUIRED"):
        propose_automatic_component_seed_v1(model=model,state=scene,extractor=object())
    with pytest.raises(ValueError,match="UNKNOWN_KIND_ABSTAIN"):
        propose_automatic_component_seed_v1(model=model,state=scene,extractor=object(),context_step_budget=80)


def test_context_config_identity_matches_compiler_and_exact_legacy_defaults():
    from dataclasses import asdict,replace
    from hashlib import sha256
    import json
    from models.rss_vnext import RSSvNextConfig
    from models.rss_vnext.training_engine import architecture_digest
    from models.rss_vnext.model_config_archive_v1 import matches_model_config_digest_v1
    from models.rss_vnext.inference_checkpoint_v1 import _load_config
    cfg=replace(RSSvNextConfig.tiny_for_test(),component_signed_field_enabled=True)
    prior=asdict(cfg);prior.pop("component_context_sequence_enabled")
    prior.pop("axis_coordinate_policy");prior.pop("axis_root_policy")
    prior.pop("surface_base_color_enabled")  # absent in the actual pre-context ABI
    digest=sha256(json.dumps(prior,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()
    assert _load_config(prior)==cfg
    assert matches_model_config_digest_v1(cfg,digest)
    assert matches_model_config_digest_v1(cfg,architecture_digest(cfg))
    enabled=replace(cfg,component_context_sequence_enabled=True)
    assert not matches_model_config_digest_v1(enabled,digest)
    assert matches_model_config_digest_v1(enabled,architecture_digest(enabled))


def test_stop_terminated_inventory_and_compiler_above_256():
    from models.rss_vnext.automatic_component_seed_v1 import (
        AUTHORITY,CONTEXT_AUTHORITY,valid_component_inventory_addresses_v1,
    )
    n=301
    addresses=list(range(n-1,-1,-1))
    assert valid_component_inventory_addresses_v1(CONTEXT_AUTHORITY,addresses)
    assert not valid_component_inventory_addresses_v1(AUTHORITY,addresses)
    assert not valid_component_inventory_addresses_v1(CONTEXT_AUTHORITY,addresses[:-1])
    assert not valid_component_inventory_addresses_v1(CONTEXT_AUTHORITY,[0,0])
    faces=np.arange(3*n,dtype=np.int64).reshape(n,3)
    ids=np.repeat(np.arange(n,dtype=np.int64),3)
    args=dict(original_faces=faces,original_vertex_components=ids,original_vertex_layers=ids,
        layer_count=n,component_kinds=[OPEN]*n,component_inventory_mode=True)
    with pytest.raises(RuntimeError,match="KIND_DOMAIN"):
        _validate_model_hybrid_m0_boundary_v1(**args)
    assert _validate_model_hybrid_m0_boundary_v1(**args,variable_context_mode=True)=={
        "closed":0,"open":n,"open_boundary_edges":3*n}


def test_variable_context_extraction_assembles_all_predicted_addresses(monkeypatch):
    from types import SimpleNamespace
    from models.rss_vnext import automatic_component_seed_v1 as module
    from models.rss_vnext.component_conditioned_udf_v1 import KIND_OPEN
    from models.rss_vnext import component_context_sequence_v1 as context
    n=40
    planes=torch.zeros(1,3,8,4,4)
    state=SimpleNamespace(scene_conditioning_authority="GENERATED_SIX_VIEW_SHARED_SCENE",
                          camera_features=None,scene_triplanes=planes)
    model=SimpleNamespace(cfg=SimpleNamespace(component_signed_field_enabled=True,
        component_context_sequence_enabled=True),component_udf=object(),
        iris=SimpleNamespace(query=lambda scene,pts:{"H":pts}))
    model.propose_geometric_contexts_v1=lambda state,step_budget: SimpleNamespace(
        stopped=True,kinds=(KIND_OPEN,)*n,contexts=torch.arange(n,dtype=torch.float32)[None,:,None])
    monkeypatch.setattr(context,"query_component_context_field_v1",
        lambda decoder,h,contexts,index,signed=False: h[...,0].abs()+contexts[0,index,0]*.01)
    seen=[]
    def extract(*,scene_triplanes,query_unsigned_distance,**kwargs):
        i=len(seen);seen.append(float(query_unsigned_distance(torch.zeros(1,3))[0]))
        x=torch.tensor([[[0.,0.,0.],[.01,0.,0.],[0.,.01,0.]]])+i*.001
        return SimpleNamespace(xyz=x,faces=torch.tensor([[0,1,2]]),component_ids=torch.zeros(3,dtype=torch.long),
            scene_sha256=module.tensor_bytes_sha256_v1(planes),sampled_udf_sha256="%064x"%i,
            validate=lambda:None)
    monkeypatch.setattr(module,"extract_open_udf_surface_v1",extract)
    out=module.propose_automatic_component_seed_v1(model=model,state=state,extractor=object(),context_step_budget=41)
    out.seed.validate()
    assert out.authority==module.CONTEXT_AUTHORITY and out.slots==tuple(range(n))
    assert len(seen)==n and seen[-1]>seen[0]
    assert out.seed.vertex_component_ids.unique().numel()==n
    assert out.seed.face_component_ids.tolist()==list(range(n))
