from dataclasses import replace
import pytest
import torch
from models.rss_vnext.native_material_training_v1 import FLOW_STAGE,configure_material_stage_v1,frozen_material_stage_state_sha256_v1
from models.rss_vnext.material_live_iris_v8 import (
    LiveIRISConditionV8,encode_live_iris_condition_v8,live_iris_native_target_digest_v8)
from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1,tensor_pin_v1
from models.rss_vnext.material_record_codec_v1 import MaterialRecordCodeV1
from models.rss_vnext.material_record_exchange_v1 import CoupledMaterialRecordLatentsV1
from models.rss_vnext.busted_humanoid_taxonomy_v2 import LABELS_V8,KINDS_V8,TAXONOMY_V8_SHA256
from tests.models.test_rss_vnext_material_domain_v1 import _case
from tests.models.test_rss_vnext_unified_character_model import model
from tests.models.test_rss_vnext_realsas_scene_conditioning_v1 import camera_bank


def test_live_iris_real_flow_graph_and_stationary_target_pin():
    old,_,_,_=_case()
    net=model(replace(old.cfg,tessa_surface_requirement="OPTIONAL_RESEARCH",
        humanoid_auxiliary_class_labels=LABELS_V8,humanoid_auxiliary_class_kinds=KINDS_V8,
        humanoid_auxiliary_taxonomy_sha256=TAXONOMY_V8_SHA256,
        material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        material_record_cell_spacing=.5,material_record_max_vertices=4,material_record_code_width=24))
    configure_material_stage_v1(net,FLOW_STAGE)
    # Explicit candidate scope only, not yet enabled in F16 sessions.
    net.iris.train();net.iris.requires_grad_(True)
    x=torch.rand(1,1,4,16,16);y=torch.rand(1,6,4,16,16)
    raw=LiveIRISConditionV8(x,y,camera_bank(6),torch.rand(1,6,3,16,16)*2-1,"a"*64,"b"*64)
    kw=dict(manifest="e"*64,source_key="actor",asset="d"*64)
    registry={"actor:live_iris_condition":raw.fields(**kw)}
    with pytest.raises(ValueError,match="SOURCE_HOLD"):
        encode_live_iris_condition_v8(net,replace(raw,generated_rgba=y*.5),registry=registry,**kw)
    state=encode_live_iris_condition_v8(net,raw,registry=registry,**kw)
    grid=torch.eye(4);grid[:3,:3]*=.5;grid[:3,3]=-.5
    p=MaterialShapeProposalV1(tensor_pin_v1(x[:,0]),"b"*40,"c"*64,"d"*64,3,
        torch.tensor([[0,0,0],[1,1,1]]),torch.randn(2,32),
        torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.]]),torch.tensor([[0,1,2]]),grid,torch.eye(4))
    domain=net.tessa.material_domain
    with pytest.raises(ValueError,match="CONDITION_PLANE_DOMAIN"):
        domain.record_flow_memory_v1(state,p)
    memory=domain.record_flow_memory_v1(state,p,live_h=True)
    flow=domain.flow
    s=torch.randn(2,flow.surface_width,requires_grad=True)
    a=torch.randn(1,2,flow.articulation_width,requires_grad=True)
    z=CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(flow.lattice[:2],s),a)
    native_before=live_iris_native_target_digest_v8(net)
    whole_before=frozen_material_stage_state_sha256_v1(net)
    opt=torch.optim.AdamW([v for v in net.parameters() if v.requires_grad],lr=1e-3)
    result=flow.loss(z,memory,generator=torch.Generator().manual_seed(7))
    result["loss"].backward()
    assert s.grad is None and a.grad is None
    assert all(v.grad is None for v in domain.record_codec.parameters())
    assert all(v.grad is None for v in net.axis.parameters())
    assert all(v.grad is None for v in net.mira.parameters())
    assert any(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0 for v in net.iris.parameters())
    opt.step()
    assert native_before==live_iris_native_target_digest_v8(net)
    assert whole_before!=frozen_material_stage_state_sha256_v1(net)
    after=encode_live_iris_condition_v8(net,raw,registry=registry,**kw)
    assert not torch.equal(after.scene_triplanes,state.scene_triplanes)
    assert raw.fields(**kw)==registry["actor:live_iris_condition"]
    with torch.no_grad():
        next(domain.record_codec.parameters()).add_(1.)
    assert native_before!=live_iris_native_target_digest_v8(net)
