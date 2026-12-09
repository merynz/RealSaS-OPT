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


@pytest.mark.parametrize("native_only_graph",[False,True])
def test_live_iris_real_flow_graph_and_stationary_target_pin(native_only_graph):
    old,_,_,_=_case()
    capacity=dict(material_native_only_graph=True,
        control_max_seq=max(old.cfg.control_max_seq,old.cfg.control_max_pointer_entities*(2+old.cfg.skin_tokens_per_joint)+8),
        material_flow_hidden_dim=64,material_flow_layers=2,material_flow_heads=4,
        material_cell_mixture_components=16) if native_only_graph else {}
    net=model(replace(old.cfg,tessa_surface_requirement="OPTIONAL_RESEARCH",
        humanoid_auxiliary_class_labels=LABELS_V8,humanoid_auxiliary_class_kinds=KINDS_V8,
        humanoid_auxiliary_taxonomy_sha256=TAXONOMY_V8_SHA256,
        material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        material_record_cell_spacing=.5,material_record_max_vertices=4,material_record_code_width=24,
        **capacity))
    configure_material_stage_v1(net,FLOW_STAGE,live_iris=True)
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
    z=CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(torch.tensor([[0,0,0],[1,0,0]],dtype=torch.long),s),a)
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


def test_live_iris_f16_schedule_two_updates_and_resume(monkeypatch,tmp_path):
    # Synthetic native source and externally reviewed receipt fixture.
    # Only the F00/F08 actor binder is substituted; the F16 profile,
    # objective, actual native encoder, FLOW, optimizer and resume are real.
    from models.rss_vnext import native_material_training_v1 as n
    from models.rss_vnext.material_canonical_frame_v1 import (
        CanonicalProfileV1,SCALE_EDGES,calibrate_anatomical_frame_v1,CanonicalGridAdapterV1)
    from models.rss_vnext.native_canonical_record_geometry_v1 import NativeCanonicalRecordGeometryV1
    from models.rss_vnext.native_canonical_axis_v1 import NativeCanonicalAXISPayloadV1
    from models.rss_vnext.humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1
    from models.rss_vnext.training_engine import architecture_digest
    from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
    from tools.truth_foundry import native_factory_objective_v8 as f16
    from tools.truth_foundry.native_factory_training_session_v8 import (
        NativeFactoryTrainingPlanV8,NativeFactoryTrainingSessionV8)
    old,teacher,sequence,registry=_case(auxiliary=True)
    cfg=replace(old.cfg,tessa_surface_requirement="OPTIONAL_RESEARCH",
        humanoid_auxiliary_class_labels=LABELS_V8,humanoid_auxiliary_class_kinds=KINDS_V8,
        humanoid_auxiliary_taxonomy_sha256=TAXONOMY_V8_SHA256,
        material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        material_record_cell_spacing=.5,material_record_max_vertices=4,material_record_code_width=24)
    net=model(cfg)
    manifest="e"*64;key="qualified";w=teacher.source_face_witness
    profile=CanonicalProfileV1.provisional_a()
    frame=calibrate_anatomical_frame_v1(profile,profile.xyz,torch.ones(19,dtype=torch.bool),
        torch.ones(len(SCALE_EDGES),dtype=torch.bool))
    pivots,_=axis_joint_rest_from_sequence_v1(sequence,net.axis.config)
    bind=torch.eye(4).repeat(len(pivots),1,1);bind[:,:3,3]=pivots
    canonical=NativeCanonicalRecordGeometryV1(frame,bind,torch.linalg.inv(bind),w.vertices.clone(),
        teacher.native_skin_joint_order_sha256)
    adapter=CanonicalGridAdapterV1(torch.zeros(3,dtype=torch.double),4.,.8)
    canonical_axis=NativeCanonicalAXISPayloadV1(adapter,torch.empty(0,3),torch.empty(0,3),torch.empty(0,4))
    authority=dict(manifest=manifest,source_key=key)
    registry[key+":native_canonical_geometry"]=canonical.receipt_fields(w,teacher.native_skin,**authority)
    registry[key+":native_canonical_axis"]=canonical_axis.receipt_fields(sequence,net.axis.config,canonical,w,teacher.native_skin,**authority)
    registry[key+":material_codec"].update(n.material_teacher_fields_v1(net,teacher,sequence,manifest))
    base=dict(teacher=teacher,sequence=sequence,manifest=manifest,registry=registry,
        canonical=canonical,canonical_axis=canonical_axis)
    def trainer(net):
        configure_material_stage_v1(net,FLOW_STAGE,live_iris=True)
        return n.NativeMaterialTrainerV1(net,torch.optim.AdamW(
            [p for p in net.parameters() if p.requires_grad],lr=1.e-4),FLOW_STAGE,live_iris=True)
    tr=trainer(net)
    registry[key+":material_stationary_fsq"]=dict(n.material_stationary_fields_v1(net,teacher,sequence,manifest,
        canonical=canonical,canonical_axis=canonical_axis,registry=registry,native_target_only=True),
        max_admitted_source_codec_weight_tv=.1)
    x=torch.rand(1,1,4,16,16);y=torch.rand(1,6,4,16,16)
    raw=LiveIRISConditionV8(x,y,camera_bank(6),torch.rand(1,6,3,16,16)*2-1,"a"*64,"b"*64)
    registry[key+":live_iris_condition"]=raw.fields(manifest=manifest,source_key=key,asset=w.source_asset_sha256)
    grid=torch.eye(4);grid[:3,:3]*=.5;grid[:3,3]=-.5
    p=MaterialShapeProposalV1(tensor_pin_v1(x[:,0]),"b"*40,"c"*64,"d"*64,3,
        torch.tensor([[0,0,0],[1,1,1]]),torch.randn(2,32),
        torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.]]),torch.tensor([[0,1,2]]),grid,torch.eye(4))
    registry[key+":record_proposal"]=dict(n.record_proposal_source_fields_v1(x,p),
        upstream_execution_qualified=True,dataset_manifest_sha256=manifest,source_qualification_key=key)
    flow_fields=lambda net:n.material_flow_fields_v1(net,teacher,None,manifest,proposal=p,sequence=sequence,
        canonical=canonical,canonical_axis=canonical_axis,observation_grid_target=adapter,registry=registry,live_condition=raw)
    registry[key+":material_flow"]=flow_fields(net)
    monkeypatch.setattr(f16,"bind_factory_native_reconstruction_v1",lambda **kw:dict(base,registry=kw["registry"]))
    monkeypatch.setattr(f16,"bind_conditional_native_v8",lambda **kw:(kw["base"],None))
    candidate={"candidate_sha256":"c"*64}
    inputs=dict(live_condition=raw,proposal=p,observation_grid_target=adapter,seed=9)
    call=dict(candidate=candidate,manifest=manifest,registry=registry,stage=FLOW_STAGE,inputs=inputs)
    _,objective_profile=f16.bind_factory_objective_v8(model=net,**call)
    pin=digest_json(objective_profile)
    registry[key+":factory_objective:"+FLOW_STAGE]=dict(schema=f16.SCHEMA,profile_sha256=pin,
        dataset_manifest_sha256=manifest,independent_objective_input_review=True)
    plan=NativeFactoryTrainingPlanV8(manifest,architecture_digest(net.cfg),"d"*64,"f"*64,
        FLOW_STAGE,(pin,pin),live_iris=True)
    session=NativeFactoryTrainingSessionV8(tr,plan)
    with pytest.raises(ValueError,match="FRESH_SESSION_REQUIRED"):
        NativeFactoryTrainingSessionV8(tr,replace(plan,live_iris=False))
    original_native=live_iris_native_target_digest_v8(net)
    original_iris=frozen_material_stage_state_sha256_v1(net)
    step_args=dict(candidate=candidate,registry=registry,inputs=inputs)
    _,r=session.step(**step_args)
    assert r["optimizer_step_receipt"]["required_owner_gradient_norms"]["iris."]>0
    assert flow_fields(net)==registry[key+":material_flow"]
    assert live_iris_native_target_digest_v8(net)==original_native
    assert frozen_material_stage_state_sha256_v1(net)!=original_iris
    path=tmp_path/"live-iris.pt";sha=session.save(path)
    expected,_=session.step(**step_args)
    resumed=NativeFactoryTrainingSessionV8(trainer(model(cfg)),plan)
    assert resumed.restore(path,expected_sha256=sha)==1
    actual,_=resumed.step(**step_args)
    torch.testing.assert_close(actual["loss"],expected["loss"],rtol=0.,atol=0.)
    for k,v in net.state_dict().items():
        torch.testing.assert_close(resumed.trainer.model.state_dict()[k],v,rtol=0.,atol=0.)
    assert live_iris_native_target_digest_v8(resumed.trainer.model)==original_native
    with pytest.raises(ValueError,match="IMAGE_INPUT_FIELDS"):
        f16.bind_factory_objective_v8(model=net,**{**call,"inputs":{**inputs,"state":object()}})
    # H is now a different model output, but the historical raw FLOW row
    # and native target receipt must remain byte-for-byte valid.
    from models.rss_vnext.material_live_iris_v8 import (
        downstream_material_flow_condition_v8,FROZEN_DOWNSTREAM_POLICY_V8)
    from models.rss_vnext.material_observation_pose_v1 import (
        NativeObservationPoseTargetsV1,material_observation_pose_fields_v1)
    historical=dict(registry[key+":material_flow"])
    configure_material_stage_v1(net,n.OBSERVATION_POSE_STAGE)
    target=NativeObservationPoseTargetsV1(torch.eye(4).repeat(len(pivots),1,1),
        w.vertices.clone(),torch.ones(len(w.vertices),dtype=torch.bool),
        torch.ones(len(pivots),dtype=torch.bool),torch.zeros(len(pivots),dtype=torch.bool))
    args=dict(sequence=sequence,canonical=canonical,canonical_axis=canonical_axis,
        observation_grid_target=adapter,proposal=p,registry=registry,live_condition=raw)
    frozen,fields=downstream_material_flow_condition_v8(net,teacher,None,manifest,**args)
    assert fields["condition_execution_policy"]==FROZEN_DOWNSTREAM_POLICY_V8
    assert not frozen.local_features.requires_grad and not frozen.scene_triplanes.requires_grad
    observation=material_observation_pose_fields_v1(net,teacher,None,manifest,targets=target,**args)
    registry[key+":native_observation_pose"]=observation
    obs_call=dict(candidate=candidate,manifest=manifest,registry=registry,stage=n.OBSERVATION_POSE_STAGE,
        inputs=dict(live_condition=raw,proposal=p,observation_grid_target=adapter,targets=target))
    kw,profile=f16.bind_factory_objective_v8(model=net,**obs_call)
    assert kw["state"] is None and kw["live_condition"] is raw
    assert profile["stage_policy"]["condition_execution_policy"]==FROZEN_DOWNSTREAM_POLICY_V8
    assert registry[key+":material_flow"]==historical
    with pytest.raises(ValueError,match="RAW_CONDITION_REQUIRED"):
        downstream_material_flow_condition_v8(net,teacher,frozen,manifest,**args)
    with pytest.raises(ValueError,match="SOURCE_HOLD"):
        downstream_material_flow_condition_v8(net,teacher,None,manifest,**dict(args,
            live_condition=replace(raw,generated_normals=raw.generated_normals*.5)))
    with torch.no_grad():net.iris.view_bank.image_projection.weight.add_(.02)
    assert flow_fields(net)==historical
    with pytest.raises(ValueError,match="FACTORY_OBJECTIVE_OBSERVATION_HOLD"):
        f16.bind_factory_objective_v8(model=net,**obs_call)
    configure_material_stage_v1(net,n.EDIT_STAGE)
    fresh,newfields=downstream_material_flow_condition_v8(net,teacher,None,manifest,**args)
    assert newfields["condition_H_sha256"]!=fields["condition_H_sha256"] or newfields["condition_triplanes_sha256"]!=fields["condition_triplanes_sha256"]
    assert registry[key+":material_flow"]==historical
    assert not fresh.local_features.requires_grad


def test_frozen_recompute_uses_current_iris_not_stale_cache():
    from models.rss_vnext.material_live_iris_v8 import encode_frozen_iris_condition_v8
    old,_,_,_=_case()
    net=model(replace(old.cfg,tessa_surface_requirement="OPTIONAL_RESEARCH",
        humanoid_auxiliary_class_labels=LABELS_V8,humanoid_auxiliary_class_kinds=KINDS_V8,
        humanoid_auxiliary_taxonomy_sha256=TAXONOMY_V8_SHA256,
        material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        material_record_cell_spacing=.5,material_record_max_vertices=4,material_record_code_width=24))
    net.eval().requires_grad_(False)
    x=torch.rand(1,1,4,16,16);y=torch.rand(1,6,4,16,16)
    raw=LiveIRISConditionV8(x,y,camera_bank(6),torch.rand(1,6,3,16,16)*2-1,"a"*64,"b"*64)
    kw=dict(manifest="e"*64,source_key="actor",asset="d"*64)
    registry={"actor:live_iris_condition":raw.fields(**kw)}
    first=encode_frozen_iris_condition_v8(net,raw,registry=registry,**kw)
    with torch.no_grad():
        net.iris.view_bank.image_projection.weight.add_(.02)
    second=encode_frozen_iris_condition_v8(net,raw,registry=registry,**kw)
    assert not torch.equal(first.scene_triplanes,second.scene_triplanes)
    assert not second.local_features.requires_grad
    with pytest.raises(ValueError,match="SOURCE_HOLD"):
        encode_frozen_iris_condition_v8(net,replace(raw,generated_normals=raw.generated_normals*.5),registry=registry,**kw)
    net.iris.train()
    with pytest.raises(ValueError,match="EVAL_MODE"):
        encode_frozen_iris_condition_v8(net,raw,registry=registry,**kw)
