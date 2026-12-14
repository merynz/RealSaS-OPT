from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
import pytest
import torch

import models.rss_vnext.material_single_reference_inference_v1 as owner
from models.rss_vnext.material_record_condition_v1 import tensor_pin_v1
from models.rss_vnext.realsas_native_stage_b_reference_v1 import NativeStageBReferenceV1
from models.rss_vnext.trellis2_shape_runtime_v1 import TrellisShapeRuntimeV1
from models.rss_vnext.trellis2_shape_producer_v1 import TrellisShapeRequestV1


def test_single_reference_dispatch_calls_existing_owners(monkeypatch):
    # This is a routing test, not trained-model or CUDA evidence.
    original=torch.zeros(1,4,16,16);original[:,0]=.2;original[:,3]=1
    canonical=original.clone();canonical[:,3,:4]=0
    source_pin=tensor_pin_v1(original)
    seen=[]
    b=NativeStageBReferenceV1(SimpleNamespace(_execution_device="cpu"),(),"a"*64)
    t=TrellisShapeRuntimeV1(None,Path("."),"c"*64)
    req=TrellisShapeRequestV1("c"*64,"a"*64,torch.eye(4),"512",1,100,100,100)
    from models.rss_vnext.realsas_virtual_camera_policy_v1 import target_canonical_and_six_cameras_v1
    from models.rss_vnext.realsas_native_stage_b_reference_v1 import VIEWS
    from models.rss_vnext.realsas_scene_conditioning_v1 import H_VIEW_NAMES
    _,h_cameras=target_canonical_and_six_cameras_v1(1)
    cam=h_cameras[:,[H_VIEW_NAMES.index(v) for v in VIEWS]].contiguous()
    def sample(self,rgb,*,generator):
        seen.append("B")
        assert torch.equal(rgb,canonical[:,:3]*canonical[:,3:4]+(1-canonical[:,3:4]))
        return tuple((torch.full((1,6,3,16,16),.5),torch.zeros(1,6,3,16,16)) for _ in range(3))
    monkeypatch.setattr(NativeStageBReferenceV1,"sample_reference",sample)
    p=SimpleNamespace(source_rgba_sha256=source_pin,binding_fields=lambda:{"proposal":"x"})
    def produce(self,**kw):
        seen.append("TRELLIS")
        assert torch.equal(kw["original_rgba"],original)
        assert torch.equal(kw["predicted_canonical_rgba"],canonical)
        return SimpleNamespace(proposal=p,execution_fields=dict(
            canonical_rgba_sha256=tensor_pin_v1(canonical),canonical_generator_sha256="a"*64,
            upstream_execution_qualified=False,proposal_binding=p.binding_fields()))
    monkeypatch.setattr(TrellisShapeRuntimeV1,"produce",produce)
    def encode(x,c,**kw):
        seen.append("H")
        assert c is None and x.shape==(1,1,4,16,16)
        assert kw["generated_rgba"].shape==(1,6,4,16,16)
        return SimpleNamespace(observed_rgba=x,camera_features=None,scene_triplanes=torch.zeros(1))
    xyz=torch.zeros(3,3);hard=torch.ones(1,3,1)
    def bootstrap(state,proposal,**kw):
        seen.append("FLOW_AXISMIRA")
        assert proposal is p and "joint_count" not in kw
        return dict(condition_memory=torch.zeros(1),mechanics={"hard":hard},
            reference_view=SimpleNamespace(xyz=xyz[None]),bind_relation=SimpleNamespace(xyz=xyz),
            bind_faces=torch.tensor([[0,1,2]]))
    def observation(*args,**kw):
        seen.append("POSE")
        return SimpleNamespace(xyz=xyz,matrices=torch.eye(4)[None])
    monkeypatch.setattr(owner,"predict_v8_observation_pose_v1",observation)
    monkeypatch.setattr(owner,"replay_v8_observation_pose_v1",lambda *args:xyz)
    m=SimpleNamespace(training=False,cfg=SimpleNamespace(material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"),
        tessa=SimpleNamespace(material_domain=SimpleNamespace(record_codec=SimpleNamespace(
            policy=SimpleNamespace(coordinate_space="ANATOMICAL_REFERENCE_V1")))),
        encode_generated_multiview=encode,propose_record_bind_mechanics_v1=bootstrap)
    kw=dict(original_rgba=original,predicted_canonical_rgba=canonical,
        stage_a_checkpoint_sha256="a"*64,stage_b_checkpoint_sha256="b"*64,
        canonicalization_policy_sha256="d"*64,source_binding_sha256="e"*64,
        stage_b=b,virtual_cameras=cam,camera_frame_evidence_sha256="f"*64,
        trellis_runtime=t,trellis_request=req,budget=owner.SingleReferenceRecordBudgetV1(1,2,3,20,8,100,.01,.01),
        executable_constraint_operators=())
    out=owner.propose_single_reference_record_v1(m,**kw)
    assert seen==["B","H","TRELLIS","FLOW_AXISMIRA","POSE"]
    assert out["receipt"]["original_observation_count"]==1
    assert [r["level"] for r in out["receipt"]["stage_b_levels"]]==[0,1,2]
    assert out["receipt"]["final_edit_selected"] is False
    assert out["mesh_candidate"] is None and not out["receipt"]["compiler_admission"]
    with pytest.raises(ValueError,match="ORIGINAL_RGBA_DOMAIN"):
        owner.propose_single_reference_record_v1(m,**{**kw,"original_rgba":original[:,None].expand(-1,2,-1,-1,-1)})
    with pytest.raises(ValueError,match="CANONICAL_ALPHA_HOLD"):
        owner.propose_single_reference_record_v1(m,**{**kw,"predicted_canonical_rgba":original})
    with pytest.raises(ValueError,match="RUNTIME_BINDING"):
        owner.propose_single_reference_record_v1(m,**{**kw,"trellis_request":replace(req,canonical_generator_sha256="9"*64)})


def test_finalization_uses_selected_surface_and_never_native_cost(monkeypatch):
    from models.rss_vnext import native_material_training_v1 as training
    from models.rss_vnext import material_bind_relation_v1 as relation
    from models.rss_vnext import attachment_face_correspondence_v1 as correspondence
    from models.rss_vnext.material_record_search_v1 import MaterialEditSearchBudgetV1, MaterialEditInferenceV1, MaterialEditContinuationV1
    from models.rss_vnext.material_record_edit_v1 import MaterialEditPlanV1
    from models.rss_vnext.material_record_codec_v1 import RealizedMaterialRecordsV1
    from models.rss_vnext.material_record_edit_v1 import MaterialEditSurfaceV1
    xyz=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=torch.tensor([[0,1,2]]); h=torch.zeros(3,8)
    bind=SimpleNamespace(xyz=xyz,joint_xyz=xyz[:1],joint_basis=torch.eye(3)[None])
    matrices=torch.eye(4)[None]; hard=torch.ones(1,3,1); memory=torch.zeros(1,2,8)
    mechanics=dict(joint_xyz=xyz[:1],hard=hard,parents=(-1,),seq=object(),
        context=h[None],joints=torch.zeros(1,1,8),normals=torch.zeros_like(xyz)[None])
    state=SimpleNamespace(observed_rgba=torch.zeros(1,1,4,16,16))
    proposal=SimpleNamespace(binding_fields=lambda:{"test":"source"})
    bootstrap=dict(state=state,reference_view=SimpleNamespace(xyz=xyz[None]),
        bind_relation=bind,bind_faces=f,mechanics=mechanics,condition_memory=memory)
    from models.rss_vnext.realsas_scene_conditioning_v1 import (NativeStageBConditioningBankV1,
        transport_native_stage_b_levels_v1,native_stage_b_level_receipts_v1)
    rgb=torch.zeros(1,6,3,16,16);cam=torch.zeros(1,6,13)
    levels=transport_native_stage_b_levels_v1(tuple(NativeStageBConditioningBankV1(rgb,rgb,cam,"a"*64,level=i) for i in range(3)))
    receipt=dict(schema="RSSvNext.SingleReferenceRecordBootstrap.v2",original_observation_count=1,
        stage_b_levels=native_stage_b_level_receipts_v1(levels),
        compiler_admission=False,final_edit_selected=False,
        original_rgba_sha256=tensor_pin_v1(state.observed_rgba[:,0]),
        trellis_proposal_binding=proposal.binding_fields(),
        reference_xyz_sha256=tensor_pin_v1(xyz[None]),bind_xyz_sha256=tensor_pin_v1(xyz),
        faces_sha256=tensor_pin_v1(f),hard_skin_sha256=tensor_pin_v1(hard),
        condition_memory_sha256=tensor_pin_v1(memory))
    candidate=dict(authority="UNQUALIFIED_SINGLE_REFERENCE_RECORD_BOOTSTRAP",
        state=state,upstream=SimpleNamespace(proposal=proposal),bootstrap=bootstrap,receipt=receipt,
        generated_level_banks=levels)
    bank=RealizedMaterialRecordsV1(xyz,h,h[:1],torch.tensor([0,3]))
    surface=MaterialEditSurfaceV1(bank,f,torch.tensor([[0,0,-1],[0,1,-1],[0,2,-1]]),
        torch.tensor([[0,0]]),torch.tensor([[0,1,2]]),xyz.new_empty(0,3),"ANATOMICAL_REFERENCE_V1")
    selected=MaterialEditContinuationV1(MaterialEditPlanV1(),torch.zeros_like(xyz),surface)
    decision=MaterialEditInferenceV1(selected,({"selected_index":0,"logits":[0.]},),1,"KEEP")
    outcome=dict(surface=surface,faces=f,mechanics=mechanics,bind_relation=bind,
        reference_view=bootstrap["reference_view"],reference_basis=torch.eye(3)[None],
        canonical_xyz=xyz,canonical_skin_matrices=matrices,condition_memory=memory)
    errors=dict(reference_cycle=torch.tensor(0.),rigid_local_offset=torch.tensor(0.))
    seen=[]
    def search(model,s,p,b,choices,**kw):
        seen.append("SELECT_AND_REEVALUATE")
        assert s is state and p is proposal and b is bootstrap and choices is None
        assert kw["inference_only"] is True and "cost_fn" not in kw and "cost_weights" not in kw
        return decision,(outcome,)
    monkeypatch.setattr(training,"evaluate_record_edit_alternatives_v1",search)
    monkeypatch.setattr(relation,"require_generated_bind_replay_v1",lambda *a,**k:(xyz,matrices,errors))
    monkeypatch.setattr(correspondence,"axis_sequence_digest_v1",lambda _: "a"*64)
    monkeypatch.setattr(owner,"predict_v8_observation_pose_v1",lambda *a,**k:SimpleNamespace(xyz=xyz,matrices=matrices))
    monkeypatch.setattr(owner,"replay_v8_observation_pose_v1",lambda *a:xyz)
    m=SimpleNamespace(training=False,cfg=SimpleNamespace(material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"))
    kw=dict(search_budget=MaterialEditSearchBudgetV1(1,0,1,8,8),max_choices=4,max_delta=.01,
        max_faces=8,max_candidate_faces=8,max_steps_per_owner=4,reference_cycle_limit=.01,
        rigid_local_offset_limit=.01,executable_constraint_operators=())
    final=owner.finalize_single_reference_record_v1(m,candidate,**kw)
    assert seen==["SELECT_AND_REEVALUATE"] and final["surface"] is surface
    assert final["receipt"]["final_edit_selected"] and final["receipt"]["stop_reason"]=="KEEP"
    assert final["receipt"]["surface_tensor_sha256"]["vertex_lineage"]==tensor_pin_v1(surface.vertex_lineage)
    assert final["mesh_candidate"] is None and not final["receipt"]["compiler_admission"]
    receipt["condition_memory_sha256"]="b"*64
    with pytest.raises(ValueError,match="PARENT_DRIFT"):
        owner.finalize_single_reference_record_v1(m,candidate,**kw)
