from dataclasses import asdict
from types import SimpleNamespace
import copy
import numpy as np
import pytest
import torch

from compiler.rss_vnext.workers.rss_vnext_final_record_archive_v1 import (
    SCHEMA,ABI,FINAL_SCHEMA,FIELDS,SURFACE_FIELDS,SEQ_FIELDS,PROPOSAL_FIELDS,PREFIX,
    FinalRecordReplayBudgetV1,_pack,_unpack,replay_final_record_archive_v1,
)
from compiler.rss_vnext.workers.rss_vnext_material_record_release_v1 import (
    CANONICAL_POLICY,RecordPointerCheckpointBindingV1,
)
from compiler.rss_vnext.workers.rss_vnext_material_record_replay_v1 import record_pointer_state_sha256_v1
from models.axis.rig_program_model_v6 import (
    AXISSequenceV6,AXISRigProgramConfigV6,RigTokenKindV6 as K,RigProgramEventV6 as E,
)
from models.rss_vnext.material_record_codec_v1 import MaterialOrientedPointerV1
from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1,tensor_pin_v1
from models.rss_vnext.material_record_edit_v1 import MaterialEditPlanV1,prepare_material_edit_v1
from models.rss_vnext.material_observation_anatomical_frame_v1 import ObservationAnatomicalFrameV1
from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1
from models.rss_vnext.humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1
from models.rss_vnext.attachment_face_correspondence_v1 import axis_sequence_digest_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json


def fixture():
    p=MaterialShapeProposalV1("a"*64,"b"*40,"c"*64,"d"*64,2,
        torch.tensor([[0,0,0]]),torch.zeros(1,32),
        torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.]]),
        torch.tensor([[0,1,2]]),torch.eye(4),torch.eye(4))
    h=torch.arange(24,dtype=torch.float32).reshape(3,8)
    frame=ObservationAnatomicalFrameV1(torch.zeros(3),torch.tensor(0.))
    plan=MaterialEditPlanV1();delta=torch.zeros(3,3)
    s=prepare_material_edit_v1(p,h,plan,delta_a=delta,record_capacity=4,
        max_vertices=20,max_faces=20,observation_frame=frame)
    cfg=AXISRigProgramConfigV6(scene_dim=8)
    seq=AXISSequenceV6.from_events([E(K.BOS),E(K.JOINT,coord_indices=(128,128,128),pointer_a=-1,pointer_b=0),
        E(K.FRAMES_START),E(K.FRAME,pointer_a=0,frame_6d=(1.,0.,0.,0.,1.,0.)),
        E(K.CONTROLS_START),E(K.CHAINS_START),E(K.CONSTRAINTS_START),E(K.ANCHORS_START),
        E(K.SKIN_START),E(K.SKIN_CODE,skin_code_id=0),E(K.SKIN_CODE,skin_code_id=0),E(K.EOS)],
        device=torch.device("cpu"))
    grid=CanonicalGridAdapterV1(torch.zeros(3,dtype=torch.double),1.,1.)
    q,_=axis_joint_rest_from_sequence_v1(seq,cfg);j=grid.to_anatomical(q).float()
    basis=torch.eye(3)[None];m=torch.eye(4)[None];obs=m.clone();obs[:,0,3]=.25
    x=s.bank.xyz.float()
    t=dict(reference_bank_xyz=s.bank.xyz,reference_bank_features=s.bank.features,
        record_features=s.bank.record_features,record_offsets=s.bank.offsets,vertex_lineage=s.vertex_lineage,
        face_lineage=s.face_lineage,original_corner_ids=s.original_corner_ids,faces=s.retained_faces,
        reference_xyz=x[None],bind_xyz=x,bind_joint_xyz=j,bind_joint_basis=basis,reference_joint_xyz=j,
        reference_basis=basis,skin=torch.ones(1,3,1),mira_context=h[None],
        mira_joint_hidden=torch.zeros(1,1,8),mira_normals=torch.tensor([[[0.,0.,1.]]]).expand(1,3,3).clone(),
        reference_replay_xyz=x,
        reference_skin_matrices=m,observation_xyz=x+torch.tensor([.25,0.,0.]),observation_matrices=obs,
        edit_delta=delta,frame_center=frame.center,frame_log_scale=frame.log_scale,axis_grid_center=grid.center,
        opened_count_logits=torch.zeros(1,4),opened_xyz=torch.zeros(1,4,3),
        opened_features=torch.zeros(1,4,8),opened_record_features=torch.zeros(1,8),
        **{"proposal_"+k:getattr(p,k) for k in PROPOSAL_FIELDS},
        **{"axis_"+k:getattr(seq,k) for k in SEQ_FIELDS})
    assert set(t)==FIELDS
    receipt=dict(schema=FINAL_SCHEMA,coordinate_space="ANATOMICAL_REFERENCE_V1",
        final_edit_selected=True,compiler_admission=False,original_observation_count=1,
        source_geometry_qualified=False,source_camera_calibrated=False,
        proposal_binding=p.binding_fields(),max_faces=20,max_candidate_faces=20,max_steps_per_owner=4,
        search_budget={"depth":1},realization_count=1,
        decision_trace=[dict(depth=0,choices=[{"kind":"KEEP"}],logits=[0.],selected_index=0)],
        actions=[],plan=asdict(plan),stop_reason="KEEP",
        axis_sequence_sha256=axis_sequence_digest_v1(seq))
    pointer=MaterialOrientedPointerV1(8).eval()
    binding=RecordPointerCheckpointBindingV1("e"*64,"f"*64,record_pointer_state_sha256_v1(pointer),pointer,CANONICAL_POLICY)
    budget=FinalRecordReplayBudgetV1(100000,20,20,4,80,16,20,4,4,20,4,.001,.001)
    return t,receipt,binding,budget,cfg


def replay(t,receipt,binding,budget,cfg):
    receipt=dict(receipt,surface_tensor_sha256={k:tensor_pin_v1(t[k]) for k in SURFACE_FIELDS},
                 edit_delta_sha256=tensor_pin_v1(t["edit_delta"]))
    arrays,meta=_pack(t,budget)
    envelope=dict(schema=SCHEMA,abi=ABI,producer_receipt=receipt,tensors=meta,
        axis_grid=dict(radius_inf=1.,fill=1.),checkpoint_sha256=binding.checkpoint_sha256)
    return replay_final_record_archive_v1(arrays,envelope,binding=binding,budget=budget,
        axis_config=cfg,source_rgba_sha256="a"*64,expected_archive_sha256=digest_json(envelope))


def test_final_record_independent_numeric_replay_and_no_admission():
    out=replay(*fixture())
    assert out["topology_transaction_replayed"] and out["bind_reference_observation_numeric_replayed"]
    assert out["reference_cycle"]==0 and out["rigid_local_offset"]==0
    assert not out["canonical_mesh_qualified"] and not out["fsq_independently_redecoded"]


def test_resealed_false_lineage_and_pose_still_fail():
    t,r,b,bu,c=fixture()
    t=dict(t,face_lineage=torch.tensor([[0,99]]))
    with pytest.raises(ValueError,match="FACE_LINEAGE_DRIFT"): replay(t,r,b,bu,c)
    t,r,b,bu,c=fixture()
    t=dict(t,observation_xyz=t["observation_xyz"]+.1)
    with pytest.raises(ValueError,match="OBSERVATION_LBS_DRIFT"): replay(t,r,b,bu,c)
    t,r,b,bu,c=fixture()
    t=dict(t,axis_grid_center=torch.ones(3,dtype=torch.double)*.1)
    with pytest.raises(ValueError,match="AXIS_PIVOT_DRIFT"): replay(t,r,b,bu,c)


def test_archive_exact_bfloat16_bytes_and_corruption():
    t,r,b,bu,c=fixture()
    t["opened_features"]=t["opened_features"].bfloat16()
    arrays,meta=_pack(t,bu)
    restored=_unpack(arrays,meta,bu)
    assert restored["opened_features"].dtype==torch.bfloat16
    assert tensor_pin_v1(restored["opened_features"])==tensor_pin_v1(t["opened_features"])
    arrays[PREFIX+"opened_features"][0]^=1
    with pytest.raises(ValueError,match="ARCHIVE_BYTES_DRIFT"): _unpack(arrays,meta,bu)


def test_grouped_add_then_edit_compiler_replays_pointer_before_displacement(monkeypatch):
    from models.rss_vnext.material_record_codec_v1 import OpenMaterialRecordsV1
    from models.rss_vnext.material_record_edit_v1 import apply_material_add_faces_v1
    from models.rss_vnext.material_record_edit_policy_v1 import MaterialEditChoiceV1
    t,r,b,bu,c=fixture()
    p=MaterialShapeProposalV1("a"*64,"b"*40,"c"*64,"d"*64,2,
        **{k:t["proposal_"+k] for k in PROPOSAL_FIELDS})
    h=t["reference_bank_features"];frame=ObservationAnatomicalFrameV1(t["frame_center"],t["frame_log_scale"])
    count=torch.zeros(3,4);count[:,0]=1.
    xyz=torch.zeros(3,4,3);xyz[:,0]=torch.tensor([[.1,.1,.5],[.4,.1,.5],[.1,.4,.5]])
    opened=OpenMaterialRecordsV1(count,xyz,torch.randn(3,4,8),torch.randn(3,8))
    plan=MaterialEditPlanV1(add_records=(0,1,2))
    add=asdict(MaterialEditChoiceV1("ADD",plan,(0,)))
    edit=asdict(MaterialEditChoiceV1("EDIT",edit_vertices=(5,)))
    s=prepare_material_edit_v1(p,h,plan,opened=opened,predicted_a_xyz=opened.realize().xyz,
        record_capacity=4,max_vertices=20,max_faces=20,observation_frame=frame)
    before=s.bank.xyz.clone()
    calls=[]
    def emit(self,bank,**kwargs):
        calls.append(bank.xyz.clone())
        torch.testing.assert_close(bank.xyz,before)
        return torch.tensor([[3,4,5]])
    # Synthetic pointer emission, actual archive transport and numeric replay.
    monkeypatch.setattr(MaterialOrientedPointerV1,"emit",emit)
    s=apply_material_add_faces_v1(s,b.pointer,(0,),max_candidate_faces=20,max_steps_per_owner=4,max_faces=20)
    post=torch.zeros_like(before);post[5,2]=.03
    x=before+post
    t.update(reference_bank_xyz=x,reference_bank_features=s.bank.features,
        record_features=s.bank.record_features,record_offsets=s.bank.offsets,vertex_lineage=s.vertex_lineage,
        face_lineage=s.face_lineage,original_corner_ids=s.original_corner_ids,faces=s.retained_faces,
        reference_xyz=x.float()[None],bind_xyz=x.float(),reference_replay_xyz=x.float(),
        observation_xyz=x.float()+torch.tensor([.25,0.,0.]),skin=torch.ones(1,6,1),
        mira_context=s.bank.features[None],mira_normals=torch.zeros(1,6,3),
        opened_count_logits=count,opened_xyz=xyz,opened_features=opened.features,
        opened_record_features=opened.record_features,post_add_delta=post)
    r.update(search_budget=dict(depth=2,max_add_group_records=3,continue_after_add=True),
        realization_count=3,decision_trace=[dict(depth=0,choices=[{"kind":"KEEP"},add],logits=[0.,1.],selected_index=1),
            dict(depth=1,choices=[{"kind":"KEEP"},edit],logits=[0.,1.],selected_index=1)],
        actions=[add,edit],plan=asdict(plan),stop_reason="DEPTH_LIMIT",max_delta=.1,
        post_add_delta_sha256=tensor_pin_v1(post))
    assert replay(t,r,b,bu,c)["topology_transaction_replayed"]
    assert len(calls)==2
    wrong=post.clone();wrong[4,0]=.01
    with pytest.raises(ValueError,match="POST_ADD_DELTA_SUPPORT_HOLD"):
        replay(dict(t,post_add_delta=wrong),dict(r,post_add_delta_sha256=tensor_pin_v1(wrong)),b,bu,c)


def test_general_transaction_archive_replays_each_intermediate_bank(monkeypatch):
    from dataclasses import replace
    from models.rss_vnext.material_record_codec_v1 import OpenMaterialRecordsV1
    from models.rss_vnext.material_record_edit_v1 import MaterialSplitV1
    from models.rss_vnext.material_record_edit_policy_v1 import MaterialEditChoiceV1
    from models.rss_vnext.material_edit_transaction_v8 import (
        POLICY,MaterialEditTransactionStateV8,apply_live_edit_v8,face_addresses_v8)
    t,r,b,bu,c=fixture();bu=replace(bu,max_actions=8)
    p=MaterialShapeProposalV1("a"*64,"b"*40,"c"*64,"d"*64,2,
        **{k:t["proposal_"+k] for k in PROPOSAL_FIELDS})
    h=t["reference_bank_features"];frame=ObservationAnatomicalFrameV1(t["frame_center"],t["frame_log_scale"])
    counts=torch.zeros(3,4);counts[:,0]=1.
    xyz=torch.zeros(3,4,3);xyz[:,0]=torch.tensor([[.2,.1,.3],[.4,.1,.3],[.1,.4,.3]])
    opened=OpenMaterialRecordsV1(counts,xyz,torch.randn(3,4,8),torch.randn(3,8))
    base=prepare_material_edit_v1(p,h,MaterialEditPlanV1(),record_capacity=4,max_vertices=20,max_faces=20,observation_frame=frame)
    actions=(MaterialEditChoiceV1("ADD",MaterialEditPlanV1(add_records=(0,)),(0,1)),
        MaterialEditChoiceV1("SPLIT",MaterialEditPlanV1(splits=(MaterialSplitV1(3,((-1,2),)),))),
        MaterialEditChoiceV1("EDIT",edit_vertices=(4,)),MaterialEditChoiceV1("ADD",add_faces=(0,)),
        MaterialEditChoiceV1("DELETE",MaterialEditPlanV1(delete_faces=(-1,))),
        MaterialEditChoiceV1("ADD",MaterialEditPlanV1(add_records=(1,2)),(0,)))
    packed=torch.tensor([[0.,0.,.04]])
    calls=[]
    def emit(self,bank,**kwargs):
        calls.append(bank.xyz.clone())
        if len(bank.xyz)==4:return torch.tensor([[1,0,3],[0,2,3]])
        if len(bank.xyz)==5:return torch.tensor([[2,1,4]])
        if len(bank.xyz)==7:return torch.tensor([[4,5,6]])
        raise AssertionError(len(bank.xyz))
    monkeypatch.setattr(MaterialOrientedPointerV1,"emit",emit)
    state=MaterialEditTransactionStateV8(base)
    for a in actions:
        state=apply_live_edit_v8(state,a,max_vertices=20,max_faces=20,max_delta=.1,
            opened=opened if a.plan.add_records else None,pointer=b.pointer if a.kind=="ADD" else None,
            displacement=packed if a.kind=="EDIT" else None,max_candidate_faces=20,max_steps_per_owner=4)
    s=state.surface;x=s.bank.xyz
    assert face_addresses_v8(s).tolist()==[0,-2,-3,-4]
    t.update(reference_bank_xyz=x,reference_bank_features=s.bank.features,record_features=s.bank.record_features,
        record_offsets=s.bank.offsets,vertex_lineage=s.vertex_lineage,face_lineage=s.face_lineage,
        original_corner_ids=s.original_corner_ids,faces=s.retained_faces,reference_xyz=x.float()[None],
        bind_xyz=x.float(),reference_replay_xyz=x.float(),observation_xyz=x.float()+torch.tensor([.25,0.,0.]),
        skin=torch.ones(1,len(x),1),mira_context=s.bank.features[None],mira_normals=torch.zeros(1,len(x),3),
        opened_count_logits=counts,opened_xyz=xyz,opened_features=opened.features,
        opened_record_features=opened.record_features,transaction_delta=packed)
    raw=[asdict(a) for a in actions]
    r.update(search_budget=dict(depth=len(raw),max_add_group_records=3,continue_after_add=True),
        realization_count=1+len(raw),decision_trace=[dict(depth=i,choices=[{"kind":"KEEP"},a],
            logits=[0.,1.],selected_index=1) for i,a in enumerate(raw)],actions=raw,
        plan=asdict(MaterialEditPlanV1()),stop_reason="DEPTH_LIMIT",max_delta=.1,
        edit_transaction_policy=POLICY,transaction_delta_sha256=tensor_pin_v1(packed),next_face_id=state.next_face_id)
    assert replay(t,r,b,bu,c)["topology_transaction_replayed"]
    assert len(calls)==6
    for a,z in zip(calls[:3],calls[3:]):torch.testing.assert_close(a,z)
    # Re-sealing final arrays cannot hide a changed intermediate edit.
    wrong=packed.clone();wrong[0,2]=.2
    with pytest.raises(ValueError,match="TRANSACTION_EDIT_DOMAIN"):
        replay(dict(t,transaction_delta=wrong),dict(r,transaction_delta_sha256=tensor_pin_v1(wrong)),b,bu,c)
    with pytest.raises(ValueError,match="TRANSACTION_CLOCK_DRIFT"):
        replay(t,dict(r,next_face_id=99),b,bu,c)


def test_retirement_archive_preserves_deleted_history_and_dense_final_carrier(monkeypatch):
    from models.rss_vnext.material_edit_transaction_v8 import (
        RETIREMENT_POLICY,MaterialEditTransactionStateV8,apply_live_edit_v8,project_live_surface_v8)
    from models.rss_vnext.material_record_codec_v1 import OpenMaterialRecordsV1
    from models.rss_vnext.material_record_edit_policy_v1 import MaterialEditChoiceV1
    from dataclasses import replace
    t,r,b,bu,c=fixture();bu=replace(bu,max_candidate_slots=24)
    p=MaterialShapeProposalV1("a"*64,"b"*40,"c"*64,"d"*64,2,**{k:t["proposal_"+k] for k in PROPOSAL_FIELDS})
    h=t["reference_bank_features"];frame=ObservationAnatomicalFrameV1(t["frame_center"],t["frame_log_scale"])
    counts=torch.zeros(6,4);counts[:,0]=1.
    xyz=torch.zeros(6,4,3);xyz[:,0]=torch.tensor([[.2,.1,.3],[.4,.1,.3],[.1,.4,.3],
                                                [.2,.1,.6],[.4,.1,.6],[.1,.4,.6]])
    opened=OpenMaterialRecordsV1(counts,xyz,torch.randn(6,4,8),torch.randn(6,8))
    base=prepare_material_edit_v1(p,h,MaterialEditPlanV1(),record_capacity=4,max_vertices=20,max_faces=20,observation_frame=frame)
    actions=(MaterialEditChoiceV1("ADD",MaterialEditPlanV1(add_records=(0,1,2)),(0,)),
        MaterialEditChoiceV1("DELETE",MaterialEditPlanV1(delete_faces=(-1,))),
        MaterialEditChoiceV1("ADD",MaterialEditPlanV1(add_records=(3,4,5)),(0,)))
    calls=[]
    def emit(self,bank,**kwargs):
        calls.append(bank.xyz.clone())
        assert len(bank.xyz)==6
        return torch.tensor([[3,4,5]])
    monkeypatch.setattr(MaterialOrientedPointerV1,"emit",emit)
    state=MaterialEditTransactionStateV8(base,allow_retirement=True)
    for action in actions:
        state=apply_live_edit_v8(state,action,max_vertices=20,max_faces=20,max_delta=.1,
            opened=opened if action.kind=="ADD" else None,pointer=b.pointer if action.kind=="ADD" else None,
            max_candidate_faces=20,max_steps_per_owner=4)
    s,ids=project_live_surface_v8(state.surface);x=s.bank.xyz
    ledger=dict(ledger_features=state.surface.bank.features,ledger_vertex_lineage=state.surface.vertex_lineage,live_vertex_ids=ids)
    t.update(reference_bank_xyz=x,reference_bank_features=s.bank.features,record_features=s.bank.record_features,
        record_offsets=s.bank.offsets,vertex_lineage=s.vertex_lineage,face_lineage=s.face_lineage,
        original_corner_ids=s.original_corner_ids,faces=s.retained_faces,reference_xyz=x.float()[None],
        bind_xyz=x.float(),reference_replay_xyz=x.float(),observation_xyz=x.float()+torch.tensor([.25,0.,0.]),
        skin=torch.ones(1,len(x),1),mira_context=s.bank.features[None],mira_normals=torch.zeros(1,len(x),3),
        opened_count_logits=counts,opened_xyz=xyz,opened_features=opened.features,
        opened_record_features=opened.record_features,transaction_delta=torch.empty(0,3),**ledger)
    raw=[asdict(action) for action in actions]
    r.update(search_budget=dict(depth=3,max_add_group_records=3,continue_after_add=True),realization_count=4,
        decision_trace=[dict(depth=i,choices=[{"kind":"KEEP"},action],logits=[0.,1.],selected_index=1)
                        for i,action in enumerate(raw)],actions=raw,plan=asdict(MaterialEditPlanV1()),
        stop_reason="DEPTH_LIMIT",max_delta=.1,edit_transaction_policy=RETIREMENT_POLICY,
        next_face_id=state.next_face_id,transaction_delta_sha256=tensor_pin_v1(t["transaction_delta"]),
        transaction_ledger_sha256={k:tensor_pin_v1(v) for k,v in ledger.items()})
    assert replay(t,r,b,bu,c)["topology_transaction_replayed"]
    assert len(calls)==4
    for a,z in zip(calls[:2],calls[2:]):torch.testing.assert_close(a,z)
    wrong=ids.clone();wrong[-1]=5
    with pytest.raises(ValueError,match="RETIREMENT_LIVE_IDS_DRIFT"):
        replay(dict(t,live_vertex_ids=wrong),dict(r,transaction_ledger_sha256={
            **r["transaction_ledger_sha256"],"live_vertex_ids":tensor_pin_v1(wrong)}),b,bu,c)
