import pytest
import torch
from tools.truth_foundry.native_mechanical_teacher_binding_v1 import (
    verify_native_skin_palette_v1,native_mechanical_support_v1,
)


def fixture():
    return dict(source_palette=[30,10,20],axis_nodes=[10,20,30],
        indptr=torch.tensor([0,2,3,5]),columns=torch.tensor([0,2,1,1,2]),
        weights=torch.tensor([.75,.25,1.,.5,.5]),
        native_skin=torch.tensor([[0.,.25,.75],[1.,0.,0.],[.5,.5,0.]]))


def test_native_palette_replay_permutation_without_weight_rewrite():
    kw=fixture(); x=kw["native_skin"].clone()
    assert verify_native_skin_palette_v1(**kw,chunk=1).tolist()==[2,0,1]
    torch.testing.assert_close(kw["native_skin"],x,atol=0,rtol=0)
    kw["native_skin"]=kw["native_skin"][:,[2,0,1]]
    with pytest.raises(ValueError,match="SKIN_REPLAY_HOLD"):
        verify_native_skin_palette_v1(**kw)


def test_native_palette_replay_rejects_unknown_rows_and_duplicate_columns():
    kw=fixture();kw["indptr"]=torch.tensor([0,0,3,5])
    with pytest.raises(ValueError,match="UNSUPPORTED_ROW"):
        verify_native_skin_palette_v1(**kw)
    kw=fixture();kw["columns"][1]=0
    with pytest.raises(ValueError,match="COLUMN_ORDER"):
        verify_native_skin_palette_v1(**kw)


def test_zero_direct_support_is_not_zero_subtree_and_chain_is_soft():
    v=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    w=torch.tensor([[0.,.25,.75],[0.,1.,0.],[0.,.5,.5]])
    s=native_mechanical_support_v1(vertices=v,faces=torch.tensor([[0,1,2]]),
                                   native_skin=w,parents=(-1,0,0))
    assert s["direct_skin_mass"][0]==0
    torch.testing.assert_close(s["subtree_skin_mass"][0],torch.tensor(1.,dtype=torch.double))
    assert s["graph_chain_ids"].tolist()==[0,1,2]
    torch.testing.assert_close(s["hard_chain_discarded_mass"],torch.tensor(.25,dtype=torch.double))


def test_existing_native_teacher_and_auxiliary_tuple_binding():
    from models.axis.rig_program_model_v6 import (
        AXISSequenceV6,AXISRigProgramConfigV6,RigProgramEventV6 as E,RigTokenKindV6 as K,
    )
    from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
    from models.rss_vnext.native_source_skin_field_v1 import SourceNativeR3SkinFieldTeacherV1
    from models.rss_vnext.training_engine import axis_teacher_sequence_sha256_v6
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import LABELS_V2
    from tools.truth_foundry.native_mechanical_teacher_binding_v1 import bind_reviewed_native_mechanics_v1
    parents=(-1,0,1,0,3)
    events=[E(K.BOS)]
    events.extend(E(K.JOINT,coord_indices=(128,128,128),pointer_a=p,
                    pointer_b=0 if i==0 else -1) for i,p in enumerate(parents))
    events.append(E(K.FRAMES_START))
    events.extend(E(K.FRAME,pointer_a=i,frame_6d=(1.,0.,0.,0.,1.,0.)) for i in range(5))
    events.extend([E(K.CONTROLS_START),E(K.CHAINS_START),
        E(K.CHAIN,pointer_a=0,pointer_b=2,pointer_c=0),
        E(K.CHAIN,pointer_a=0,pointer_b=4,pointer_c=1),
        E(K.CONSTRAINTS_START),E(K.ANCHORS_START),E(K.SKIN_START)])
    events.extend(E(K.SKIN_CODE,skin_code_id=0) for _ in range(10))
    events.append(E(K.EOS))
    seq=AXISSequenceV6.from_events(events,device=torch.device("cpu"))
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    witness=NativeFaceLayerSamplesV1(x,torch.tensor([[0,1,2]]),torch.tensor([0]),
        torch.tensor([0]),torch.tensor([0]),torch.tensor([[.25,.25,.5]]),"a"*64,"b"*64)
    skin=torch.tensor([[0.,1.,0.,0.,0.],[0.,0.,1.,0.,0.],[0.,0.,0.,0.,1.]])
    teacher=SourceNativeR3SkinFieldTeacherV1(witness,skin,"test",
        axis_teacher_sequence_sha256_v6(seq),"c"*64,torch.ones(1,dtype=torch.bool))
    kw=dict(teacher=teacher,sequence=seq,axis_config=AXISRigProgramConfigV6(scene_dim=8),
        manifest="d"*64,source_palette=[50,30,10,20,40],axis_nodes=[10,20,30,40,50],
        source_parent_nodes=[40,20,-1,10,10],indptr=torch.tensor([0,1,2,3]),
        columns=torch.tensor([3,1,0]),weights=torch.ones(3),role_nodes=[10]+[None]*18,
        reviewed_chains=[(10,30,0),(10,50,1)],
        auxiliary_review=[(20,"wing",0,"test wing"),(30,"wing",0,"test wing"),
                          (40,"tail",1,"test tail"),(50,"tail",1,"test tail")],
        vertex_labels=torch.tensor([LABELS_V2.index("wing")]*2+[LABELS_V2.index("tail")]),
        vertex_mask=torch.ones(3,dtype=torch.bool),auxiliary_receipt_key="test:aux")
    result=bind_reviewed_native_mechanics_v1(**kw)
    labels,mask,key=result["auxiliary_joint_owner_fields"]
    assert labels[0,0]==-1 and not mask[0,0] and key=="test:aux"
    assert mask.sum()==4 and result["declared_part_ids"].tolist()==[-1,0,0,1,1]
    assert result["teacher"].native_skin is skin and teacher.native_humanoid_labels is None
    assert result["teacher_admission"] is False
    # Independently reviewed AUX joint identity remains usable without a
    # source vertex category mask; predicted-only geometry context is intact.
    independent=bind_reviewed_native_mechanics_v1(**{**kw,"vertex_labels":None,"vertex_mask":None})
    assert independent["semantic_receipt_candidate_fields"] is None
    assert independent["auxiliary_joint_owner_fields"][1].sum()==4
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import LABELS_V8
    reviewed=bind_reviewed_native_mechanics_v1(**{**kw,"taxonomy_labels":LABELS_V8,
        "joint_function_review":[(10,"twist",True,"AUTHORED_AXIAL_ROTATION_DISTRIBUTION","a"*64),
                                 (10,"correction",True,"AUTHORED_POSE_DEPENDENT_CORRECTION","b"*64),
                                 (30,"muscle",False,"REVIEWED_COMPLETE_PREDICATE_ABSENCE","c"*64)]})
    functions=reviewed["joint_function_targets"]
    assert functions.known.sum()==3 and functions.present.sum()==2
    assert functions.present[0,0].tolist()==[True,True,False]
    fields=functions.receipt_fields(reviewed["teacher"],seq,manifest="d"*64)
    assert functions.admit(reviewed["teacher"],seq,manifest="d"*64,
        registry={"test:native_joint_functions":fields}) is functions
    with pytest.raises(ValueError,match="SOURCE_RECEIPT_HOLD"):
        functions.admit(reviewed["teacher"],seq,manifest="d"*64,registry={})
    with pytest.raises(ValueError,match="AUTHORED_EVIDENCE_REQUIRED"):
        bind_reviewed_native_mechanics_v1(**{**kw,"taxonomy_labels":LABELS_V8,
            "joint_function_review":[(20,"twist",True,"SOURCE_NAME_HINT","a"*64)]})
    assert "admission_status" not in result["auxiliary_receipt_candidate_fields"]
    with pytest.raises(ValueError,match="AUX_OWNERSHIP_HOLD"):
        bind_reviewed_native_mechanics_v1(**{**kw,"auxiliary_review":[(10,"wing",0,"shared host")]})
    with pytest.raises(ValueError,match="PART_CATEGORY_CONFLICT"):
        bind_reviewed_native_mechanics_v1(**{**kw,"auxiliary_review":[(20,"wing",0,"a"),(30,"tail",0,"b")]})


def test_translation_response_exact_p1_and_similarity():
    from tools.truth_foundry.native_mechanical_teacher_binding_v1 import native_joint_translation_response_v1
    v=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=torch.double)
    f=torch.tensor([[0,1,2]])
    w=torch.tensor([[0.,1.,0.],[0.,0.,1.],[0.,0.,1.]],dtype=torch.double)
    kw=dict(vertices=v,faces=f,native_skin=w,parents=(-1,0,0))
    r=native_joint_translation_response_v1(**kw)
    torch.testing.assert_close(r["translation_mean"],v.new_tensor([1,1/3,2/3]))
    torch.testing.assert_close(r["translation_rms"].square(),v.new_tensor([1,1/6,1/2]))
    assert r["complete_face_area_fraction"]==1.
    assert not r["legal_dof_qualified"] and not r["semantic_function_qualified"]
    R=v.new_tensor([[0,-1,0],[1,0,0],[0,0,1]])
    r2=native_joint_translation_response_v1(**{**kw,"vertices":7*v@R.T+13})
    torch.testing.assert_close(r2["translation_rms"],r["translation_rms"],atol=1e-12,rtol=0)
    r3=native_joint_translation_response_v1(**{**kw,"native_skin":w[:,[0,2,1]]})
    torch.testing.assert_close(r3["translation_rms"],r["translation_rms"][[0,2,1]])


def test_translation_response_withholds_missing_support_not_negative():
    from tools.truth_foundry.native_mechanical_teacher_binding_v1 import native_joint_translation_response_v1
    v=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]])
    f=torch.tensor([[0,1,2],[1,3,2]])
    w=torch.tensor([[0.,1.],[0.,1.],[0.,1.],[0.,0.]])
    r=native_joint_translation_response_v1(vertices=v,faces=f,native_skin=w,parents=(-1,0))
    assert r["complete_face_area_fraction"]==.5
    torch.testing.assert_close(r["translation_rms"],torch.ones(2,dtype=torch.double))
    r=native_joint_translation_response_v1(vertices=v,faces=f,native_skin=w*0,parents=(-1,0))
    assert r["complete_face_area_fraction"]==0. and r["translation_rms"] is None
