import pytest
import torch

from tools.truth_foundry.native_factory_actor_v1 import (
    bind_factory_reference_batches_v1,derive_factory_canonical_axis_v1,
    bind_factory_native_reconstruction_v1,SCHEMA,
)
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.realsas_native_stage_b_trainer_v1 import NativeStageBBatchV1
from models.rss_vnext.realsas_native_stage_b_reference_v1 import native_bank_digest
from tests.models.test_rss_vnext_native_stage_b_reference_v1 import fixture_bank
from tests.models.test_rss_vnext_native_canonical_record_geometry_v1 import fixture


def test_reference_batch_binder_uses_existing_stage_b_court():
    registry,tensors=fixture_bank()
    batch=NativeStageBBatchV1(key="all",**tensors)
    kw=dict(manifest="a"*64,registry=registry,source_asset_sha256="a"*64,
            reference_program_sha256="a"*64,stage_b=[batch])
    r=bind_factory_reference_batches_v1(**kw)
    assert r["stage_b_by_level"][0] is batch
    assert r["stage_a"] is None and not r["optimizer_started"]
    with pytest.raises(ValueError,match="SOURCE_DRIFT"):
        bind_factory_reference_batches_v1(**{**kw,"reference_program_sha256":"b"*64})
    with pytest.raises(ValueError,match="DUPLICATE"):
        bind_factory_reference_batches_v1(**{**kw,"stage_b":[batch,batch]})


def test_reference_batch_binder_rejects_foreign_canonical_state():
    from models.rss_vnext.realsas_single_reference_stage_a_v1 import SingleReferenceSourceBatchV1
    from models.rss_vnext.realsas_stageab_source_court_v2 import (
        SCHEMA as A_SCHEMA,SINGLE_A,POSE_POLICY,AUTHORITY,source_stageab_tensor_digests_v2,
    )
    reg,t=fixture_bank()
    a=SingleReferenceSourceBatchV1(torch.ones(1,4,8,8),torch.ones(1,4,8,8),
        torch.ones(1,1,8,8),torch.ones(1,1,8,8),"stage-a")
    row={k:"a"*64 for k in ("source_pose_state_sha256","canonical_pose_state_sha256",
        "canonical_state_sha256","native_rig_binding_sha256","canonical_pose_program_sha256",
        "source_render_recipe_sha256","canonical_render_recipe_sha256",
        "stage_a_pretrained_graph_sha256","source_asset_sha256","native_source_receipt_sha256")}
    row.update(schema=A_SCHEMA,admission_status=AUTHORITY,stage=SINGLE_A,
        dataset_manifest_sha256="a"*64,source_render_qualification_key="stage-a",
        generated_model_prediction_as_teacher=False,source_3d_renders_independently_audited=True,
        original_observed_view_count=1,canonical_reference_count=1,split="TRAIN",
        pose_policy=POSE_POLICY,canonical_pose_kind="A_POSE",source_pose_independently_replayed=True,
        canonical_pose_independently_replayed=True,same_native_rig_and_actor_independently_verified=True,
        source_appearance_independently_reviewed=True,source_back_used_as_student_input=False,
        source_missing_geometry_synthesized_as_truth=False,source_pose_used_as_student_metadata=False,
        source_to_canonical_pose_relation="CANONICAL_IDENTITY",
        source_to_canonical_pose_relation_independently_verified=True,
        **source_stageab_tensor_digests_v2(SINGLE_A,a))
    reg["stage-a"]=row
    kw=dict(manifest="a"*64,registry=reg,source_asset_sha256="a"*64,reference_program_sha256="a"*64,
        stage_a=a,stage_b=[NativeStageBBatchV1(key="all",**t)])
    r=bind_factory_reference_batches_v1(**kw)
    assert r["stage_a"] is a and len(r["stage_b_by_level"])==1
    row["canonical_state_sha256"]="b"*64
    with pytest.raises(ValueError,match="CANONICAL_JOIN_DRIFT"):
        bind_factory_reference_batches_v1(**kw)


def test_f11_candidate_derivation_does_not_change_causal_addresses():
    from models.axis.rig_program_model_v6 import (
        AXISSequenceV6,AXISRigProgramConfigV6,RigProgramEventV6 as E,RigTokenKindV6 as K,
    )
    from models.rss_vnext.native_canonical_axis_v1 import NativeCanonicalAXISPayloadV1
    from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1
    from models.rss_vnext.native_source_skin_field_v1 import SourceNativeR3SkinFieldTeacherV1
    from models.rss_vnext.training_engine import axis_teacher_sequence_sha256_v6
    w,s,g,a=fixture()
    seq=AXISSequenceV6.from_events([E(K.BOS),E(K.JOINT,coord_indices=(128,128,128),pointer_a=-1,pointer_b=0),
        E(K.FRAMES_START),E(K.FRAME,pointer_a=0,frame_6d=(1.,0.,0.,0.,1.,0.)),
        E(K.CONTROLS_START),E(K.CHAINS_START),E(K.CONSTRAINTS_START),E(K.ANCHORS_START),
        E(K.SKIN_START),E(K.SKIN_CODE,skin_code_id=0),E(K.SKIN_CODE,skin_code_id=0),E(K.EOS)],
        device=torch.device("cpu"))
    teacher=SourceNativeR3SkinFieldTeacherV1(w,s,"fixture",axis_teacher_sequence_sha256_v6(seq),
        g.native_joint_order_sha256,torch.ones(1,dtype=torch.bool))
    adapter=CanonicalGridAdapterV1(torch.tensor([2.5,.5,0.],dtype=torch.double),1.,.95)
    axis=NativeCanonicalAXISPayloadV1(adapter,torch.empty(0,3),torch.empty(0,3),torch.empty(0,4))
    derived=derive_factory_canonical_axis_v1(canonical=g,canonical_axis=axis,teacher=teacher,
        sequence=seq,axis_config=AXISRigProgramConfigV6(scene_dim=8))
    assert torch.equal(derived.pointer_a,seq.pointer_a)
    assert torch.equal(derived.pointer_b,seq.pointer_b)
    assert torch.equal(derived.kind_ids,seq.kind_ids)
    assert not torch.equal(derived.coord_indices,seq.coord_indices)


def test_f11_structural_builder_uses_geometry_owner_and_unknown_sections():
    from dataclasses import replace
    import numpy as np
    from tools.truth_foundry.native_factory_actor_v1 import prepare_factory_structural_axis_candidate_v8
    from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6,RigTokenKindV6 as K
    from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1
    w,s,g,_=fixture()
    g=replace(g,native_joint_order_sha256=digest_json([1]),reference_program_sha256="f"*64)
    adapter=CanonicalGridAdapterV1(torch.tensor([2.5,.5,0.],dtype=torch.double),1.,.95)
    kw=dict(canonical=g,witness=w,native_skin=s,parent_ids=np.array([-1,0]),
        palette_node_ids=np.array([1]),axis_nodes=[1],axis_role_nodes=[1]+[None]*18,
        adapter=adapter,axis_config=AXISRigProgramConfigV6(scene_dim=8),tokens_per_joint=4)
    result=prepare_factory_structural_axis_candidate_v8(**kw)
    seq=result["sequence"]
    assert result["identity"]["axis_parents"]==[-1]
    assert seq.pointer_b[seq.kind_ids==int(K.JOINT)].tolist()==[0]
    assert seq.pointer_a[seq.kind_ids==int(K.FRAME)].tolist()==[0]
    assert len(seq.skin_code_ids[seq.kind_ids==int(K.SKIN_CODE)])==4
    assert not bool(seq.dof_masks.any()) and not result["teacher_admission"]
    assert all(not x for x in result["supervision"].values())
    from models.rss_vnext.native_canonical_axis_v1 import STRUCTURAL_MECHANICS_SCOPE
    assert result["canonical_axis"].source_mechanics_scope==STRUCTURAL_MECHANICS_SCOPE
    assert result["identity"]["source_mechanics_scope"]==STRUCTURAL_MECHANICS_SCOPE
    assert not any(bool((seq.kind_ids==int(k)).any()) for k in
        (K.CONTROL,K.CHAIN,K.CONSTRAINT,K.ANCHOR))
    _,joints,frames=g.evaluate(w,s)
    torch.testing.assert_close(seq.frame_6d[seq.kind_ids==int(K.FRAME)],frames.float())
    with pytest.raises(ValueError,match="ADDRESS_DRIFT"):
        prepare_factory_structural_axis_candidate_v8(**dict(kw,canonical=replace(g,native_joint_order_sha256="0"*64)))
    with pytest.raises(ValueError,match="PELVIS_HOLD"):
        prepare_factory_structural_axis_candidate_v8(**dict(kw,axis_role_nodes=[None,1]+[None]*17))


def test_native_stage_a_only_requires_full_reference_job():
    from models.rss_vnext.realsas_single_reference_stage_a_v1 import SingleReferenceSourceBatchV1
    from models.rss_vnext.realsas_stageab_source_court_v2 import (
        SCHEMA as A_SCHEMA,SINGLE_A,AUTHORITY,source_stageab_tensor_digests_v2)
    from tests.models.test_rss_vnext_reference_pose_policy_v8 import native_fixture
    row,registry=native_fixture()
    a=SingleReferenceSourceBatchV1(torch.ones(1,4,8,8),torch.ones(1,4,8,8),
        torch.ones(1,1,8,8),torch.ones(1,1,8,8),"source")
    asset=row["source_asset_sha256"];manifest=row["dataset_manifest_sha256"]
    program=row["canonical_pose_program_sha256"];state=row["canonical_pose_state_sha256"]
    review=registry["factory_native_reference_selection:"+asset]
    base=dict(source_asset_sha256=asset,reference_program_sha256=program,height=8,width=8,
        native_reference_selection={k:review[k] for k in ("schema","selection","source_asset_sha256",
            "reference_state_sha256","reference_program_sha256","anatomical_frame_sha256")})
    pin=digest_json(base)
    job=dict(status="RENDER_CANDIDATE",level=0,base_sha256=pin,selected_faces=[0])
    job["recipe_sha256"]=digest_json(job)
    plan=dict(base=base,base_sha256=pin,jobs=[job])
    row.update(schema=A_SCHEMA,admission_status=AUTHORITY,stage=SINGLE_A,
        source_render_qualification_key="source",generated_model_prediction_as_teacher=False,
        source_3d_renders_independently_audited=True,original_observed_view_count=1,
        canonical_reference_count=1,source_pose_independently_replayed=True,
        canonical_pose_independently_replayed=True,same_native_rig_and_actor_independently_verified=True,
        source_appearance_independently_reviewed=True,source_back_used_as_student_input=False,
        source_missing_geometry_synthesized_as_truth=False,source_pose_used_as_student_metadata=False,
        source_pose_state_sha256=state,source_to_canonical_pose_relation="CANONICAL_IDENTITY",
        source_to_canonical_pose_relation_independently_verified=True,
        factory_base_render_recipe_sha256=pin,canonical_render_recipe_sha256=job["recipe_sha256"],
        factory_render_receipt_sha256="7"*64,
        **{k:"a"*64 for k in ("canonical_state_sha256","native_rig_binding_sha256",
            "source_render_recipe_sha256","stage_a_pretrained_graph_sha256","native_source_receipt_sha256")},
        **source_stageab_tensor_digests_v2(SINGLE_A,a))
    kw=dict(manifest=manifest,registry=registry,source_asset_sha256=asset,
        reference_program_sha256=program,stage_a=a)
    with pytest.raises(ValueError,match="RENDER_PLAN_REQUIRED"):
        bind_factory_reference_batches_v1(**kw)
    assert bind_factory_reference_batches_v1(**kw,render_plan=plan)["stage_a"] is a
    row["canonical_render_recipe_sha256"]="8"*64
    with pytest.raises(ValueError,match="STAGE_A_RENDER_JOB_DRIFT"):
        bind_factory_reference_batches_v1(**kw,render_plan=plan)
    row["canonical_render_recipe_sha256"]=job["recipe_sha256"]
    job["selected_faces"]=[1]
    with pytest.raises(ValueError,match="RENDER_JOB_DIGEST_DRIFT"):
        bind_factory_reference_batches_v1(**kw,render_plan=plan)
