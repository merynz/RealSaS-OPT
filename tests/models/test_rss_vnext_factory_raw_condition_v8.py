import pytest
import torch
from dataclasses import replace
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.material_live_iris_v8 import (
    LiveIRISConditionV8,EXECUTION_SCHEMA,require_live_iris_source_v8,require_raw_condition_execution_v8)
from models.rss_vnext.realsas_scene_conditioning_v1 import (
    NativeStageBConditioningBankV1,native_stage_b_to_shared_conditioning_v1,native_single_generation_binding_v1)
from tools.truth_foundry.native_factory_raw_condition_v8 import raw_condition_camera_fields_v8

MAN="a"*64;ASSET="b"*64;POSE="c"*64;A="d"*64;B="e"*64;BIND="f"*64
KW=dict(manifest=MAN,source_key="actor",asset=ASSET)

def fixture():
    rgb=torch.rand(1,6,3,16,16);n=torch.rand_like(rgb);cams=torch.randn(1,6,13)
    bank=NativeStageBConditioningBankV1(rgb,n,cams,"1"*64)
    generation=native_single_generation_binding_v1(stage_a_checkpoint_sha256=A,stage_b_checkpoint_sha256=B,
        source_binding_sha256=BIND,pose_program_sha256=POSE)
    raw=LiveIRISConditionV8(torch.rand(1,1,4,16,16),*native_stage_b_to_shared_conditioning_v1(bank),generation,BIND)
    camera=raw_condition_camera_fields_v8(manifest=MAN,asset=ASSET,pose=POSE,cameras=cams,frame_evidence_sha256="1"*64)
    body=dict(schema=EXECUTION_SCHEMA,condition_fields=raw.fields(**KW),
        stage_a_checkpoint_sha256=A,stage_b_checkpoint_sha256=B,canonical_pose_program_sha256=POSE,
        source_a_receipt_sha256="2"*64,camera_review_sha256=digest_json(camera),
        reference_gate_report_sha256="3"*64,predicted_canonical_rgba_sha256="4"*64,
        stage_b_conditioning_rgb_sha256="5"*64,native_target_conditioning_used=False,
        optimizer_executed=False,training_admission=False,original_observation_count=1,condition_level=0)
    pin=digest_json(body);raw=replace(raw,execution_sha256=pin)
    key="factory_raw_condition_execution:"+pin
    registry={key:body,"actor:live_iris_condition":raw.fields(**KW)}
    review=dict(schema=EXECUTION_SCHEMA,execution_sha256=pin,dataset_manifest_sha256=MAN,
        source_qualification_key="actor",source_asset_sha256=ASSET,independent_exact_generation_execution_review=True,
        original_source_and_virtual_camera_frame_reviewed=True)
    return raw,registry,key,review

def test_raw_condition_requires_independent_execution_review_and_exact_tensor_bytes():
    raw,reg,key,review=fixture()
    with pytest.raises(ValueError,match="EXECUTION_REVIEW_HOLD"):
        require_live_iris_source_v8(raw,registry=reg,**KW)
    reg[key+":review"]=review
    assert require_live_iris_source_v8(raw,registry=reg,**KW)==raw.fields(**KW)
    changed=replace(raw,generated_normals=raw.generated_normals*.5)
    reg["actor:live_iris_condition"]=changed.fields(**KW)
    with pytest.raises(ValueError,match="EXECUTION_DRIFT"):
        require_live_iris_source_v8(changed,registry=reg,**KW)
    with pytest.raises(ValueError,match="EXECUTION_REQUIRED"):
        require_raw_condition_execution_v8(replace(raw,execution_sha256=None),registry=reg,**KW)

def test_raw_condition_rejects_resealed_wrong_checkpoint_generation_binding():
    raw,reg,key,review=fixture()
    body=dict(reg[key],stage_b_checkpoint_sha256="9"*64)
    pin=digest_json(body);raw=replace(raw,execution_sha256=pin)
    reg["factory_raw_condition_execution:"+pin]=body
    reg["actor:live_iris_condition"]=raw.fields(**KW)
    with pytest.raises(ValueError,match="GENERATION_DRIFT"):
        require_live_iris_source_v8(raw,registry=reg,**KW)


def test_raw_condition_and_proposal_must_share_predicted_a():
    from models.rss_vnext.material_live_iris_v8 import require_raw_condition_proposal_join_v8
    from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1,tensor_pin_v1
    raw,reg,key,review=fixture();reg[key+":review"]=review
    proposal=MaterialShapeProposalV1(tensor_pin_v1(raw.original_rgba[:,0]),"a"*40,"b"*64,"c"*64,2,
        torch.tensor([[0,0,0]]),torch.zeros(1,32),
        torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.]]),torch.tensor([[0,1,2]]),torch.eye(4),torch.eye(4))
    with pytest.raises(ValueError,match="CANONICAL_JOIN_HOLD"):
        require_raw_condition_proposal_join_v8(raw,proposal,registry=reg,**KW)
    execution=dict(canonical_rgba_sha256="4"*64,canonical_generator_sha256=A,
        proposal_binding=proposal.binding_fields(),upstream_execution_qualified=False)
    row=dict(schema="BUSTED.RawConditionProposalExecution.v8.1",dataset_manifest_sha256=MAN,
        source_qualification_key="actor",source_asset_sha256=ASSET,raw_condition_execution_sha256=raw.execution_sha256,
        execution_fields=execution,execution_sha256=digest_json(execution),
        independent_exact_trellis_execution_review=True,generated_proposal_is_not_source_truth=True)
    reg["actor:record_proposal_execution"]=row
    assert require_raw_condition_proposal_join_v8(raw,proposal,registry=reg,**KW)==digest_json(row)
    execution["canonical_rgba_sha256"]="0"*64;row["execution_sha256"]=digest_json(execution)
    with pytest.raises(ValueError,match="CANONICAL_JOIN_HOLD"):
        require_raw_condition_proposal_join_v8(raw,proposal,registry=reg,**KW)


def test_h_render_targets_join_exact_full_condition_and_split():
    from types import SimpleNamespace
    from models.rss_vnext.material_live_iris_v8 import require_h_raw_condition_v8
    from models.rss_vnext.realsas_scene_conditioning_v1 import H_VIEW_NAMES
    from models.rss_vnext.realsas_native_stage_b_reference_v1 import VIEWS
    raw,reg,key,review=fixture()
    body=dict(reg[key],source_family_id="family",split="fit")
    pin=digest_json(body);raw=replace(raw,execution_sha256=pin)
    key="factory_raw_condition_execution:"+pin
    reg[key]=body;reg[key+":review"]=dict(review,execution_sha256=pin)
    # Invert the named B->H permutation. Use exact binary normal values
    # so that the signed conversion roundtrip is bitwise replayable.
    idx=[H_VIEW_NAMES.index(v) for v in VIEWS]
    bank=NativeStageBConditioningBankV1(raw.generated_rgba[:,idx,:3],
        (raw.generated_normals[:,idx]+1)*.5,raw.generated_cameras[:,idx],"1"*64)
    batch=SimpleNamespace(original_source_rgba=raw.original_rgba,conditioning_rgba=raw.generated_rgba,
        conditioning_cameras=raw.generated_cameras,conditioning_normals=raw.generated_normals,
        generating_checkpoint_sha256=raw.generation_checkpoint_sha256,
        source_binding_sha256=raw.source_binding_sha256,native_stage_b_bank=bank)
    row=dict(raw_condition_source_key="actor",raw_condition_execution_sha256=pin,
        stage_a_checkpoint_sha256=A,stage_b_checkpoint_sha256=B)
    args=dict(manifest=MAN,asset=ASSET,family="family",pose=POSE,registry=reg,evaluation_only=False)
    assert require_h_raw_condition_v8(batch,row,**args)==pin
    with pytest.raises(ValueError,match="ANCESTRY_HOLD"):
        require_h_raw_condition_v8(batch,row,**dict(args,evaluation_only=True))
    batch.conditioning_rgba=raw.generated_rgba*.5
    with pytest.raises(ValueError,match="EXECUTION_DRIFT"):
        require_h_raw_condition_v8(batch,row,**args)
