import pytest
import torch
from models.rss_vnext.reference_framing_policy_v8 import *
from models.rss_vnext.realsas_native_stage_b_reference_v1 import stage_b_input_from_canonical_v1

def test_square_retains_full_actor_and_exact_front():
    rgb=torch.ones(1,3,512,512)
    rgb[:,:,:,:40]=0.125
    rgb[:,:,:,-40:]=0.375
    assert torch.equal(stage_b_input_from_canonical_v1(rgb,resolution=512,policy=SQUARE_INPUT_POLICY),rgb)
    old=stage_b_input_from_canonical_v1(rgb,resolution=512)
    assert old.shape[-2:]==(512,288)
    assert torch.all(old==1)
    assert reference_hw_v8(768,SQUARE_INPUT_POLICY)==(768,768)
    assert reference_hw_v8(1024,LEGACY_INPUT_POLICY)==(1024,576)

def test_missing_optional_level_not_required():
    shared=dict(dataset_manifest_sha256="m",stage="B",split="TRAIN",canonical_input_policy=SQUARE_INPUT_POLICY)
    reg={str(i):dict(shared,semantic_level=i,admission_status="QUALIFIED" if i<2 else "WITHHELD") for i in range(3)}
    assert required_stage_b_levels_v8(reg,manifest="m",stage="B",authority="QUALIFIED",policy=SQUARE_INPUT_POLICY)==(0,1)
    assert stage_b_registry_framing_v8(reg,manifest="m",stage="B")==SQUARE_INPUT_POLICY
    reg["2"]["canonical_input_policy"]=LEGACY_INPUT_POLICY
    with pytest.raises(ValueError,match="MIXED"):
        stage_b_registry_framing_v8(reg,manifest="m",stage="B")
