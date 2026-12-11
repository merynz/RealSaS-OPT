import numpy as np
import pytest
import torch
from tools.truth_foundry.native_trs_structural_binding_candidate_v1 import (
    native_record_target_fields_v1,_source_purpose,verify_native_trs_structural_binding_candidate_v1)
from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1,native_material_record_targets_v1


def test_record_target_fields_bind_oriented_addresses_and_policy():
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    p=MaterialRecordPolicyV1((-1.,-1.,-1.),.25,32,"ANATOMICAL_REFERENCE_V1")
    t=native_material_record_targets_v1(x,torch.tensor([[0,1,2]]),policy=p)
    t2=native_material_record_targets_v1(x,torch.tensor([[0,2,1]]),policy=p)
    assert native_record_target_fields_v1(t)!=native_record_target_fields_v1(t2)
    assert native_record_target_fields_v1(t)["policy"]["max_vertices"]==32
    torch.testing.assert_close(t.restore_faces(),torch.tensor([[0,1,2]]))


def test_source_purpose_not_training_authority():
    i=dict(actor_key="actor",family_key="family",split="VAL",manifest_sha256="a"*64,
        rights_review_sha256="b"*64,source_asset_sha256="c"*64)
    assert _source_purpose(i)==i
    i["split"]="MISSING"
    with pytest.raises(ValueError,match="SOURCE_PURPOSE"):
        _source_purpose(i)
    with pytest.raises(ValueError,match="EXTERNAL_PIN"):
        verify_native_trs_structural_binding_candidate_v1(None,None,None,policy=None,
            identity={"schema":"BUSTED.NativeTRSStructuralBindingCandidate.v1",
                      "training_admission":True,"teacher_admission":False},
            expected_binding_sha256="a"*64)
