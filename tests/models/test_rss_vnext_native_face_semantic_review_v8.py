from types import SimpleNamespace
import pytest
import torch
from tools.truth_foundry.native_face_semantic_review_v8 import (
    prepare_face_semantic_candidate_v8,replay_face_semantic_candidate_v8,admit_face_semantic_candidate_v8,
    DEFAULT_DEEPEST,SCHEMA)


def test_independent_roles_region_and_instance_on_exact_face_addresses():
    w=SimpleNamespace(vertices=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]]),
        faces=torch.tensor([[0,1,2],[2,1,3]]),source_asset_sha256="a"*64,receipt_sha256=lambda:"b"*64)
    kw=dict(witness=w,manifest="c"*64,source_key="actor")
    c=prepare_face_semantic_candidate_v8(**kw,role_rows=((0,"hair","d"*64),(1,"accessory","e"*64)),
        region_rows=((0,"hair","f"*64),),instance_rows=((0,8,"1"*64),(1,9,"2"*64)),
        pair_rows=((0,1,"3"*64),))
    assert c["slr_targets"].role_ids.tolist()==[2,3]
    assert DEFAULT_DEEPEST["hair"]==DEFAULT_DEEPEST["accessory"]==0
    assert c["vertex_mask"].tolist()==[True,False,False,False]
    assert c["identity"]["coverage"]["role_area_fraction"]["hair"]==.5
    assert replay_face_semantic_candidate_v8(c,**kw)["candidate_sha256"]==c["candidate_sha256"]
    with pytest.raises(ValueError,match="EXTERNAL_REVIEW_HOLD"):
        admit_face_semantic_candidate_v8(c,registry={},**kw)
    registry={"actor:face_semantic_review":dict(schema=SCHEMA,dataset_manifest_sha256="c"*64,
        source_qualification_key="actor",candidate_sha256=c["candidate_sha256"],
        independent_face_region_role_instance_review=True,unknown_is_not_negative=True,
        source_teacher_is_loss_only=True)}
    admit_face_semantic_candidate_v8(c,registry=registry,**kw)
    with pytest.raises(ValueError,match="REVIEW_ROW"):
        prepare_face_semantic_candidate_v8(**kw,role_rows=((0,"hair_fur","d"*64),))
    c["vertex_mask"][1]=True
    with pytest.raises(ValueError,match="CANDIDATE_DRIFT"):
        replay_face_semantic_candidate_v8(c,**kw)
