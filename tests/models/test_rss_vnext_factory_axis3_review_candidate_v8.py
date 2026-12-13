"""Actual owner/ABI unit regression; no synthetic source admission."""
import csv
import io
from hashlib import sha256
from types import SimpleNamespace
import pytest
import torch
from models.axis.rig_program_model_v6 import (
    AXISSequenceV6,AXISRigProgramConfigV6,RigProgramEventV6 as E,RigTokenKindV6 as K)
from models.rss_vnext.attachment_face_correspondence_v1 import axis_sequence_digest_v1
from tools.truth_foundry.native_factory_objective_v8 import prepare_factory_axis3_review_candidate_v8

def fixture():
    parents=(-1,0,0,1,2);nodes=(11,21,31,41,51)
    events=[E(K.BOS)]+[E(K.JOINT,pointer_a=p,pointer_b=0 if i==0 else -1)
        for i,p in enumerate(parents)]+[E(K.FRAMES_START)]+[E(K.FRAME,pointer_a=i) for i in range(5)]
    events+=[E(k) for k in (K.CONTROLS_START,K.CHAINS_START,K.CONSTRAINTS_START,K.ANCHORS_START,K.SKIN_START)]
    events+=[E(K.SKIN_CODE,skin_code_id=0) for _ in range(5)]+[E(K.EOS)]
    seq=AXISSequenceV6.from_events(events,device=torch.device("cpu"))
    cfg=SimpleNamespace(axis_config=lambda:AXISRigProgramConfigV6(scene_dim=8),
        skin_tokens_per_joint=1,humanoid_body_template_parents=(-1,))
    f=io.StringIO();w=csv.writer(f);w.writerow(("actor","projected_joint","native_node_id","parent","a19","morphology_candidate","declared_part_candidate"))
    for i,(n,p) in enumerate(zip(nodes,parents)):
        w.writerow(("a",i,n,p,"pelvis" if i==0 else "",
            "root_pelvis" if i==0 else "wing",(-1,0,1,0,1)[i]))
    b=f.getvalue().encode()
    bound=dict(sequence=seq,targets=dict(parents=parents,node_ids=nodes),
        identity=dict(sequence_sha256=axis_sequence_digest_v1(seq)),binding_sha256="a"*64)
    return dict(config=cfg,bound=bound,actor="a",ledger_bytes=b,expected_ledger_sha256=sha256(b).hexdigest())

def test_actual_owner_preserves_core_and_two_same_category_parts():
    kw=fixture();old=kw["bound"]["sequence"]
    r=prepare_factory_axis3_review_candidate_v8(**kw)
    assert r["declared_joint_part_ids"].tolist()==[-1,0,1,0,1]
    assert r["part_graph"].declared_part_count==2
    assert r["morphology_targets"].known.all()
    assert r["candidate_only"] and not r["teacher_admission"] and not r["training_admission"]
    keep=r["sequence"].kind_ids[0]!=int(K.CHAIN)
    for name in vars(old):
        assert torch.equal(getattr(r["sequence"],name)[:,keep],getattr(old,name))
    assert not bool((old.kind_ids==int(K.CHAIN)).any())

def test_actual_owner_rejects_ledger_drift():
    kw=fixture();kw["ledger_bytes"]+=b"\n"
    with pytest.raises(ValueError,match="LEDGER_PIN"):
        prepare_factory_axis3_review_candidate_v8(**kw)
    kw=fixture();kw["bound"]["targets"]["node_ids"]=(11,21,31,41,52)
    with pytest.raises(ValueError,match="REVIEW_NATIVE_ADDRESS"):
        prepare_factory_axis3_review_candidate_v8(**kw)
