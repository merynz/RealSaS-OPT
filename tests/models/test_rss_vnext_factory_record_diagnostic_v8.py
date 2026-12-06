import torch
from dataclasses import replace
from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1,native_material_record_targets_v1
from models.rss_vnext.material_record_codec_v1 import MaterialRecordCodecV1,MaterialOrientedPointerV1
from tools.truth_foundry.native_factory_record_diagnostic_v8 import measure_native_record_opening_v8,measure_oriented_faces_v8

def test_oracle_count_diagnostic_does_not_upgrade_wrong_free_count():
    x=torch.tensor([[0.,0.,0.],[.2,0.,0.],[0.,.2,0.],[1.,0.,0.]])
    f=torch.tensor([[0,1,2],[1,3,2]])
    policy=MaterialRecordPolicyV1((0.,0.,0.),1.,4)
    t=native_material_record_targets_v1(x,f,policy=policy)
    codec=MaterialRecordCodecV1(width=8,code_width=8,heads=2,policy=policy).eval()
    pointer=MaterialOrientedPointerV1(8).eval()
    with torch.no_grad():
        o=codec.open(codec.encode(x,torch.randn(4,8),t))
        o=replace(o,count_logits=torch.tensor([[10.,0.,0.,0.],[10.,0.,0.,0.]]))
        pointer.stop.weight.zero_();pointer.stop.bias.fill_(100.)
    r=measure_native_record_opening_v8(o,pointer,t,max_faces=10,max_steps_per_owner=4,max_vertices=10)
    assert r["count"]["missing_slots"]==2 and r["count"]["exact"]==1
    assert r["oracle_count_pointer"]["generated_faces"]==0
    assert r["oracle_count_pointer"]["oriented_recall"]==0.
    assert sum(g["early_stop"] for g in r["teacher_prefix"]["face_events"].values())==2
    assert r["teacher_prefix"]["terminal_events"]["grammar_forced_stop"]==2
    assert not r["training_admission"]
    assert o.count_logits.argmax(-1).tolist()==[0,0]

def test_oriented_face_diagnostic_preserves_winding_and_duplicates():
    x=torch.tensor([[0.,0.,0.],[.2,0.,0.],[0.,.2,0.]])
    t=native_material_record_targets_v1(x,torch.tensor([[0,1,2]]),policy=MaterialRecordPolicyV1((0.,0.,0.),1.,4))
    f=t.face_addresses
    r=measure_oriented_faces_v8(torch.cat((f,f,f[:,[0,2,1]])),t)
    assert r["matched_faces"]==1 and r["duplicate_excess"]==1
    assert r["oriented_precision"]==1/3 and not r["exact_oriented_multiset"]
