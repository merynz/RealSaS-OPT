import pytest
import torch

from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1, native_material_record_targets_v1
from models.rss_vnext.material_record_codec_v1 import MaterialRecordCodecV1, MaterialOrientedPointerV1
from models.rss_vnext.material_record_replay_v1 import replay_material_records_v1
from compiler.rss_vnext.workers.rss_vnext_material_record_replay_v1 import (
    record_pointer_state_sha256_v1, replay_record_material_proof_v1,
)


def test_pinned_replay_multifan_and_tampered_claims():
    torch.manual_seed(41)
    x=torch.tensor([[0.,0.,0.],[.2,0.,0.],[0.,.2,0.],[-.2,0.,0.],[0.,-.2,0.]])
    f=torch.tensor([[0,1,2],[0,3,4]])
    policy=MaterialRecordPolicyV1((-1.,-1.,-1.),2.,4)
    t=native_material_record_targets_v1(x,f,policy=policy)
    codec=MaterialRecordCodecV1(width=16,code_width=24,heads=4,policy=policy)
    ptr=MaterialOrientedPointerV1(16)
    h=torch.randn(len(x),16)
    opt=torch.optim.Adam(list(codec.parameters())+list(ptr.parameters()),lr=.02)
    for _ in range(350):
        opened=codec.open(codec.encode(x,h,t))
        loss=sum(codec.native_loss(opened,x,t).values())+sum(ptr.native_loss(opened.realize(t.counts),t,chunk=16).values())
        opt.zero_grad();loss.backward();opt.step()
    opened=codec.open(codec.encode(x,h,t))
    opts=dict(max_faces=20,max_steps_per_owner=8,max_vertices=30)
    r=replay_material_records_v1(opened,ptr,**opts)
    proof=dict(count_logits=opened.count_logits,slot_xyz=opened.xyz,slot_features=opened.features,
        record_features=opened.record_features,raw_xyz=r.realized.xyz[None],record_offsets=r.realized.offsets,faces=r.faces)
    pin=record_pointer_state_sha256_v1(ptr)
    kwargs=dict(pointer=ptr,trusted_pointer_sha256=pin,max_candidate_slots=32,**opts)
    result=replay_record_material_proof_v1(proof,**kwargs)
    assert result['raw_corner_fans']['multi_fan_vertex_count']==1
    assert result['authority']=='REPLAYED_PROPOSAL_NOT_QUALIFIED_MESH'
    with pytest.raises(ValueError,match='FACE_DRIFT'):
        replay_record_material_proof_v1({**proof,'faces':r.faces[:,[0,2,1]]},**kwargs)
    with pytest.raises(ValueError,match='DOMAIN_OR_BUDGET'):
        replay_record_material_proof_v1(proof,**{**kwargs,'max_candidate_slots':1})
    with torch.no_grad():
        ptr.stop.bias.add_(1.)
    with pytest.raises(ValueError,match='RELEASE_BINDING_DRIFT'):
        replay_record_material_proof_v1(proof,**kwargs)
