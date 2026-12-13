from dataclasses import replace

import pytest
import torch
from models.axis.rig_program_model_v6 import (
    AXISRigProgramConfigV6, AXISRigProgramModelV6, AXISSequenceV6,
    RigProgramEventV6 as E, RigTokenKindV6 as K,
)
from models.rss_vnext.axis_causal_kv_cache_v1 import AXISV6CausalKVCacheV1
from models.rss_vnext.axis_mechanical_part_graph_v1 import decode_axis_mechanical_part_graph_v1


def fixture():
    torch.manual_seed(19)
    torch.set_num_threads(1)
    c=AXISRigProgramConfigV6(scene_dim=16,hidden_dim=16,layers=1,
        heads=4,max_pointer_entities=32,max_sequence_length=64,
        coord_bins=16,skin_vocab_size=16,neutral_chain_part_readout=True)
    events=(E(K.BOS),E(K.JOINT,coord_indices=(2,2,2)),
            E(K.JOINT,pointer_a=0,coord_indices=(3,3,3)),
            E(K.JOINT,pointer_a=0,coord_indices=(4,4,4)),
            E(K.JOINT,pointer_a=0,coord_indices=(5,5,5)),
            E(K.FRAMES_START),*(E(K.FRAME,pointer_a=i,
            frame_6d=(1.,0.,0.,0.,1.,0.)) for i in range(4)),
            E(K.CONTROLS_START),E(K.CHAINS_START),
            E(K.CHAIN,pointer_a=0,pointer_b=1,pointer_c=0),
            E(K.CHAIN,pointer_a=0,pointer_b=2,pointer_c=-1),
            E(K.CHAIN,pointer_a=0,pointer_b=3,pointer_c=-1),
            E(K.CONSTRAINTS_START),E(K.ANCHORS_START),E(K.SKIN_START),
            *(E(K.SKIN_CODE,skin_code_id=0) for _ in range(4)),E(K.EOS))
    model=AXISRigProgramModelV6(c).eval()
    return model,torch.randn(1,5,16),events


def test_neutral_part_embedding_full_and_streaming_owner_parity():
    model,scene,events=fixture()
    s=AXISSequenceV6.from_events(events,device=scene.device)
    neutral=replace(s,pointer_c=s.pointer_c.clone())
    pos=s.kind_ids==int(K.CHAIN)
    neutral.pointer_c[pos]=-1
    assert model.config.to_dict()["neutral_chain_part_readout"] is True
    old=replace(model.config,neutral_chain_part_readout=False)
    assert "neutral_chain_part_readout" not in old.to_dict()
    with torch.no_grad():
        real=model(scene,s); null=model(scene,neutral)
        for k in real:torch.testing.assert_close(real[k],null[k],rtol=0,atol=0)
        cache=AXISV6CausalKVCacheV1(model,scene)
        replay=model.replay_addressed_neutral_parts_v1(scene,s)
        replay_null=model.replay_addressed_neutral_parts_v1(scene,neutral)
        assert torch.equal(replay.pointer_c,replay_null.pointer_c)
        previous=[]
        for i,event in enumerate(events):
            out=cache.consume(event)
            torch.testing.assert_close(out["pointer_c_logits"],real["pointer_c_logits"][:,i:i+1],
                                       rtol=2e-4,atol=4e-5)
            if event.kind==K.CHAIN:
                p=model.select_mechanical_part_pointer_v1(out["pointer_c_logits"][0,0],
                    parents=(-1,0,0,0),previous=previous,start_joint=event.pointer_a,end_joint=event.pointer_b)
                assert p==int(replay.pointer_c[0,i])
                previous.append((event.pointer_a,event.pointer_b,p))
        assert cache.count==len(events)
        assert decode_axis_mechanical_part_graph_v1(replay).part_by_chain==tuple(p for _,_,p in previous)


def test_current_chain_loss_positive_reviewed_body_unknown_gradient_separation():
    model,scene,events=fixture()
    s=AXISSequenceV6.from_events(events,device=scene.device)
    cp=torch.where(s.kind_ids[0]==int(K.CHAIN))[0]
    logits=model(scene,s)["pointer_c_logits"].detach().requires_grad_()
    mask=torch.zeros_like(s.attention_mask,dtype=torch.bool)
    mask[0,cp[1]]=True
    loss=model.qualified_neutral_chain_part_loss_v1({"pointer_c_logits":logits},s,body_exclusion_mask=mask)
    loss.backward()
    assert logits.grad[0,cp[0]].abs().sum()>0
    assert logits.grad[0,cp[1]].abs().sum()>0
    assert logits.grad[0,cp[2]].abs().sum()==0
    assert logits.grad[0,cp[0]-1].abs().sum()==0
    mask[0,cp[0]]=True
    with pytest.raises(ValueError,match="BODY_EXCLUSION_AUTHORITY"):
        model.qualified_neutral_chain_part_loss_v1({"pointer_c_logits":logits},s,body_exclusion_mask=mask)
