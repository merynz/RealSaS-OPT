import torch
from models.rss_vnext.material_record_codec_v1 import MaterialRecordCodecV1,MaterialRecordCodeV1
from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1,native_material_record_targets_v1
from models.rss_vnext.material_record_refinement_v66 import NativeRefinedMaterialRecordCodecV66

def test_v66_reuses_actual_slot_codec_and_target_free_open():
    import inspect
    kw=dict(cell_origin=(-1.,-1.,-1.),cell_spacing=.25,max_vertices=8)
    # Use default coordinate-space policy; no source actor fixture needed.
    policy=MaterialRecordPolicyV1(**kw)
    base=MaterialRecordCodecV1(width=16,code_width=8,heads=4,policy=policy)
    codec=NativeRefinedMaterialRecordCodecV66(base)
    z=MaterialRecordCodeV1(torch.tensor([[0,0,0],[1,0,0]]),torch.randn(2,8))
    b=base.open(z);a=codec.open(z)
    assert torch.equal(a.xyz,b.xyz) and torch.equal(a.count_logits,b.count_logits)
    assert a.features.shape==b.features.shape
    assert set(codec.state_dict())==({"base."+k for k in base.state_dict()} |
        {k for k in codec.state_dict() if k.startswith(("blocks.","delta."))})
    assert "targets" not in inspect.signature(codec.open).parameters
    (a.features.square().mean()+a.xyz.square().mean()).backward()
    assert codec.delta.weight.grad is not None
    assert all(p.grad is not None for p in codec.blocks.parameters())

def test_v66_actual_loss_has_balanced_count_and_local_term():
    policy=MaterialRecordPolicyV1(cell_origin=(-1.,-1.,-1.),cell_spacing=.25,max_vertices=8)
    x=torch.tensor([[0.,0.,0.],[.1,0.,0.],[0.,.1,0.],[.3,.1,0.]])
    f=torch.tensor([[0,1,2],[1,3,2]])
    t=native_material_record_targets_v1(x,f,policy=policy)
    m=NativeRefinedMaterialRecordCodecV66(MaterialRecordCodecV1(width=16,code_width=8,heads=4,policy=policy))
    o=m.open(m.encode(x,torch.randn(len(x),16),t))
    terms=m.native_loss(o,x,t)
    assert set(terms)=={"count","position","record_local_geometry"}
    assert all(torch.isfinite(v) for v in terms.values())
    sum(terms.values()).backward()
    assert m.delta.weight.grad is not None
