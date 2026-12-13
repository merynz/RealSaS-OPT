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

def test_v66_coupler_consumes_same_refined_owner_and_staged_optimizer():
    from torch import nn
    from models.rss_vnext.material_record_exchange_v1 import MaterialRecordArticulationCouplerV1
    from models.rss_vnext.native_tessa_learning_v66 import NativeTessaLearningPolicyV66,geometry_objective_v66,make_optimizer_v66,optimizer_step_v66
    policy=MaterialRecordPolicyV1(cell_origin=(-1.,-1.,-1.),cell_spacing=.25,max_vertices=8)
    x=torch.tensor([[0.,0.,0.],[.1,0.,0.],[0.,.1,0.],[.3,.1,0.]])
    f=torch.tensor([[0,1,2],[1,3,2]])
    t=native_material_record_targets_v1(x,f,policy=policy)
    m=NativeRefinedMaterialRecordCodecV66(MaterialRecordCodecV1(width=16,code_width=8,heads=4,policy=policy))
    h=torch.randn(len(x),16)
    z=m.encode(x,h,t)
    coupler=MaterialRecordArticulationCouplerV1(16,8,4,1)
    a=coupler.encode(m,z,torch.randn(2,3),torch.randn(2,16),nn.Linear(16,5))
    o,ah=coupler.decode(m,a,nn.Linear(8,16))
    assert o.count_logits.shape==(len(t.counts),8)
    (o.xyz.square().mean()+o.features.square().mean()+ah.square().mean()).backward()
    assert coupler.code_delta.weight.grad is not None and m.delta.weight.grad is not None
    p=NativeTessaLearningPolicyV66()
    opt=make_optimizer_v66(m,lr=p.geometry_fresh_lr,policy=p)
    _,loss,_=geometry_objective_v66(m,x,h,t)
    report=optimizer_step_v66(m,opt,loss,policy=p,measure=True)
    assert report["relative_parameter_update"]>0


def test_v66_exact_count_selection_ignores_float_mean_rounding():
    from models.rss_vnext.native_tessa_learning_v66 import exact_record_count_v66,select_geometry_v66
    for n in (397,741):
        count=torch.ones(n,dtype=torch.long)
        old={"rmse":.03,"local_rmse":.02,"count_accuracy":.9999999403953552}
        better={"rmse":.001,"local_rmse":.0003,"count_accuracy":.9999999403953552}
        assert exact_record_count_v66(count,count.clone())
        assert select_geometry_v66(count,count,candidate=better,initial=old,best=old)
        wrong=count.clone();wrong[0]+=1
        assert not select_geometry_v66(wrong,count,candidate=better,initial=old,best=old)
        assert not select_geometry_v66(count,count,candidate=old,initial=old,best=better)
