import math
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from models.rss_vnext.native_addressed_training_v181 import (
    FitAnchorV181,fit_command_rows_v181,update_fit_duals_v181,mechanics_objective_v181,
    cardinality_loss_v181,candidate_owner_optimizer_v181,fit_owner_step_v181,
    residual_fit_rows_v181,train_residual_density_v181,fit_bank_digest_v181,
    curriculum_phase_v149,curriculum_loss_v149,latent_parent_loss_v181,
    _mats,_lbs)
from models.rss_vnext.experts.axis.native_latent_readout_v181 import LatentParentRelationV155
from models.rss_vnext.material_record_refinement_v66 import ADDRESS_ANCHORED_REVISION
from models.rss_vnext.material_bind_relation_v1 import NativeMaterialBindRelationV1
from models.rss_vnext.native_addressed_residual_v181 import encode_residual_v181,decode_residual_v181
from test_native_addressed_codec_v181 import _case


def test_curriculum_and_fit_coverage():
    assert curriculum_phase_v149(1)==("GEOMETRY",.0003,.1)
    assert curriculum_phase_v149(8)[0]=="GEOMETRY"
    assert curriculum_phase_v149(9)[0]=="POINTER_GRAPH_SKIN"
    assert curriculum_phase_v149(12)[0]=="POINTER_GRAPH_SKIN"
    assert curriculum_phase_v149(13)==("JOINT_RAMP",.0001,.1)
    assert curriculum_phase_v149(16)==("JOINT_RAMP",.0001,.4)
    assert curriculum_phase_v149(99)[2]==1.
    raw={k:torch.tensor(1.) for k in ("position","record_count","record_local_geometry",
        "axis","influence","record_component_balance","record_cross","record_multiplicity","record_stop",
        "record_within","skin","quantization")}
    assert curriculum_loss_v149({"terms":raw},8)==103.
    assert torch.isclose(curriculum_loss_v149({"terms":raw},9),torch.tensor(8.05))
    assert torch.isclose(curriculum_loss_v149({"terms":raw,
        "weighted_terms":{"position":torch.tensor(3.),"reference_cycle":torch.tensor(10.),
                          "authored_pose":torch.tensor(2.)}},13),torch.tensor(4.2))
    seq=fit_command_rows_v181(tuple(range(191)),("held",),seed=7,steps=96)
    assert set(x for r in seq for x in r)==set(range(191))
    assert seq==fit_command_rows_v181(tuple(range(191)),("held",),seed=7,steps=96)
    with pytest.raises(ValueError,match="FIT_COMMAND_COVERAGE"):
        fit_command_rows_v181(tuple(range(191)),("held",),seed=7,steps=95)
    with pytest.raises(ValueError,match="FIT_COMMAND_SPLIT"):
        fit_command_rows_v181(("a","b"),("b",),seed=7,steps=2)
    a=FitAnchorV181(.1,.2,.3)
    assert update_fit_duals_v181(a,FitAnchorV181(10.,10.,10.))==(5.,3.)
    assert update_fit_duals_v181(a,a,(5.,3.))==pytest.approx((4.5,2.7))


def test_mechanics_objectives_use_only_fit_and_live_predictions():
    base,_,t=_case();bind=NativeMaterialBindRelationV1(t["bind_xyz"],t["bind_parameters"])
    pose=t["pose"];parents=base["core"]["parents"];w=t["skin"]
    ref=_lbs(bind.xyz,w,_mats(parents,bind,pose),pose["output_origin_offset"])[0]
    cmd={k:pose[k][None].repeat(2,1,1) for k in ("translation","rotation6d","logscale")}
    z=torch.zeros(4,11);z[:,:3]=base["core"]["joint_xyz"]
    bank=dict(target_pose={**pose,"reference_xyz":ref},target_bind=t["bind_parameters"],
        target_bind_xyz=t["bind_xyz"],parents=parents,area=torch.ones(4),skin=w,target_skin=w,
        decoded_xyz=ref,z=z,fit_ids=("fit0","fit1"),held_ids=("held",),
        fit_motion=cmd,fit_xyz=ref[None].repeat(2,1,1))
    for stage in ("V159_ACTION","V163_CONSTRAINED"):
        delta=torch.tensor(.001,requires_grad=True)
        pred=NativeMaterialBindRelationV1(bind.xyz+delta,bind.parameters)
        loss=mechanics_objective_v181(pred,pose,bank,torch.arange(4),(0,1),
            stage=stage,anchor=FitAnchorV181(.1,.1,.1))
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(delta.grad) and delta.grad.abs()>0
    with pytest.raises(ValueError,match="FIT_COMMAND_ADDRESS"):
        mechanics_objective_v181(bind,pose,bank,torch.arange(4),(2,),stage="V159_ACTION",anchor=FitAnchorV181(.1,.1,.1))


def test_actual_owner_count_scope_and_parent_margin():
    model=nn.Module();model.tessa=nn.Module();model.tessa.material_domain=nn.Module()
    d=model.tessa.material_domain;d.record_codec=nn.Module();d.record_codec.revision=ADDRESS_ANCHORED_REVISION
    d.record_codec.base=nn.Module();d.record_codec.base.count_head=nn.Linear(4,3)
    d.record_pointer=nn.Module();d.record_pointer.length=nn.Linear(4,3)
    model.axis=nn.Linear(4,4);model.eval()
    frozen=model.axis.weight.detach().clone()
    opt,names=candidate_owner_optimizer_v181(model,"V164_CARDINALITY")
    h=torch.randn(6,4);y=torch.tensor([0,1,2,1,0,2])
    bank={"a":{"record":(h,y),"owner":(h,y)}}
    samples={"a":{"record":torch.arange(6),"owner":torch.arange(6)}}
    before=d.record_codec.base.count_head.weight.detach().clone()
    report=fit_owner_step_v181(model,opt,bank,stage="V164_CARDINALITY",samples=samples)
    assert all("count_head" in n or ".length." in n for n in names)
    assert torch.equal(frozen,model.axis.weight) and not torch.equal(before,d.record_codec.base.count_head.weight)
    assert math.isfinite(report["mean_loss"]) and not report["training_admission"]
    head=LatentParentRelationV155(11);z=torch.randn(4,11)
    loss=latent_parent_loss_v181(head,z,(-1,0,1,2),step=65)
    loss.backward();assert torch.isfinite(loss) and head.pair[-1].weight.grad is not None


def test_density_fit_only_calibration_and_roundtrip():
    torch.set_num_threads(1)
    base,_,t=_case()
    b=residual_fit_rows_v181(base,t)
    cache={"a":b,"b":b}
    assert fit_bank_digest_v181(b)==fit_bank_digest_v181(b)
    with pytest.raises(ValueError,match="DENSITY_FIT_ONLY_SPLIT"):
        train_residual_density_v181({**cache,"held":b},fit_ids=("a","b"),held_ids=("held",),steps=2)
    codec,r=train_residual_density_v181(cache,fit_ids=("a","b"),held_ids=("held",),steps=2)
    assert r["selected_optimizer_steps"]==6 and r["coverage"]["axis"]=={"a":1,"b":1}
    assert not r["training_admission"] and not r["flow_admission"]
    assert not any(p.requires_grad for p in codec.parameters())
    ext=encode_residual_v181(base,codec,t);result=decode_residual_v181(base,codec,ext)
    assert torch.allclose(result["bind"].xyz,t["bind_xyz"],atol=2e-5)
    assert torch.allclose(result["skin"],t["skin"],atol=2e-5)


def test_mira_stratification_uniform_coverage():
    from models.rss_vnext.native_addressed_training_v181 import MiraFitSamplerV152
    target=torch.zeros(600,4);target[:,0]=1.
    target[0]=torch.tensor([.5,.5,0.,0.])
    fit=MiraFitSamplerV152(target,seed=15247)
    rows=fit.sample(target);assert rows.shape==(1024,) and int((rows==0).sum())>=256
    fit.sample(target)
    assert bool(fit.covered.all())


def test_v163_shared_origin_ridge_is_shared_and_reduces_fit_error():
    from models.rss_vnext.native_addressed_training_v181 import fit_shared_origin_ridge_v163
    X=torch.tensor([[1.,0.,1.],[0.,1.,1.],[1.,1.,1.]],dtype=torch.float64)
    Y=torch.tensor([[1.,2.,3.],[2.,3.,4.],[3.,5.,7.]],dtype=torch.float64)
    B=fit_shared_origin_ridge_v163(X,Y)
    assert B.shape==(X.shape[1],3)
    assert float((X@B-Y).square().mean())<float(Y.square().mean())*.01
