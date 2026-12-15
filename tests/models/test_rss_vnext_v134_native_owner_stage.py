"""CPU engineering witnesses; no real actor or source admission."""
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from models.rss_vnext.material_hybrid_pair_pointer_v1 import MaterialHybridPairPointerV1
from models.rss_vnext.native_capacity_profile_v8 import make_busted_native_capacity_config_v8
from models.rss_vnext.unified_character_model import RSSvNextSkinCoupler
from models.rss_vnext.native_material_training_v1 import (
    configure_material_stage_v1, NativeMaterialTrainerV1, NATIVE_STAGE, FLOW_STAGE,
    NATIVE_DUAL_MIRA_ACTIVE_PREFIXES,
)


def test_v70_loss_only_single_triangle_component_and_noop():
    torch.manual_seed(70)
    # First two share an edge, third is an isolated single triangle,
    # fourth is duplicated, hence not an isolated one-face component.
    f=torch.tensor([[0,1,2],[1,2,3],[4,5,6],[7,8,9],[7,8,9]])
    off=torch.tensor([0,4,7,10])
    t=SimpleNamespace(face_addresses=f,raw_vertex_ids=torch.arange(10),record_offsets=off)
    h=torch.randn(10,8,requires_grad=True)
    x=torch.randn(10,3,requires_grad=True)
    o=SimpleNamespace(features=h,xyz=x,offsets=off)
    base=MaterialHybridPairPointerV1(8)
    p=MaterialHybridPairPointerV1(8,component_balanced=True)
    p.load_state_dict(base.state_dict(),strict=True)
    u,v,w,*_=p.events(t)
    assert p.single_face_component_events_v70(t,u,v,w).tolist()==[False,False,True,False]
    old=base.native_loss(o,t,chunk=2)
    new=p.native_loss(o,t,chunk=2)
    assert set(new)==set(old)|{"component_balance"}
    assert all(torch.allclose(old[k],new[k]) for k in old)
    assert bool(torch.isfinite(new["component_balance"]))
    sum(new.values()).backward()
    assert h.grad is not None and bool(torch.isfinite(h.grad).all())
    t.face_addresses=f[[0,1,3,4]]
    assert "component_balance" not in p.native_loss(o,t,chunk=2)


def test_actual_dual_owner_stage_scope_and_optimizer_gate():
    # Real MIRA owner, minimal unrelated stage scaffolding; this test does not
    # claim the real coupled native forward or Factory receipt is exercised.
    model=nn.Module()
    model.cfg=make_busted_native_capacity_config_v8(native_dual_skin=True)
    model.mira=RSSvNextSkinCoupler(model.cfg)
    model.tessa=nn.Module()
    model.tessa.material_domain=nn.Module()
    d=model.tessa.material_domain
    d.flow=nn.Linear(1,1)
    d.record_codec=None
    d.record_bind_relation=None
    d.live=nn.Linear(1,1)
    model.axis=nn.Linear(1,1)
    model.axis.config=SimpleNamespace(skin_payload_only=True,material_joint_readout=True)
    model.surface_mechanics_context=nn.Linear(1,1)
    for n in ("humanoid_semantic_auxiliary","humanoid_body_aligner",
              "body_aligned_xyz_to_control","humanoid_auxiliary_joint_owner"):
        setattr(model,n,None)
    names=configure_material_stage_v1(model,NATIVE_STAGE)
    assert all(n.startswith(NATIVE_DUAL_MIRA_ACTIVE_PREFIXES) for n in names if n.startswith("mira."))
    assert not model.mira.spatial_decoder.training and not model.mira.codec.vertex_decode.training
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
    tr=NativeMaterialTrainerV1(model,opt,NATIVE_STAGE)
    g={n:torch.zeros_like(p) for n,p in model.named_parameters() if p.requires_grad}
    assert all(prefix in tr._gradient_gate(g) for prefix in NATIVE_DUAL_MIRA_ACTIVE_PREFIXES)
    with pytest.raises(RuntimeError,match="GRADIENT_GATE"):
        tr._gradient_gate({n:v for n,v in g.items() if not n.startswith("mira.native_dual_relation.dual.")})
    before=tuple(n for n,p in model.named_parameters() if p.requires_grad)
    with pytest.raises(ValueError,match="NON_NATIVE_STAGE_HOLD"):
        configure_material_stage_v1(model,FLOW_STAGE)
    assert before==tuple(n for n,p in model.named_parameters() if p.requires_grad)
    with pytest.raises(ValueError,match="FROZEN_PARAMETER_REGISTERED"):
        NativeMaterialTrainerV1(model,torch.optim.AdamW(model.parameters(),lr=.001),NATIVE_STAGE)


def test_sparse_and_dense_source_w_cannot_disagree():
    owner=RSSvNextSkinCoupler(make_busted_native_capacity_config_v8(native_dual_skin=True))
    w=torch.eye(2)
    vals,idx=w.topk(1,dim=-1)
    with pytest.raises(ValueError,match="SOURCE_WEIGHT_DRIFT"):
        owner.native_dual_fit_v1(torch.zeros(1,2,384),torch.zeros(1,2,3),
            torch.zeros(1,2,512),torch.zeros(2,3),(-1,0),w,idx.flip(0),vals,torch.ones(1,2))
