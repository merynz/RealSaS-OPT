import torch
import pytest
from models.rss_vnext.native_capacity_profile_v8 import make_busted_native_capacity_config_v8
from models.rss_vnext.unified_character_model import RSSvNextSkinCoupler


def test_native_dual_actual_owner_source_and_source_free_replay():
    torch.manual_seed(134)
    cfg=make_busted_native_capacity_config_v8(native_dual_skin=True)
    owner=RSSvNextSkinCoupler(cfg)
    h=torch.randn(1,5,384,requires_grad=True)
    xyz=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[1.,1.,0.]]],requires_grad=True)
    j=torch.randn(1,3,512,requires_grad=True)
    piv=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],requires_grad=True)
    parents=(-1,0,0)
    target=torch.tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[.4,.6,0.],[0.,.2,.8]])
    values,indices=target.topk(2,dim=-1)
    fit=owner.native_dual_fit_v1(h,xyz,j,piv,parents,target,indices,values,torch.ones(1,5)/5)
    assert fit["skin"].shape==(1,5,3)
    assert torch.allclose(fit["skin"].sum(-1),torch.ones(1,5),atol=1e-6)
    with torch.no_grad():
        actual=owner.decode_native_dual_skin_v1(h[0],xyz[0],j[0],piv,parents,
            fit["token_ids"][0],fit["vertex_latent"],fit["joint_latent"])
        assert torch.allclose(actual,fit["skin"][0],atol=1e-6,rtol=0)
        perm=torch.tensor([0,2,1])
        rp=owner.decode_native_dual_skin_v1(h[0],xyz[0],j[0,perm],piv[perm],parents,
            fit["token_ids"][0,perm],fit["vertex_latent"],fit["joint_latent"][perm])
        assert torch.allclose(rp[:,perm],actual,atol=1e-5,rtol=0)
    (fit["native_dual_loss"]+.05*fit["quantization"]).backward()
    for mod in (owner.native_dual_relation.base,owner.native_dual_relation.extension,
                owner.native_dual_relation.dual,owner.codec):
        assert any(p.grad is not None and bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().sum()>0)
                   for p in mod.parameters())
    for t in (h,xyz,j,piv):
        assert t.grad is not None and bool(torch.isfinite(t.grad).all())
    with pytest.raises(ValueError,match="LEGACY_FSQ_ONLY_REPLAY_FORBIDDEN"):
        owner.decode_discrete_skin_v1(h,xyz,j,fit["token_ids"])


def test_native_dual_profile_is_not_default():
    cfg=make_busted_native_capacity_config_v8()
    assert cfg.skin_decoder_mode!="NATIVE_DUAL_RELATION_V1"
    assert RSSvNextSkinCoupler(cfg).native_dual_relation is None
