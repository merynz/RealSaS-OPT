import pytest
import torch
from torch import nn
from types import SimpleNamespace
from models.rss_vnext.stage_b_cross_domain_attention_v1 import (
    StageBCrossDomainAttentionV1, StageBNativeCrossDomainProcessorV1,
    install_stage_b_cd_layers_v1, installed_stage_b_cd_layers_v1,
)

class DecoupledMVRowSelfAttnProcessor2_0(nn.Module):
    def __init__(self):
        super().__init__(); self.to_q_mv=nn.Linear(4,4,bias=False); self.use_mv=True
    def forward(self,attn,hidden_states,**kw):
        if kw['cache_hidden_states'] is not None:
            kw['cache_hidden_states']['a']=hidden_states
        return hidden_states+self.to_q_mv(hidden_states)


def op():
    net=StageBCrossDomainAttentionV1(4,4)
    with torch.no_grad():
        for m in (net.to_q_cd,net.to_k_cd,net.to_v_cd,net.to_out_cd):
            m.weight.copy_(torch.eye(4))
        net.to_out_cd.bias.zero_()
    return net


def test_exact_joint_attention_against_explicit_reference():
    torch.manual_seed(19)
    net=op(); x=torch.randn(24,3,4)
    expected=torch.empty_like(x)
    for b in range(2):
        for v in range(6):
            ids=[b*12+v,b*12+6+v]
            p=x[ids].reshape(6,2,2).transpose(0,1)
            weights=(p@p.transpose(-2,-1)/2**.5).softmax(-1)
            expected[ids]=(weights@p).transpose(0,1).reshape(2,3,4)
    torch.testing.assert_close(net(x,heads=2),expected)


def test_cross_domain_and_subject_camera_isolation():
    net=op(); x=torch.zeros(24,3,4,requires_grad=True)
    z=x.detach().clone(); z[6]=1.
    delta=net(z,heads=2)-net(x,heads=2)
    assert delta[0].abs().sum()>0 and delta[6].abs().sum()>0
    assert not delta[[i for i in range(24) if i not in (0,6)]].any()
    net(x,heads=2)[0].sum().backward()
    assert x.grad[6].abs().sum()>0
    assert not x.grad[[i for i in range(24) if i not in (0,6)]].any()


def test_zero_init_native_parity_cache_bypass_and_recompute():
    native=DecoupledMVRowSelfAttnProcessor2_0()
    wrapped=StageBNativeCrossDomainProcessorV1(native)
    attn=SimpleNamespace(heads=2,rescale_output_factor=1.)
    x=torch.randn(12,3,4,requires_grad=True)
    baseline=native(attn,x,cache_hidden_states=None)
    actual=wrapped(attn,x,num_views=6)
    torch.testing.assert_close(actual,baseline,rtol=0,atol=0)
    from torch.utils.checkpoint import checkpoint
    checkpoint(lambda u:wrapped(attn,u,num_views=6),x,use_reentrant=True).sum().backward()
    assert wrapped.cross_domain.to_out_cd.weight.grad.abs().sum()>0
    assert native.to_q_mv.weight.grad.abs().sum()>0
    bank={}; ref=x[:1].detach()
    assert torch.equal(wrapped(attn,ref,cache_hidden_states=bank,use_mv=False,use_ref=False),native(attn,ref,cache_hidden_states={}))
    assert torch.equal(bank['a'],ref)
    with pytest.raises(ValueError,match='SELF_ATTENTION_ABI'):
        wrapped(attn,x,num_views=12)


def test_install_is_explicit_idempotent_and_preserves_native_weights():
    name='down.0.attn1.processor'
    native=DecoupledMVRowSelfAttnProcessor2_0()
    class Unet:
        def __init__(self): self.attn_processors={name:native}
        def set_attn_processor(self,p): self.attn_processors=p
    unet=Unet(); install_stage_b_cd_layers_v1(unet,(name,))
    assert unet.attn_processors[name].native is native
    install_stage_b_cd_layers_v1(unet,(name,))
    assert installed_stage_b_cd_layers_v1(unet)==(name,)
    with pytest.raises(ValueError,match='INSTALLED_LAYER_DRIFT'):
        install_stage_b_cd_layers_v1(unet,('up.0.attn1.processor',))
