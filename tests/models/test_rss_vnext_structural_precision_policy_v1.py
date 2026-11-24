import pytest
import torch
from types import SimpleNamespace
from models.rss_vnext.structural_precision_policy_v1 import (
    FP32,BF16_SPATIAL,spatial_bf16_active_v1,structural_precision_scope_v1,
    validate_structural_precision_v1,
)
from models.rss_vnext.skin_query_field import RSSvNextJointSkinQueryField
from models.rss_vnext.product_real_pilot_structural_launcher_v1 import PilotStructuralEPhasePlanV1

def field():
    return RSSvNextJointSkinQueryField(6,5,3,tokens_per_joint=2,hidden_dim=16,heads=4,max_query_chunk=3)

def test_precision_scope_restores_on_error_and_rejects_cpu():
    assert not spatial_bf16_active_v1()
    with pytest.raises(RuntimeError):
        with structural_precision_scope_v1(BF16_SPATIAL):
            assert spatial_bf16_active_v1()
            with structural_precision_scope_v1(FP32):
                assert not spatial_bf16_active_v1()
            raise RuntimeError("fixture")
    assert not spatial_bf16_active_v1()
    model=SimpleNamespace(cfg=SimpleNamespace(skin_decoder_mode="POINT_QUERY_CROSS_ATTENTION"),
                          mira=SimpleNamespace(spatial_decoder=field()))
    validate_structural_precision_v1(FP32,model)
    with pytest.raises(ValueError,match="CUDA_FP32_PARAMETERS_REQUIRED"):
        validate_structural_precision_v1(BF16_SPATIAL,model)
    with pytest.raises(ValueError,match="PRECISION_POLICY"):
        PilotStructuralEPhasePlanV1("MSTAR_GEOMETRY_BOOTSTRAP",1,1.e-5,
            structural_precision_mode=BF16_SPATIAL).validate()

@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires CUDA BF16")
def test_bf16_spatial_checkpoint_backward_after_scope_exit():
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("requires native CUDA BF16")
    torch.manual_seed(23)
    model=field().cuda().eval()
    h,xyz,joints,codes=[x.cuda().requires_grad_() for x in (
        torch.randn(1,11,6),torch.randn(1,11,3),
        torch.randn(1,5,5),torch.randn(1,5,2,3))]
    mask=torch.tensor([[True,True,False,True,True]],device="cuda")
    args=(h,xyz,joints,codes,mask)
    ref=model(*args)
    params=(h,xyz,joints,codes,*model.parameters())
    target=torch.randn_like(ref.weights)
    ref_grads=torch.autograd.grad((ref.weights*target).sum(),params)
    with structural_precision_scope_v1(BF16_SPATIAL):
        got=model(*args)
    assert not spatial_bf16_active_v1()
    assert got.weights.dtype==torch.float32 and got.unnormalized_logits.dtype==torch.float32
    assert torch.equal(got.weights[:,:,2],torch.zeros_like(got.weights[:,:,2]))
    torch.testing.assert_close(got.weights.sum(-1),torch.ones_like(got.weights[...,0]))
    torch.testing.assert_close(got.weights,ref.weights,atol=.015,rtol=.05)
    grads=torch.autograd.grad((got.weights*target).sum(),params)
    for a,b in zip(grads,ref_grads):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a,b,atol=.035,rtol=.15)
    assert all(p.dtype==torch.float32 for p in model.parameters())
