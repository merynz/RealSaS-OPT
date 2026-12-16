from __future__ import annotations

import pytest
import torch

from models.mira.skin_fsq_codec_v6 import (
    MIRASkinFSQCodecConfig, MIRASkinFSQCodecV6,
)
from models.rss_vnext.mira_sparse_source_fsq_v1 import (
    sparse_source_fsq_latents_v1,
    sparse_source_ste_fsq_tokens_v1,
)


def test_pieta_sparse_codec_type_identity_is_exact_product_codec_not_alias():
    """Regression: real V6 failed at MIRA_SPARSE_SOURCE_CODEC_TYPE on Colab.

    The product model, source FSQ bridge and source-native diagnostic must use
    the same Python class object, not duplicate module namespaces.
    """
    from models.rss_vnext.unified_character_model import (
        MIRASkinFSQCodecV6 as ProductCodec,
    )
    from models.rss_vnext import mira_sparse_source_fsq_v1 as sparse
    from models.rss_vnext import pieta_source_mira_decoder_court_v1 as pieta
    assert ProductCodec is MIRASkinFSQCodecV6
    assert sparse.MIRASkinFSQCodecV6 is ProductCodec
    assert pieta.MIRASkinFSQCodecV6 is ProductCodec


def _case(seed: int = 233, all_positive_joint_zero: bool = False):
    torch.manual_seed(seed)
    b, v, j = 2, 13, 9
    codec = MIRASkinFSQCodecV6(MIRASkinFSQCodecConfig(
        vertex_feature_dim=7,joint_feature_dim=25,hidden_dim=24,
    ))
    vf = torch.randn(b,v,7)
    jf = torch.randn(b,j,25)
    idx = torch.stack([torch.randperm(j)[:4] for _ in range(b*v)]).reshape(b,v,4)
    if all_positive_joint_zero:
        idx[:,:,0] = 0
        for bi in range(b):
            for vi in range(v):
                choices = [x for x in range(1,j) if x not in idx[bi,vi,1:].tolist()]
                if not choices:
                    raise AssertionError("toy construction")
                for slot in range(1,4):
                    while 0 in idx[bi,vi,1:].tolist():
                        zero_slot = (idx[bi,vi,1:] == 0).nonzero()[0].item()+1
                        idx[bi,vi,zero_slot] = choices[0]
    weights = torch.rand(b,v,4)
    weights /= weights.sum(-1,keepdim=True)
    dense = torch.zeros((b,v,j)).scatter_add(2,idx,weights)
    area = torch.rand(b,v)
    area[:,0] = 0
    return codec,vf,jf,idx,weights,dense,area


@pytest.mark.parametrize("all_positive_joint_zero",[False,True])
def test_sparse_encoder_replays_exact_dense_latents_tokens_and_grads(all_positive_joint_zero):
    codec,vf,jf,idx,weights,dense,area = _case(
        all_positive_joint_zero=all_positive_joint_zero,
    )
    want = codec._encode_latent(dense,vf,jf,surface_vertex_mass=area)
    got = sparse_source_fsq_latents_v1(codec,idx,weights,vf,jf,
                                      surface_vertex_mass=area,rank_window=3)
    torch.testing.assert_close(got,want,rtol=2e-5,atol=2e-5)
    ids, codes, qloss = sparse_source_ste_fsq_tokens_v1(
        codec,idx,weights,vf,jf,surface_vertex_mass=area,rank_window=3,
    )
    with torch.no_grad():
        want_ids,want_codes,want_q = codec.source_ste_tokens_with_quantization_loss_v1(
            dense,vf,jf,surface_vertex_mass=area,
        )
    assert torch.equal(ids,want_ids)
    torch.testing.assert_close(codes,want_codes,atol=1e-6,rtol=0)
    torch.testing.assert_close(qloss,want_q,atol=1e-6,rtol=1e-6)
    (got.square().mean()+qloss).backward()
    assert codec.vertex_encode[0].weight.grad is not None
    assert torch.isfinite(codec.vertex_encode[0].weight.grad).all()
    assert torch.any(codec.vertex_encode[0].weight.grad != 0)
    assert torch.isfinite(codec.latent_head.weight.grad).all()


def test_sparse_codec_rejects_duplicate_positive_joint_and_invalid_mass():
    codec,vf,jf,idx,weights,_,area = _case()
    idx[0,0,1] = idx[0,0,0]
    with pytest.raises(ValueError,match="DUPLICATE_POSITIVE_JOINT"):
        sparse_source_fsq_latents_v1(codec,idx,weights,vf,jf,surface_vertex_mass=area)
    idx[0,0,1] = 8 if idx[0,0,0] != 8 else 7
    area.zero_()
    with pytest.raises(ValueError,match="DOMAIN_INVALID"):
        sparse_source_fsq_latents_v1(codec,idx,weights,vf,jf,surface_vertex_mass=area)

def test_v105_influence_pool_matches_dense_reference_and_keeps_empty_joints():
    import torch
    from models.mira.skin_fsq_codec_v6 import MIRASkinFSQCodecV6,MIRASkinFSQCodecConfig
    from models.rss_vnext.mira_sparse_source_fsq_v1 import sparse_source_influence_fsq_latents_v1
    torch.manual_seed(105)
    codec=MIRASkinFSQCodecV6(MIRASkinFSQCodecConfig(7,5,hidden_dim=16))
    v=torch.randn(1,5,7,requires_grad=True)
    j=torch.randn(1,4,5,requires_grad=True)
    target=torch.tensor([[[1.,0.,0.,0.],[.25,.75,0.,0.],[0.,1.,0.,0.],
                         [0.,0.,1.,0.],[1.,0.,0.,0.]]])
    area=torch.tensor([[.1,.2,.3,0.,.4]])
    w,ix=target.topk(2,dim=-1)
    actual=sparse_source_influence_fsq_latents_v1(codec,ix,w,v,j,surface_vertex_mass=area)
    dense=codec.vertex_encode(torch.cat((v[:,None].expand(1,4,5,7),
        target.transpose(1,2)[...,None]),dim=-1))
    mass=target.transpose(1,2)*area[:,None]
    total=mass.sum(-1)
    denom=torch.where(total>0,total,torch.ones_like(total))
    mean=(dense*mass[...,None]).sum(2)/denom[...,None]
    maximum=dense.masked_fill(~(mass>0)[...,None],-torch.inf).amax(2)
    maximum=torch.where((total>0)[...,None],maximum,torch.zeros_like(maximum))
    expected=codec.latent_head(torch.cat((mean,maximum,codec.joint_encode(j)),dim=-1)).reshape_as(actual)
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-6)
    actual.square().sum().backward()
    assert torch.isfinite(v.grad).all() and v.grad.abs().sum()>0 and not v.grad[0,3].any()
    assert torch.isfinite(j.grad).all() and j.grad[0,3].abs().sum()>0
    assert torch.isfinite(codec.latent_head.weight.grad).all()
