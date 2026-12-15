import torch
from models.rss_vnext.experts.mira.dual_skin_latent_v128 import DualSkinLatentV128, geometry_mix_v128


def test_matched_zero_output_and_encoder_permutation():
    torch.manual_seed(1)
    m=DualSkinLatentV128(8,10,16,16,64)
    h,x,j,p,par,c=torch.randn(5,8),torch.randn(5,3),torch.randn(4,10),torch.randn(4,3),torch.randn(4,3),torch.randn(4,4,4)
    w=geometry_mix_v128(torch.rand(5,4))
    zj=m.encode_joints(j,p,par,c);zv=m.encode_vertices(h,x,zj,w)
    assert zv.shape==(5,16) and zj.shape==(4,16)
    s,l=m.decode_latents(zv,zj);assert not s.count_nonzero() and not l.count_nonzero()
    q=torch.tensor([2,0,3,1]);zz=m.encode_vertices(h,x,zj[q],w[:,q]);torch.testing.assert_close(zz,zv)
    with torch.no_grad():m.relation[-1].weight.normal_()
    s,l=m.decode_latents(zv,zj);sp,lp=m.decode_latents(zv,zj[q]);torch.testing.assert_close(sp,s[:,q]);torch.testing.assert_close(lp,l[:,q])
    a,b=m.decode_latents(zv,zj[:3]);torch.testing.assert_close(a,s[:,:3]);torch.testing.assert_close(b,l[:,:3])


def test_source_mixture_changes_bottleneck_and_decoder_gradient():
    torch.manual_seed(2)
    m=DualSkinLatentV128(8,10,16,16,64)
    h,x,j,p,par,c=torch.randn(5,8),torch.randn(5,3),torch.randn(4,10),torch.randn(4,3),torch.randn(4,3),torch.randn(4,4,4)
    w=torch.eye(4)[torch.tensor([0,1,2,3,0])]; prior=torch.full_like(w,.25)
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    for step in range(2):
        opt.zero_grad();zj=m.encode_joints(j,p,par,c);zv=m.encode_vertices(h,x,zj,w);z0=m.encode_vertices(h,x,zj,prior)
        assert (zv-z0).abs().max()>.001
        s,l=m.decode_latents(zv,zj);loss=(s-(2*w-1)).square().mean()+l.square().mean();loss.backward()
        if step==1:
            assert m.vertex_out.weight.grad.norm()>0 and m.joint_encoder[0].weight.grad.norm()>0
        opt.step()
