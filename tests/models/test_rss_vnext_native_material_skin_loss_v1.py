import torch
from models.rss_vnext.native_material_training_v1 import native_material_skin_loss_v1
from models.rss_vnext.sparse_skin_support_v1 import sparse_skin_support_v1


def test_native_area_weighted_skin_loss_and_ste_gradients_match_dense_reference():
    torch.manual_seed(31)
    logits=torch.randn(17,13,requires_grad=True)
    ref=logits.detach().clone().requires_grad_()
    gt=torch.rand(17,13)
    gt[gt<.4]=0.
    gt=gt/gt.sum(-1,keepdim=True)
    area=torch.rand(17);area[2]=0.;area/=area.sum()
    p=logits.softmax(-1);q=ref.softmax(-1)
    hard=sparse_skin_support_v1(p,max_influences=4,straight_through=True)
    expected_hard=sparse_skin_support_v1(q,max_influences=4,straight_through=False)+(q-q.detach())
    got=native_material_skin_loss_v1(p,hard,gt,area,max_pairs=39)
    kl=(gt*(gt.clamp_min(1.e-8).log()-q.clamp_min(1.e-8).log())).sum(-1)
    expected=(area*(kl+(expected_hard-gt).abs().sum(-1))).sum()
    torch.testing.assert_close(got,expected)
    got.backward();expected.backward()
    torch.testing.assert_close(logits.grad,ref.grad,rtol=1e-5,atol=1e-7)


def test_block_local_hard_ste_matches_old_actor_wide_surrogate():
    # More than 1024 rows forces the actual block path.
    torch.manual_seed(33)
    a=torch.randn(1031,9,requires_grad=True)
    b=a.detach().clone().requires_grad_()
    p=a.softmax(-1);q=b.softmax(-1)
    out=sparse_skin_support_v1(p,max_influences=3,straight_through=True)
    old=sparse_skin_support_v1(q,max_influences=3,straight_through=False)+(q-q.detach())
    assert torch.equal(out,old)
    target=torch.randn_like(out)
    (out*target).sum().backward();(old*target).sum().backward()
    torch.testing.assert_close(a.grad,b.grad)
