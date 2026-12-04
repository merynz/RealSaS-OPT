import torch
from types import SimpleNamespace
from models.rss_vnext.material_slr_v1 import MaterialSLRHeadV1


def test_predicted_slr_context_keeps_face_and_vertex_domains_and_gradients():
    torch.manual_seed(7)
    x=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]])
    f=torch.tensor([[0,1,2],[0,3,1]])
    h=torch.randn(1,4,8,requires_grad=True)
    head=MaterialSLRHeadV1(8)
    pred=head(SimpleNamespace(xyz=x,surface_h=h),f)
    fh,vh=head.mechanical_context(pred,x,f)
    assert fh.shape==(2,8) and vh.shape==(1,4,8)
    torch.testing.assert_close(vh[0,2],fh[0])
    torch.testing.assert_close(vh[0,0],fh.mean(0))
    (fh.square().sum()+vh.square().sum()).backward()
    for p in (head.role.weight,head.instance.weight,head.mechanical_projection.weight,h):
        assert p.grad is not None and bool(torch.isfinite(p.grad).all())
