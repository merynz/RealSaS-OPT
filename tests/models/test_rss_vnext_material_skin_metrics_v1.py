import pytest
import torch
from models.rss_vnext.material_skin_metrics_v1 import surface_skin_metrics_v1,stationary_skin_limit_v1


def test_total_variation_ignores_unused_joint_columns():
    for j in (20,100,495):
        p=torch.zeros(1,2,j);t=p.clone();p[...,0]=1.;t[...,1]=1.
        m=torch.tensor([[.25,.75]])
        r=surface_skin_metrics_v1(p,t,m)
        assert r["tv"].item()==1.
        assert r["mae"].item()==pytest.approx(2/j)
        assert surface_skin_metrics_v1(t,t,m)["tv"].item()==0.


def test_tv_weights_surface_mass_and_preserves_per_vertex_error():
    p=torch.tensor([[[1.,0.],[1.,0.]]]);t=torch.tensor([[[1.,0.],[0.,1.]]])
    r=surface_skin_metrics_v1(p,t,torch.tensor([[.98,.02]]))
    assert r["tv"].item()==pytest.approx(.02)
    assert r["vertex_tv"].tolist()==[[0.,1.]]
    with pytest.raises(ValueError,match="NORMALIZATION"):
        surface_skin_metrics_v1(p,t,torch.ones(1,2))


def test_canonical_threshold_never_inherits_old_mae():
    old={"max_admitted_source_codec_weight_mae":.01}
    assert stationary_skin_limit_v1(old,canonical=False)==.01
    with pytest.raises(ValueError,match="weight_tv"):
        stationary_skin_limit_v1(old,canonical=True)
    assert stationary_skin_limit_v1({"max_admitted_source_codec_weight_tv":.1},canonical=True)==.1


def test_chunked_tv_matches_full_reference():
    torch.manual_seed(19)
    p=torch.rand(1,57,495);p=p/p.sum(-1,keepdim=True)
    t=torch.rand_like(p);t=t/t.sum(-1,keepdim=True)
    m=torch.rand(1,57);m=m/m.sum(-1,keepdim=True)
    for chunk in (1,8,128):
        got=surface_skin_metrics_v1(p,t,m,vertex_chunk=chunk)
        expected=(p.double()-t.double()).abs().sum(-1)*.5
        torch.testing.assert_close(got["vertex_tv"],expected)
        torch.testing.assert_close(got["tv"],(expected*m.double()).sum())
