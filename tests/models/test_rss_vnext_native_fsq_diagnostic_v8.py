import pytest
import torch
from models.mira.skin_fsq_codec_v6 import FiniteScalarQuantizer
from models.rss_vnext.native_fsq_diagnostic_v8 import native_fsq_rate_distortion_v8

def test_native_fsq_diagnostic_separates_quantization_pruning_and_fit():
    q=FiniteScalarQuantizer((5,5,5,5))
    z=torch.zeros(1,2,4,4);z[:,1]=4.
    ids=q(z)[1]
    t=torch.tensor([[1.,0.],[0.,1.]])
    c=torch.tensor([[.8,.2],[.2,.8]])
    h=torch.tensor([[.7,.3],[.3,.7]])
    s=t.clone()
    kw=dict(latent=z,token_ids=ids,quantizer=q,continuous_dense=c,
        hard_dense=h,hard_sparse=s,target=t,mass=torch.tensor([1.,3.]))
    r=native_fsq_rate_distortion_v8(**kw)
    assert r["continuous_to_source_tv"]==pytest.approx(.2)
    assert r["hard_dense_to_source_tv"]==pytest.approx(.3)
    assert r["hard_sparse_to_source_tv"]==0.
    assert r["quantization_only_tv"]==pytest.approx(.1)
    assert r["support_pruning_only_tv"]==pytest.approx(.3)
    assert r["slot_usage"][0]["used_symbols"]==2
    assert r["slot_usage"][0]["empirical_entropy_bits"]==pytest.approx(1.)
    assert r["bounded_latent_saturation_fraction"]==pytest.approx(.5)
    assert r["checkpoint_fit_or_capacity_admitted"] is False
    with pytest.raises(ValueError,match="TOKEN_DRIFT"):
        native_fsq_rate_distortion_v8(**{**kw,"token_ids":torch.zeros_like(ids)})
