import pytest
import torch

from models.rss_vnext.native_first_realization_v1 import combine_native_first_v1


def test_candidate_abstention_preserves_native_optimizer_gradient():
    native=torch.nn.Parameter(torch.tensor(2.))
    tessa=torch.nn.Parameter(torch.tensor(3.))
    def realize():
        raise ValueError("RSS_VNEXT_AUTO_COMPONENT_INVENTORY_UNCERTAIN")
    out=combine_native_first_v1(native_total=native.square(),realize=realize,native_skin_weight=1.)
    assert out.status=="EXTRACTION_ABSTAINED" and out.geometry is None and out.live is None
    out.total.backward()
    assert native.grad.item()==4. and tessa.grad is None


def test_realization_adds_each_loss_once_and_keeps_shared_gradient():
    axis=torch.nn.Parameter(torch.tensor(2.))
    tessa=torch.nn.Parameter(torch.tensor(3.))
    calls=[]
    def realize():
        calls.append(1)
        return {"total":tessa.square()},{"live_mstar_observation_coverage":torch.tensor(.5),
                                       "live_mstar_skin_observation":axis*tessa}
    out=combine_native_first_v1(native_total=axis.square(),realize=realize,native_skin_weight=1.)
    assert calls==[1] and out.status=="INDEXED_OBSERVED"
    assert out.total.item()==14.5
    out.total.backward()
    assert axis.grad.item()==4.75 and tessa.grad.item()==6.5


def test_zero_coverage_is_not_a_zero_skin_target():
    native=torch.nn.Parameter(torch.tensor(2.))
    tessa=torch.nn.Parameter(torch.tensor(3.))
    out=combine_native_first_v1(native_total=native.square(),
        realize=lambda:({"total":tessa.square()},{"live_mstar_observation_coverage":torch.tensor(0.)}),
        native_skin_weight=1.)
    assert out.status=="INDEXED_NO_SKIN_OBSERVATION" and out.total.item()==13.
    out.total.backward()
    assert native.grad.item()==4. and tessa.grad.item()==6.


@pytest.mark.parametrize("error",[
    ValueError("RSS_VNEXT_AUTO_COMPONENT_OPEN_SCENE_DRIFT"),
    ValueError("RSS_VNEXT_NATIVE_COMPONENT_INVENTORY_REQUIRED"),
    RuntimeError("CUDA out of memory"),
])
def test_unexpected_or_integrity_failure_is_not_an_abstention(error):
    def realize():
        raise error
    with pytest.raises(type(error),match=str(error)):
        combine_native_first_v1(native_total=torch.tensor(1.),realize=realize,native_skin_weight=1.)


def test_nonfinite_native_does_not_attempt_realization():
    def realize():
        pytest.fail("invalid native objective must fail before extraction")
    with pytest.raises(ValueError,match="NATIVE_FIRST_NATIVE_DOMAIN"):
        combine_native_first_v1(native_total=torch.tensor(float("nan")),realize=realize,native_skin_weight=1.)


def test_invalid_observation_without_coverage_fails_closed():
    with pytest.raises(ValueError,match="NATIVE_FIRST_OBSERVATION_DOMAIN"):
        combine_native_first_v1(native_total=torch.tensor(1.),
            realize=lambda:({"total":torch.tensor(2.)},{"live_mstar_observation_coverage":torch.tensor(0.),
                                                       "live_mstar_skin_observation":torch.tensor(0.)}),
            native_skin_weight=1.)
