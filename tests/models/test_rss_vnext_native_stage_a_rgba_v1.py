import pytest
import torch
from models.rss_vnext.realsas_single_reference_stage_a_v1 import (
    native_alpha_straight_rgba_v1,composite_white,
)


def test_white_composite_inverse_preserves_white_foreground_and_fractional_alpha():
    rgb=torch.tensor([[[[1.,.2,0.]],[[1.,.5,0.]],[[1.,.8,0.]]]])
    alpha=torch.tensor([[[[1.,.5,0.]]]])
    expected=torch.cat((rgb,alpha),1)
    reconstructed=native_alpha_straight_rgba_v1(composite_white(expected),alpha)
    torch.testing.assert_close(reconstructed,expected,atol=1e-6,rtol=0)


def test_alpha_is_not_color_key_or_invented_mask():
    rgb=torch.ones(1,3,2,2)
    alpha=torch.full((1,1,2,2),.25)
    rgba=native_alpha_straight_rgba_v1(rgb,alpha)
    torch.testing.assert_close(rgba[:,3:4],alpha,atol=0,rtol=0)
    torch.testing.assert_close(rgba[:,:3],rgb,atol=0,rtol=0)
    with pytest.raises(ValueError,match="COMPOSITE_DOMAIN"):
        native_alpha_straight_rgba_v1(rgb,alpha+1)
