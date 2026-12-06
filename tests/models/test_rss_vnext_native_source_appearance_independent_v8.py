import numpy as np
import pytest
from tools.truth_foundry.native_source_appearance_independent_v8 import (
    parameter_rgba, sample_rgba8, decode_png8)
from PIL import Image
from io import BytesIO

def test_linear_then_srgb():
    im=np.array([[[0,0,0,0],[255,255,255,255]]],dtype=np.uint8)
    q=parameter_rgba(im,[[.5,.5]],factor=[1,1,1,1],alpha_mode='BLEND',wrap_s=33071,wrap_t=33071)
    np.testing.assert_allclose(q,[[.7353569830524495]*3+[.5]],atol=1e-14)

@pytest.mark.parametrize('wrap,expected',[(10497,[1,0,1]),(33648,[0,1,1]),(33071,[0,1,1])])
def test_wrap_nearest(wrap,expected):
    im=np.array([[[0,0,0,0],[255,255,255,255]]],dtype=np.uint8)
    q=sample_rgba8(im,[[-.25,.5],[1.25,.5],[.75,.5]],wrap_s=wrap,mag=9728)
    np.testing.assert_array_equal(q[:,3],expected)

@pytest.mark.parametrize('mode,expected',[('OPAQUE',1),('BLEND',64/255),('MASK',0)])
def test_alpha_and_factor(mode,expected):
    im=np.full((1,1,4),128,dtype=np.uint8)
    v=parameter_rgba(im,[[.5,.5]],factor=[.5,1,1,.5],alpha_mode=mode)
    assert v[0,3]==expected
    assert v[0,0]<v[0,1]

def test_decode_exact_and_unsupported():
    pytest.importorskip('cv2')
    im=np.array([[[1,2,3,4],[255,0,128,127]]],dtype=np.uint8)
    b=BytesIO(); Image.fromarray(im).save(b,format='PNG')
    np.testing.assert_array_equal(decode_png8(b.getvalue()),im)
    with pytest.raises(ValueError,match='PNG_ONLY'):decode_png8(b'not png')

def test_invalid_sampler_and_uv():
    im=np.zeros((1,1,4),dtype=np.uint8)
    with pytest.raises(ValueError,match='SAMPLER_DOMAIN'):sample_rgba8(im,[[0,0]],mag=0)
    with pytest.raises(ValueError,match='UV_DOMAIN'):sample_rgba8(im,[[np.nan,0]])
