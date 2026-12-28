"""Public synthetic tests: no real actor, fit, source data or W32 loader."""
import numpy as np
import pytest
from models.rss_vnext.mars_amplitude_rows_v1 import (
    FullAmplitudeRowsV1, compact_weight_digest_v1, decode_full_amplitudes_v1,
    replace_compact_rows_v1,
)

M="1"*64
G="2"*64
def sample():
    w=np.array([[.5,.5,0.],[.25,.25,.5],[0.,0.,1.]])
    c=FullAmplitudeRowsV1(M,G,compact_weight_digest_v1(w),3,3,
                         np.array([1]),np.array([[2.,1.,0.]],np.float16))
    return w,c

def test_exact_explicit_replacement_and_immutable():
    w,c=sample()
    r=replace_compact_rows_v1(w,c,material_scope_sha256=M,graph_scope_sha256=G)
    assert np.array_equal(r[[0,2]],w[[0,2]])
    np.testing.assert_allclose(r[1],[.8,.2,0],atol=0,rtol=1e-15)
    assert np.array_equal(w[1],[.25,.25,.5])
    for a in [c.row_index,c.amplitude,r]:
        assert not a.flags.writeable
        with pytest.raises(ValueError):a.flags.writeable=True

def test_stable_full_amplitudes_and_invariance():
    a=np.array([[1e308,1e308,0],[1e-308,2e-308,0],[0,0,1]],np.float64)
    w=decode_full_amplitudes_v1(a)
    np.testing.assert_allclose(w,[[.5,.5,0],[.2,.8,0],[0,0,1]])
    np.testing.assert_allclose(decode_full_amplitudes_v1([[1.,2.,3.]]),
                               decode_full_amplitudes_v1([[5.,10.,15.]]))
    assert np.array_equal(w.sum(1),np.ones(3))
    assert not w.flags.writeable

def test_empty_carrier_is_explicit_noop():
    w,_=sample()
    c=FullAmplitudeRowsV1(M,G,compact_weight_digest_v1(w),3,3,
                         np.empty(0,np.int32),np.empty((0,3),np.float32))
    assert decode_full_amplitudes_v1(c.amplitude).shape==(0,3)
    out=replace_compact_rows_v1(w,c,material_scope_sha256=M,graph_scope_sha256=G)
    assert np.array_equal(out,w) and not out.flags.writeable

def test_scope_base_pin_and_extent():
    w,c=sample()
    for ms,gs in [("3"*64,G),(M,"3"*64)]:
        with pytest.raises(ValueError):replace_compact_rows_v1(w,c,material_scope_sha256=ms,graph_scope_sha256=gs)
    with pytest.raises(ValueError):replace_compact_rows_v1(w[::-1],c,material_scope_sha256=M,graph_scope_sha256=G)
    with pytest.raises(ValueError):replace_compact_rows_v1(w[:2],c,material_scope_sha256=M,graph_scope_sha256=G)
    assert compact_weight_digest_v1(w)==compact_weight_digest_v1(w.astype(np.float32))
    assert compact_weight_digest_v1(w.astype(">f8"))==compact_weight_digest_v1(w)
    assert compact_weight_digest_v1(w)!=compact_weight_digest_v1(w[:,::-1])

@pytest.mark.parametrize("ix,amp",[
    ([1,1],[[1.,0,0],[0,1.,0]]),
    ([2,1],[[1.,0,0],[0,1.,0]]),
    ([-1],[[1.,0,0]]),([3],[[1.,0,0]]),
    (np.array([1.]),[[1.,0,0]]),
    ([1],[[1.,-1.,0]]),([1],[[0.,0,0]]),([1],[[1.,np.nan,0]]),([1],[[1.,np.inf,0]]),
    ([1],[[1.,0]]),([1],[[1,0,0]]),
    ([1],np.array([[1.,0.,0.]],dtype=object)),
])
def test_bad_carriers(ix,amp):
    w,_=sample()
    with pytest.raises(ValueError):
        FullAmplitudeRowsV1(M,G,compact_weight_digest_v1(w),3,3,np.asarray(ix),np.asarray(amp))

@pytest.mark.parametrize("a",[np.zeros((1,3)),np.array([[1.,-1.,2.]]),
    np.array([[1.,np.nan,2.]]),np.array([[1.,np.inf,0]]),np.array([[1,2,3]]),
    np.array([[1+2j,0,0]])])
def test_bad_full_amplitude(a):
    with pytest.raises(ValueError):decode_full_amplitudes_v1(a)

def test_bad_base_and_scope():
    w,c=sample()
    with pytest.raises(ValueError):compact_weight_digest_v1(w*2)
    with pytest.raises(ValueError):FullAmplitudeRowsV1("bad",G,compact_weight_digest_v1(w),3,3,[1],[[1.,0,0]])
    with pytest.raises(ValueError):FullAmplitudeRowsV1(M,G,compact_weight_digest_v1(w),0,3,[1],[[1.,0,0]])
    with pytest.raises(ValueError):replace_compact_rows_v1(w*2,c,material_scope_sha256=M,graph_scope_sha256=G)
