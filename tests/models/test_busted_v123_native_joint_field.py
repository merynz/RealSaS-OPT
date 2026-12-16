"""Scoped V123 candidate contract; no product or training admission."""
import torch
from models.rss_vnext.experts.mira.native_joint_field_v123 import (
    NativeJointFieldV123, decode_native_joint_field_v123,
)


def test_v123_joint_address_permutation_and_variable_extent():
    torch.manual_seed(123)
    model = NativeJointFieldV123(16, 24, 16, width=32).eval()
    h, xyz = torch.randn(17,16), torch.randn(17,3)
    j, piv, par = torch.randn(9,24), torch.randn(9,3), torch.randn(9,3)
    codes = torch.randint(-2,3,(9,4,4)).float()/2
    s,w = model(h,xyz,j,piv,par,codes)
    perm = torch.randperm(9)
    sp,wp = model(h,xyz,j[perm],piv[perm],par[perm],codes[perm])
    inv=perm.argsort()
    torch.testing.assert_close(sp[:,inv],s,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(wp[:,inv],w,atol=1e-6,rtol=1e-5)
    ss,ww = model(h,xyz,j[:5],piv[:5],par[:5],codes[:5])
    torch.testing.assert_close(ss,s[:,:5],atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(ww,w[:,:5],atol=1e-6,rtol=1e-5)
    p,_,_ = decode_native_joint_field_v123(s,w)
    pp,_,_ = decode_native_joint_field_v123(sp,wp)
    torch.testing.assert_close(pp[:,inv],p,atol=1e-6,rtol=1e-5)


def test_v123_source_free_hard_support_reports_fallback_and_cap():
    s=torch.tensor([[-1.,-2.,-3.],[1.,2.,-1.],[3.,2.,1.]])
    w=torch.tensor([[0.,100.,100.],[0.,1.,100.],[0.,1.,100.]])
    p,empty,over=decode_native_joint_field_v123(s,w,cap=2)
    assert empty.tolist()==[True,False,False]
    assert over.tolist()==[False,False,True]
    assert (p>0).tolist()==[[True,False,False],[True,True,False],[True,True,False]]
    torch.testing.assert_close(p.sum(-1),torch.ones(3))
