import pytest
import torch
from models.rss_vnext.native_bind_parameter_v1 import factor_bind_matrix_v1, realize_bind_matrix_v1, inverse_bind_from_parameters_v1

def test_roundtrip_and_gradient():
    p=torch.tensor([[2.,3.,4.,1.,0.,0.,0.,1.,0.,4.6,-.2,.1,.01,-.05,.2]],dtype=torch.float64,requires_grad=True)
    b=realize_bind_matrix_v1(p)
    recovered=factor_bind_matrix_v1(b.detach())
    torch.testing.assert_close(realize_bind_matrix_v1(recovered),b.detach(),atol=1e-12,rtol=1e-12)
    m=inverse_bind_from_parameters_v1(p)
    torch.testing.assert_close(b@m,torch.eye(4,dtype=p.dtype)[None],atol=1e-12,rtol=1e-12)
    m.square().sum().backward();assert torch.isfinite(p.grad).all() and p.grad.abs().sum()>0

@pytest.mark.parametrize('kind',['reflection','singular','nonfinite','row'])
def test_invalid_matrix(kind):
    b=torch.eye(4)[None]
    if kind=='reflection':b[0,0,0]=-1
    elif kind=='singular':b[0,0,0]=0
    elif kind=='nonfinite':b[0,0,0]=float('nan')
    else:b[0,3,0]=1
    with pytest.raises(ValueError,match='NATIVE_BIND_'):factor_bind_matrix_v1(b)

def test_no_silent_degenerate_rotation():
    p=torch.zeros((1,15));p[0,3]=1;p[0,6]=1
    with pytest.raises(ValueError,match='ROTATION_HOLD'):realize_bind_matrix_v1(p)
