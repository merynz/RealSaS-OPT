import numpy as np
import pytest
from compiler.realsas_compiler_core.mechanics_attachment_socket_runtime_v1 import (
    transport_reference_host_local_anchor_v1,
)
from compiler.realsas_compiler_core.types import QualificationError


def test_reference_local_anchor_is_rest_world_offset_not_raw_local_vector():
    B=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    A=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
    b=np.array([10.,3.,-4.])
    a=np.array([-2.,6.,1.])
    l=np.array([1.,2.,3.])
    d=transport_reference_host_local_anchor_v1(bind_origin=b,bind_basis=B,
        reference_origin=a,reference_basis=A,host_local_P=l)
    np.testing.assert_allclose(d["bind_rest_world_offset"],B@l)
    np.testing.assert_allclose(d["reference_world_point"],a+A@l)
    assert d["position_replay_residual"]<1e-12
    assert d["bind_rest_world_basis"] is None
    assert np.linalg.norm(a+d["relative_rotation"]@l-d["reference_world_point"])>1.
    oriented=transport_reference_host_local_anchor_v1(bind_origin=b,bind_basis=B,
        reference_origin=a,reference_basis=A,host_local_P=l,host_local_basis=np.eye(3))
    assert oriented["orientation_replay_residual"]<1e-12
    with pytest.raises(QualificationError,match="BASIS_DOMAIN"):
        transport_reference_host_local_anchor_v1(bind_origin=b,bind_basis=B*2,
            reference_origin=a,reference_basis=A,host_local_P=l)
