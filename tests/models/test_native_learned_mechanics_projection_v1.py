import numpy as np
import pytest
from tools.truth_foundry.native_learned_mechanics_projection_v1 import remap_mechanical_actions_v1

def test_mechanical_address_transport_preserves_unknown_and_rejects_removed():
    m=np.array([0,1,-1,2],np.int64)
    assert remap_mechanical_actions_v1(m,np.array([-1,3,0,1],np.int64)).tolist()==[-1,2,0,1]
    with pytest.raises(ValueError,match="REFERENCE_OMITTED_HOLD"):
        remap_mechanical_actions_v1(m,np.array([2],np.int64))
    with pytest.raises(ValueError,match="REFERENCE_ADDRESS"):
        remap_mechanical_actions_v1(m,np.array([4],np.int64))
