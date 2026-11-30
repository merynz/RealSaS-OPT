import numpy as np
import pytest
from models.rss_vnext.experts.axis.rig_forest_address_v1 import RigForestAddressV1

def test_three_roots_preserve_all_native_nodes():
    f=RigForestAddressV1.from_native([10,20,30,40,50,60],[-1,0,-1,2,-1,4])
    assert f.roots==(0,2,4)
    assert f.root_owner==(0,0,2,2,4,4)
    assert f.parents==(-1,0,-1,2,-1,4)
    assert f.chain_path(2,3)==(2,3)
    with pytest.raises(ValueError,match="CROSS_ROOT"):f.chain_path(0,3)
    assert f.parent_token_mask(3,pointer_capacity=6).tolist()==[True,True,True,True,False,False,False]

def test_nubia_size_capacity_does_not_assert_gpu_fit():
    n=1207
    p=np.arange(n)-1
    p[[500,900]]=-1
    f=RigForestAddressV1.from_native(np.arange(n),p)
    r=f.capacity(tokens_per_joint=4,auxiliary_event_reserve=512)
    assert r["minimum_sequence"]==7250 and r["reserved_sequence"]==7754
    assert r["roots"]==3 and r["within_architecture_maximum"]
    assert not r["memory_qualified"] and not r["grammar_qualified"]

def test_future_parent_rejected():
    with pytest.raises(ValueError,match="CAUSAL_PARENT"):
        RigForestAddressV1.from_native([1,2],[-1,1])
