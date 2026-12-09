from dataclasses import dataclass
import numpy as np
import pytest
import torch
from tools.truth_foundry.native_factory_worker_packet_v8 import _encode_tree,_decode_tree

@dataclass(frozen=True)
class Fixture:
    points:torch.Tensor
    shape:tuple

def test_worker_packet_preserves_dtype_shape_bytes_and_tuple():
    a=np.array([[1.,-0.],[2.,3.]],np.float64)
    value={"record":Fixture(torch.tensor([True,False]),(1,2)), "np":a,
           "axis":torch.arange(12,dtype=torch.long).reshape(2,6),
           "optional":None, "nested":{2:[False,"native"]}}
    arrays={};types={"Fixture":Fixture}
    tree=_encode_tree(value,arrays,types)
    used=set();result=_decode_tree(tree,arrays,types,used)
    assert used==set(arrays)
    assert result["np"].tobytes()==a.tobytes()
    assert result["np"].dtype==a.dtype
    assert torch.equal(value["axis"],result["axis"])
    assert torch.equal(value["record"].points,result["record"].points)
    assert type(result["record"].shape) is tuple
    assert result["nested"]==value["nested"] and result["optional"] is None
    with pytest.raises(ValueError,match="UNSUPPORTED_TYPE"):
        _encode_tree(object(),{},types)
    with pytest.raises(ValueError,match="CPU_DATA"):
        _encode_tree(torch.ones(3,requires_grad=True),{},types)
    with pytest.raises(ValueError,match="ARRAY_DOMAIN"):
        _encode_tree(np.array([float("nan")]),{},types)
    with pytest.raises(ValueError,match="TREE_DOMAIN"):
        _decode_tree(["record","Unknown",{}],arrays,types,set())
