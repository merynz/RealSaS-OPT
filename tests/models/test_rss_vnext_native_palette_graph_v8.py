import numpy as np
import pytest
from tools.truth_foundry.native_palette_graph_v8 import project_native_palette_graph_v8 as project


def test_projection_skips_only_nonpalette_ancestors():
    r=project(np.array([-1,0,1,2,-1,4]),np.array([3,0,5]))
    assert r['source_parent_nodes']==[0,-1,-1]
    assert r['source_nonpalette_ancestor_paths']==[[2,1],[],[4]]
    assert r['axis_nodes']==[0,5,3] and r['axis_parents']==[-1,-1,0]
    assert r['palette_to_axis']==[2,0,1] and not r['teacher_admission']


def test_caller_order_preserved_and_checked():
    p=np.array([-1,0,0]); j=np.array([2,0,1])
    assert project(p,j,[0,1,2])['axis_parents']==[-1,0,0]
    with pytest.raises(ValueError,match='PARENT_ORDER'):project(p,j,[1,0,2])
    with pytest.raises(ValueError,match='AXIS_ADDRESS'):project(p,j,[0,0,2])


def test_hidden_nonpalette_cycle_rejected():
    with pytest.raises(ValueError,match='GRAPH_CYCLE'):project(np.array([-1,2,1]),np.array([0]))


@pytest.mark.parametrize('p,j',[([-1,2],[0]),([-1,0],[0,0]),([-1,0],[-1]),([-1,0],[2])])
def test_invalid_addresses(p,j):
    with pytest.raises(ValueError,match='GRAPH_DOMAIN'):project(np.array(p),np.array(j))
