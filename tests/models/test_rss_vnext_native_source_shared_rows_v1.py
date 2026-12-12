import pytest
from tools.truth_foundry.native_source_shared_rows_v1 import claim_shared_source_rows_v1 as claim

def go(r,p,*,node=0,mesh=0,skin=0,count=4,next_row=0):
    return claim(r,node=node,mesh=mesh,skin=skin,primitive=p,count=count,next_row=next_row)

def test_exact_reuse_not_material_or_index():
    r={};p={'attributes':{'POSITION':0,'NORMAL':1,'JOINTS_0':2,'WEIGHTS_0':3},'indices':4,'material':0}
    assert go(r,p)==(0,True)
    assert go(r,{**p,'indices':5,'material':1},next_row=4)==(0,False)
    assert go(r,p,node=1,next_row=4)==(4,True)

def test_distinct_accessor_not_welded():
    r={};p={'attributes':{'POSITION':0}};go(r,p)
    assert go(r,{'attributes':{'POSITION':1}},next_row=4)==(4,True)

@pytest.mark.parametrize('change',[{'attributes':{'POSITION':0,'NORMAL':2}}, {'targets':[{'POSITION':9}]}])
def test_conflicting_attributes_or_morph_hold(change):
    r={};p={'attributes':{'POSITION':0,'NORMAL':1}};go(r,p)
    with pytest.raises(ValueError,match='CONFLICT_HOLD'):go(r,{**p,**change},next_row=4)

def test_wrong_count_or_cursor_hold():
    r={};p={'attributes':{'POSITION':0}};go(r,p)
    with pytest.raises(ValueError,match='CONFLICT_HOLD'):go(r,p,count=3,next_row=4)
    with pytest.raises(ValueError,match='CONFLICT_HOLD'):go(r,p,next_row=0)
