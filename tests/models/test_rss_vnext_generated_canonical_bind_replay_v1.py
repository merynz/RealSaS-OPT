import pytest
import torch
from models.rss_vnext.material_bind_relation_v1 import (
    MaterialBindRelationV1, require_generated_bind_replay_v1,
    reference_skin_from_bind_relation_v1,
)
from models.rss_vnext.material_record_pose_v1 import bind_to_canonical_v1


def test_generated_bind_replay_and_rigid_hierarchy_are_distinct_courts():
    b=torch.tensor([[1.,0.,0.],[2.,0.,0.],[0.,1.,0.]])
    j=torch.tensor([[0.,0.,0.],[1.,0.,0.]])
    r=torch.eye(3).repeat(2,1,1)
    bind=MaterialBindRelationV1(b,j,r)
    ref=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]).repeat(2,1,1)
    a=torch.tensor([[0.,0.,0.],[0.,1.,0.]])
    w=torch.tensor([[.5,.5],[0.,1.],[1.,0.]])
    limits=dict(reference_cycle=1e-6,rigid_local_offset=1e-6)
    m=reference_skin_from_bind_relation_v1(bind,a,ref)
    y=bind_to_canonical_v1(b,w,m)
    p,actual,errors=require_generated_bind_replay_v1(bind,y,a,ref,w,(-1,0),limits=limits)
    torch.testing.assert_close(p,y)
    torch.testing.assert_close(actual,m)
    assert all(float(v)==0. for v in errors.values())
    # Perfect surface replay can still conceal incompatible bone offsets.
    bad=a.clone();bad[1,1]=2.
    yy=bind_to_canonical_v1(b,w,reference_skin_from_bind_relation_v1(bind,bad,ref))
    with pytest.raises(ValueError,match="REPLAY_HOLD"):
        require_generated_bind_replay_v1(bind,yy,bad,ref,w,(-1,0),limits=limits)
    with pytest.raises(ValueError,match="FRAME_HOLD"):
        require_generated_bind_replay_v1(bind,y,a,ref*0,w,(-1,0),limits=limits)
