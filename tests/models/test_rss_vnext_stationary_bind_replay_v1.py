import pytest
import torch
from models.rss_vnext.material_bind_relation_v1 import (
    MaterialBindRelationV1, require_stationary_bind_replay_v1,
    reference_skin_from_bind_relation_v1,
)
from models.rss_vnext.material_record_pose_v1 import bind_to_canonical_v1


def test_stationary_bind_court_checks_hard_skin_and_source_bind():
    b=torch.tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    j=torch.zeros(2,3)
    r=torch.eye(3).repeat(2,1,1)
    bind=MaterialBindRelationV1(b,j,r)
    ref=r.clone()
    ref[1]=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    skin=torch.tensor([[.5,.5],[0.,1.],[1.,0.]])
    y=bind_to_canonical_v1(b,skin,reference_skin_from_bind_relation_v1(bind,j,ref))
    limits=dict(bind_xyz=1e-6,bind_joint=1e-6,bind_basis=1e-6,reference_cycle=1e-6)
    errors=require_stationary_bind_replay_v1(bind,y,j,ref,skin,(b,j,r),limits=limits)
    assert all(float(x)==0. for x in errors.values())
    with pytest.raises(ValueError,match="REPLAY_HOLD"):
        require_stationary_bind_replay_v1(bind,y,j,ref,skin.flip(-1),(b,j,r),limits=limits)
    with pytest.raises(ValueError,match="FRAME_HOLD"):
        require_stationary_bind_replay_v1(bind,y,j,ref*0,skin,(b,j,r),limits=limits)
    with pytest.raises(ValueError,match="THRESHOLD"):
        require_stationary_bind_replay_v1(bind,y,j,ref,skin,(b,j,r),limits={})
