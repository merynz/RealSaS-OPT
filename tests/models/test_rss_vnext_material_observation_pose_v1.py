import torch
import pytest
from types import SimpleNamespace
from models.rss_vnext import material_observation_pose_v1 as m


def test_observation_pose_replay_keeps_actual_material_rows(monkeypatch):
    monkeypatch.setattr(m,"axis_sequence_digest_v1",lambda seq:"a"*64)
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=torch.tensor([[0,1,2]])
    p=torch.zeros(1,3)
    w=torch.ones(1,3,1)
    memory=torch.zeros(1,2,4)
    matrices=torch.eye(4)[None]
    matrices[0,:3,3]=torch.tensor([3.,-2.,1.])
    outcome=dict(bind_relation=SimpleNamespace(xyz=x,joint_xyz=p),
        faces=f,mechanics=dict(seq=None,hard=w,parents=(-1,)),condition_memory=memory)
    posed=m.bind_to_canonical_v1(x,w[0],matrices)
    pose=m.MaterialObservationPoseV1(matrices,posed,m.tensor_sha256_v1(f),
        m.tensor_sha256_v1(x),m.tensor_sha256_v1(p),"a"*64",m.tensor_sha256_v1(memory))
    torch.testing.assert_close(m.replay_v8_observation_pose_v1(outcome,pose,w[0]),x+matrices[0,:3,3])
    with pytest.raises(ValueError,match="PARENT_DRIFT"):
        m.replay_v8_observation_pose_v1(dict(outcome,faces=f[:,[0,2,1]]),pose,w[0])
