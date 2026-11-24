import pytest
import torch
from models.rss_vnext.live_mstar_native_observation_v1 import (
    propose_live_mstar_observation_v1,live_mstar_skin_observation_loss_v1,
)

def test_live_observation_stays_in_matched_component_and_recomputes():
    pytest.importorskip("trimesh")
    v=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                    [0.,0.,.01],[1.,0.,.01],[0.,1.,.01]])
    faces=torch.tensor([[0,1,2],[3,4,5]])
    args=dict(candidate_xyz=v,candidate_faces=faces,
        candidate_face_components=torch.tensor([0,1]),
        source_xyz=torch.tensor([[.2,.2,.009],[.2,.2,0.]]),
        source_normals=torch.tensor([[0.,0.,1.],[0.,0.,-1.]]),
        source_components=torch.tensor([7,7]),student_to_native=(7,19),source_span=1.)
    support=propose_live_mstar_observation_v1(**args)
    assert support.candidate_face_ids.tolist()==[0,-1]
    skin=torch.full((1,6,2),.5,requires_grad=True)
    loss,cov=live_mstar_skin_observation_loss_v1(support=support,
        candidate_faces=faces,candidate_skin=skin,
        target_skin=torch.tensor([[[1.,0.],[0.,1.]]]),source_mass=torch.tensor([.4,.6]))
    assert cov.item()==pytest.approx(.4)
    loss.backward()
    assert skin.grad[0,:3].abs().sum()>0
    assert skin.grad[0,3:].abs().sum()==0
    changed=v.clone();changed[:3,2]=.2
    new=propose_live_mstar_observation_v1(**{**args,"candidate_xyz":changed})
    assert not new.accepted.any()
