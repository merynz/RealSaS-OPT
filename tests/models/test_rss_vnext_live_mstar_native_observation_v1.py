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


def test_qmas_live_transport_rejects_ambiguous_material_without_skin_target():
    from dataclasses import replace
    from models.rss_vnext.qualified_material_address_v1 import MaterialAddressStatusV1 as S
    v=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                    [0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                    [0.,0.,.2],[1.,0.,.2],[0.,1.,.2]])
    f=torch.tensor([[0,1,2],[3,4,5],[6,7,8]])
    support=propose_live_mstar_observation_v1(
        candidate_xyz=v,candidate_faces=f,candidate_face_components=torch.zeros(3,dtype=torch.long),
        source_xyz=torch.tensor([[.2,.2,0.],[.2,.2,.2]]),
        source_normals=torch.tensor([[0.,0.,1.],[0.,0.,1.]]),
        source_components=torch.tensor([7,7]),student_to_native=(7,),source_span=1.,
        policy="QMAS_GEOMETRIC_GATE_V1")
    assert support.address_status.tolist()==[S.AMBIGUOUS,S.INFERRED_LOCAL]
    assert support.candidate_face_ids.tolist()==[-1,2]
    skin=torch.full((1,9,2),.5,requires_grad=True)
    kw=dict(candidate_faces=f,candidate_skin=skin,
            target_skin=torch.tensor([[[1.,0.],[0.,1.]]]),source_mass=torch.tensor([.4,.6]))
    loss,cov=live_mstar_skin_observation_loss_v1(support=support,**kw)
    assert cov.item()==pytest.approx(.6)
    loss.backward()
    assert skin.grad[0,:6].abs().sum()==0 and skin.grad[0,6:].abs().sum()>0
    with pytest.raises(ValueError,match="STATUS_DRIFT"):
        live_mstar_skin_observation_loss_v1(support=replace(support,accepted=torch.ones(2,dtype=torch.bool)),**kw)


def test_qmas_zero_support_returns_no_derived_loss():
    v=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                    [0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=torch.tensor([[0,1,2],[3,4,5]])
    support=propose_live_mstar_observation_v1(
        candidate_xyz=v,candidate_faces=f,candidate_face_components=torch.zeros(2,dtype=torch.long),
        source_xyz=torch.tensor([[.2,.2,0.]]),source_normals=torch.tensor([[0.,0.,1.]]),
        source_components=torch.tensor([7]),student_to_native=(7,),source_span=1.,
        policy="QMAS_GEOMETRIC_GATE_V1")
    loss,cov=live_mstar_skin_observation_loss_v1(support=support,candidate_faces=f,
        candidate_skin=torch.full((1,6,2),.5),target_skin=torch.tensor([[[1.,0.]]]),
        source_mass=torch.ones(1))
    assert loss is None and cov.item()==0.
