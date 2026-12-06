import pytest
import torch
from types import SimpleNamespace
from models.rss_vnext import native_material_training_v1 as n
from models.rss_vnext.material_record_codec_v1 import OpenMaterialRecordsV1,MaterialRecordCodeV1
from models.rss_vnext.material_record_exchange_v1 import CoupledMaterialRecordLatentsV1
from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1
from models.rss_vnext.material_observation_anatomical_frame_v1 import ObservationAnatomicalFrameV1
from models.rss_vnext.material_record_edit_v1 import MaterialEditPlanV1,prepare_material_edit_v1

def fixture():
    p=MaterialShapeProposalV1("a"*64,"b"*40,"c"*64,"d"*64,2,torch.tensor([[0,0,0]]),torch.zeros(1,32),
        torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.]]),torch.tensor([[0,1,2]]),torch.eye(4),torch.eye(4))
    frame=ObservationAnatomicalFrameV1(torch.tensor([1.,2.,3.]),torch.tensor(0.))
    h=torch.randn(3,8);opened=OpenMaterialRecordsV1(torch.zeros(3,1),p.vertices[:,None],h[:,None],h)
    ah=torch.randn(1,2,8);z=CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(torch.zeros(3,3,dtype=torch.long),h),ah)
    domain=SimpleNamespace(training=False,record_codec=SimpleNamespace(policy=SimpleNamespace(
        coordinate_space="ANATOMICAL_REFERENCE_V1",max_vertices=1)),vertex_cap=20,record_pointer=object(),
        decode_native_records_v1=lambda x:(opened,ah),record_proposal_features_v1=lambda *a:(h,None))
    model=SimpleNamespace(training=False,tessa=SimpleNamespace(material_domain=domain),iris=object())
    return model,p,frame,h,opened,ah,z

def test_proposal_recovery_preserves_indexed_proposal_and_predicted_frame():
    model,p,frame,h,*_=fixture()
    bank,f=n._recover_bootstrap_carrier_v8(model,object(),p,frame,max_faces=10)
    torch.testing.assert_close(bank.xyz,frame.points(p.validate()[1]))
    assert torch.equal(f,p.faces) and torch.equal(bank.features,h)
    with pytest.raises(ValueError,match="BUDGET_DOMAIN"):
        n._recover_bootstrap_carrier_v8(model,object(),p,frame,max_faces=0)

def test_empty_free_surface_recovery_uses_same_decoded_articulation(monkeypatch):
    from models.rss_vnext import material_record_replay_v1 as replay
    model,p,frame,h,opened,ah,z=fixture()
    monkeypatch.setattr(replay,"replay_material_records_v1",lambda *a,**k:SimpleNamespace(
        realized=opened.realize(),faces=torch.empty(0,3,dtype=torch.long)))
    domain=model.tessa.material_domain
    state=object();memory=torch.randn(1,2,8)
    class ReachedMechanics(Exception):pass
    def view(x,features,articulation):
        torch.testing.assert_close(x[0],frame.points(p.validate()[1]).to(h))
        assert torch.equal(features[0],h) and articulation is ah
        raise ReachedMechanics()
    domain.record_mechanics_view_v1=view
    kw=dict(observation_frame=frame,max_faces=10,max_steps_per_owner=4,max_candidate_slots=10)
    with pytest.raises(ValueError,match="BOOTSTRAP_GEOMETRY_HOLD"):
        n._decode_record_bind_mechanics_v1(model,state,p,z,memory,**kw)
    with pytest.raises(ReachedMechanics):
        n._decode_record_bind_mechanics_v1(model,state,p,z,memory,allow_proposal_recovery=True,**kw)
    def budget(*a,**k):raise ValueError("MATERIAL_POINTER_OWNER_BUDGET_HOLD")
    monkeypatch.setattr(replay,"replay_material_records_v1",budget)
    with pytest.raises(ValueError,match="POINTER_OWNER_BUDGET"):
        n._decode_record_bind_mechanics_v1(model,state,p,z,memory,allow_proposal_recovery=True,**kw)
