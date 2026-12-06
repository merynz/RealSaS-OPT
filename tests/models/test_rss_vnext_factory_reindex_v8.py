import torch
from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
from models.rss_vnext.native_material_appearance_v1 import NativeMaterialAppearanceV1
from models.rss_vnext.material_domain_v1 import MaterialDomainV1
from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1
from tools.truth_foundry.native_factory_reindex_v8 import reindex_native_payload_v8,measure_native_reindex_payload_v8

def fixture():
    x=torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.]])
    x=torch.cat((x,x))
    f=torch.tensor([[0,1,2],[3,4,5]])
    w=NativeFaceLayerSamplesV1(x,f,torch.tensor([0,1]),torch.tensor([0,1]),torch.tensor([0,1]),
        torch.tensor([[.2,.3,.5],[.1,.6,.3]]),"a"*64,"b"*64)
    a=NativeMaterialAppearanceV1(w.sample_face_ids,w.sample_barycentric,
        torch.tensor([[1.,0.,0.,1.],[0.,1.,0.,1.]]),torch.ones(2),"c"*64)
    j=torch.tensor([[0.,0.,0.],[0.,.3,0.],[.2,0.,0.]])
    skin=torch.tensor([[1.,0.,0.],[0.,1.,0.],[.5,.5,0.],[0.,0.,1.],[0.,0.,1.],[0.,0.,1.]])
    domain=MaterialDomainV1(width=16,latent_width=8,heads=2,pool_tokens=2,layers=1,
        axis_width=16,axis_surface_tokens=2,role_count=19,vertex_cap=32,joint_cap=8,plane_channels=4,
        record_policy=MaterialRecordPolicyV1((0.,0.,0.),1.,4,"ANATOMICAL_REFERENCE_V1"),record_code_width=8).eval()
    payload=dict(witness=w,xyz=x.double(),skin=skin,joint_xyz=j.double(),parents=torch.tensor([-1,0,-1]),
        role_ids=torch.tensor([0,1,-1]),frames=torch.tensor([[1.,0.,0.,0.,1.,0.]]).repeat(3,1),
        dof=torch.zeros(3,9),appearance=a,bind_context=None)
    return domain,payload

def test_reindex_preserves_two_coincident_sheets_and_corner_sample_identity():
    _,p=fixture();w=p["witness"]
    vp=torch.tensor([4,0,5,1,3,2]);fp=torch.tensor([1,0]);jp=torch.tensor([1,2,0]);rot=torch.tensor([1,2])
    q=reindex_native_payload_v8(p,vp,fp,jp,rot)
    r=q["witness"]
    torch.testing.assert_close(r.replay()[0],w.replay()[0])
    assert r.face_component_ids.tolist()==[1,0]
    assert len(r.vertices)==6 and len(torch.unique(r.vertices,dim=0))==3
    assert q["parents"].tolist()==[2,-1,-1]
    torch.testing.assert_close(q["skin"],p["skin"][vp][:,jp])
    a=q["appearance"]
    torch.testing.assert_close((r.vertices[r.faces[a.face_ids]]*a.barycentric[...,None]).sum(1),w.replay()[0])
    assert torch.equal(a.rgba,p["appearance"].rgba)

def test_actual_coupled_encoder_reindex_diagnostic_reports_same_actor_only():
    torch.manual_seed(7)
    domain,p=fixture()
    with torch.no_grad():
        domain.record_pointer.stop.weight.zero_();domain.record_pointer.stop.bias.fill_(100.)
    before=torch.random.get_rng_state().clone()
    r=measure_native_reindex_payload_v8(domain,p,seed=9,draws=3,max_faces=10,max_steps_per_owner=3)
    assert r["source_vertices"]==6 and r["base_records"]==2
    for row in r["draws"]:
        assert row["same_record_membership"] and row["matched_vertex_count"]==6
        assert row["slot_order_changed_vertices"]==0
        assert row["record_latent_error"]["max_abs"]<1e-5
        assert row["articulation_latent_error"]["max_abs"]<1e-5
        assert row["oracle_count_xyz_error_anatomical"]["max_abs"]<1e-5
    assert not r["source_receipts_minted"] and not r["training_admission"]
    assert torch.equal(before,torch.random.get_rng_state())
