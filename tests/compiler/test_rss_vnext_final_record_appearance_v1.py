import pytest
import torch
from compiler.rss_vnext.workers.rss_vnext_final_record_appearance_v1 import validate_final_record_appearance_v1
from models.rss_vnext.surface_appearance_lattice_v1 import lattice_subdivision_v1


def test_final_appearance_domain_preserves_face_address_and_unknown_region_channel():
    f,v,r=2,4,3
    n=lattice_subdivision_v1(f);k=(n+1)*(n+2)//2
    fields=dict(appearance_vertex_logits=torch.zeros(v,5),
        appearance_lattice_logits=torch.zeros(f,k,5),appearance_opacity_logits=torch.zeros(f,k),
        slr_face_role_logits=torch.zeros(f,4),slr_face_instance_embedding=torch.zeros(f,8),
        graphics_region_membership_logits=torch.zeros(v,r+1),
        graphics_region_relation_logits=torch.zeros(r,r,3),
        graphics_region_relation_valid=~torch.eye(r,dtype=torch.bool),
        appearance_vertex_h_supported=torch.ones(v,dtype=torch.bool),
        appearance_lattice_h_supported=torch.ones(f,k,dtype=torch.bool))
    validate_final_record_appearance_v1(fields,vertex_count=v,face_count=f,subdivision=n)
    for key in ("appearance_opacity_logits","slr_face_role_logits","graphics_region_membership_logits"):
        bad=dict(fields);bad[key]=bad[key][:-1]
        with pytest.raises(ValueError,match="TENSOR_DOMAIN"):
            validate_final_record_appearance_v1(bad,vertex_count=v,face_count=f,subdivision=n)
    bad=dict(fields,graphics_region_relation_valid=torch.ones(r,r,dtype=torch.bool))
    with pytest.raises(ValueError,match="REGION_MASK"):
        validate_final_record_appearance_v1(bad,vertex_count=v,face_count=f,subdivision=n)


def test_nonidentity_observation_frame_queries_iris_not_anatomical_space():
    from types import SimpleNamespace
    from compiler.rss_vnext.workers.rss_vnext_final_record_appearance_v1 import produce_final_record_appearance_v1
    from models.rss_vnext.material_observation_anatomical_frame_v1 import ObservationAnatomicalFrameV1
    from models.rss_vnext.surface_appearance_lattice_v1 import lattice_barycentric_v1
    frame=ObservationAnatomicalFrameV1(torch.tensor([.25,.1,0.]),torch.tensor(2.).log())
    grid=torch.tensor([[[-.25,0.,0.],[.25,0.,0.],[0.,.25,0.],[1.25,0.,0.]]])
    xyz=frame.points(grid).float()
    faces=torch.tensor([[0,1,2],[1,2,3]])
    class Iris:
        def query(self,planes,p):
            return {"H":p.float()}
    def graphics(h):
        return torch.cat((h,h[...,:1],h[...,:1]),-1)
    def material(h,x,ids,bary):
        assert torch.equal(x,xyz)
        return torch.full((len(ids),5),.75)
    model=SimpleNamespace(training=False,iris=Iris(),graphics=graphics,
        tessa=SimpleNamespace(material_domain=SimpleNamespace(query_appearance=material)),
        semantic=lambda h:torch.zeros(*h.shape[:2],3),
        semantic_structure=SimpleNamespace(assign=lambda h,s:torch.zeros(*h.shape[:2],3)))
    state=SimpleNamespace(scene_triplanes=torch.zeros(1,3,1,4,4),region_slot_features=None,
        region_relation_logits=torch.zeros(1,2,2,3),region_relation_valid_mask=(~torch.eye(2,dtype=torch.bool))[None])
    slr=SimpleNamespace(role_logits=torch.zeros(2,4),instance_embedding=torch.zeros(2,8))
    final=dict(authority="UNQUALIFIED_SINGLE_REFERENCE_RECORD_EDIT_CANDIDATE",
        outcome=dict(reference_view=SimpleNamespace(xyz=xyz,surface_h=None),faces=faces,slr_prediction=slr),
        surface=SimpleNamespace(retained_faces=faces))
    got=produce_final_record_appearance_v1(model,state,final,observation_frame=frame)
    assert torch.allclose(got["appearance_vertex_logits"][:3,:3],grid[0,:3],atol=1e-6)
    assert got["appearance_vertex_h_supported"].tolist()==[True,True,True,False]
    bary=lattice_barycentric_v1(lattice_subdivision_v1(2),device=xyz.device,dtype=torch.float32)
    expected=torch.einsum("sk,fkc->fsc",bary,grid[0,faces])
    mask=got["appearance_lattice_h_supported"]
    assert mask[0].all() and not mask[1].all()
    assert torch.allclose(got["appearance_lattice_logits"][...,3][mask],expected[...,0][mask],atol=1e-6)
    assert (got["appearance_lattice_logits"][...,3][~mask]==0).all()
    assert (got["appearance_lattice_logits"][...,:3]==.75).all()
    assert (got["appearance_opacity_logits"]==.75).all()
