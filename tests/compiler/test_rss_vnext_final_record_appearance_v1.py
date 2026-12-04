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
        graphics_region_relation_valid=~torch.eye(r,dtype=torch.bool))
    validate_final_record_appearance_v1(fields,vertex_count=v,face_count=f,subdivision=n)
    for key in ("appearance_opacity_logits","slr_face_role_logits","graphics_region_membership_logits"):
        bad=dict(fields);bad[key]=bad[key][:-1]
        with pytest.raises(ValueError,match="TENSOR_DOMAIN"):
            validate_final_record_appearance_v1(bad,vertex_count=v,face_count=f,subdivision=n)
    bad=dict(fields,graphics_region_relation_valid=torch.ones(r,r,dtype=torch.bool))
    with pytest.raises(ValueError,match="REGION_MASK"):
        validate_final_record_appearance_v1(bad,vertex_count=v,face_count=f,subdivision=n)
