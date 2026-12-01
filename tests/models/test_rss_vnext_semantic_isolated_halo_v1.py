import pytest
import torch
import torch.nn.functional as F
from models.rss_vnext.semantic_geometry_prior import (
    isolated_role_grid_halo_v1, semantic_equivalent_signed_field,
    realsas_style_generic_schema, realsas_style_layers,
)

@pytest.mark.parametrize('shape',[(3,4,5),(5,5,5)])
@pytest.mark.parametrize('role',[0,3])
def test_reference_convolution_parity(shape,role):
    torch.manual_seed(13)
    n=shape[0]*shape[1]*shape[2]
    f=torch.randn(2,n,requires_grad=True)
    logits=torch.randn(2,n,4,requires_grad=True)
    p=logits.softmax(-1)
    k=torch.zeros(1,1,3,3,3); k[0,0,1,1,:]=1; k[0,0,1,:,1]=1; k[0,0,:,1,1]=1
    halo=F.conv3d((p.argmax(-1)==role).reshape(2,1,*shape).float(),k,padding=1).reshape_as(f)>.5
    expected=torch.where(halo,f,torch.maximum(f,p[..., [i for i in range(4) if i!=role]].amax(-1)-p[...,role]))
    actual=isolated_role_grid_halo_v1(f,logits,role_index=role,grid_shape=shape)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    actual.sum().backward(); assert f.grad is not None and logits.grad is not None

def test_no_diagonal_or_wraparound_and_no_fake_negative():
    shape=(3,4,5); n=60
    f=torch.full((1,n),-.5); logits=torch.zeros(1,n,2); logits[...,1]=5; logits[0,4]=torch.tensor([5.,0.])
    actual=isolated_role_grid_halo_v1(f,logits,role_index=0,grid_shape=shape)
    assert (actual<0).nonzero()[:,1].tolist()==[3,4,9,24]
    assert (isolated_role_grid_halo_v1(f.abs(),logits,role_index=0,grid_shape=shape)>0).all()
    assert (isolated_role_grid_halo_v1(f,torch.tensor([0.,5.]).expand(1,n,2),role_index=0,grid_shape=shape)>0).all()

def test_invalid_grid_rejected():
    with pytest.raises(ValueError,match='GRID_DOMAIN'):
        isolated_role_grid_halo_v1(torch.zeros(1,5),torch.zeros(1,5,2),role_index=0,grid_shape=(2,2,2))

def test_existing_semantic_field_uses_reference_halo_only_on_isolated_levels():
    schema=realsas_style_generic_schema()
    layers=realsas_style_layers(schema)
    f=torch.randn(1,60); logits=torch.randn(1,60,4)
    assert not any(l.isolated_role_grid_halo for l in layers[:3])
    for layer,role in zip(layers[3:],(3,0)):
        got=semantic_equivalent_signed_field(f,logits,schema=schema,layer=layer,
            qualified_signed_domain=True,grid_shape=(3,4,5))
        expected=isolated_role_grid_halo_v1(f,logits,role_index=role,grid_shape=(3,4,5))
        torch.testing.assert_close(got,expected,rtol=0,atol=0)
        with pytest.raises(ValueError,match='GRID_DOMAIN'):
            semantic_equivalent_signed_field(f,logits,schema=schema,layer=layer,qualified_signed_domain=True)
        with pytest.raises(ValueError,match='SIGNED_DOMAIN_NOT_QUALIFIED'):
            semantic_equivalent_signed_field(f,logits,schema=schema,layer=layer,
                qualified_signed_domain=False,grid_shape=(3,4,5))
