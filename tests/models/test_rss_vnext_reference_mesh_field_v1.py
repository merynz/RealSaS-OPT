import torch
import pytest
from models.rss_vnext.reference_mesh_field_v1 import MeshFieldConfig,ContinuousMeshField,mean_bins,query_planes,farthest_points

def test_mean_and_axis_convention():
    x=torch.tensor([[[2.],[4.],[9.]]]); idx=torch.tensor([[0,0,2]])
    torch.testing.assert_close(mean_bins(x,idx,3),torch.tensor([[[3.],[0.],[9.]]]))
    a=torch.linspace(-1,1,5); y,x=torch.meshgrid(a,a,indexing='ij')
    planes=torch.stack([x+2*y,3*x+4*y,5*x+6*y])[None,:,None]
    q=torch.tensor([[[.1,.2,.3],[-.2,.1,-.4]]])
    expected=4*q[...,0]+7*q[...,1]+10*q[...,2]
    torch.testing.assert_close(query_planes(planes,q)[...,0],expected)

def test_fps_no_repeat_on_duplicate_xyz():
    xyz=torch.zeros(2,7,3); ids=farthest_points(xyz,7)
    assert all(len(set(row.tolist()))==7 for row in ids)

def test_field_gradients_permutation_and_coincident_limit():
    torch.manual_seed(42)
    c=MeshFieldConfig(4,8,2,8,16,4,2,width=12,sample_count=32,global_count=8)
    m=ContinuousMeshField(c); p=torch.randn(2,32,3); p=p/p.norm(dim=-1,keepdim=True)*.8
    normal=torch.nn.functional.normalize(torch.randn_like(p),dim=-1)
    q=p[:,:5].clone(); q[:,1]=q[:,0]
    out=m(p,normal,q)
    assert out['global_features'].shape==(2,8,12) and out['dense_features'].shape==(2,5,12)
    torch.testing.assert_close(out['dense_features'][:,0],out['dense_features'][:,1])
    perm=torch.randperm(32); torch.testing.assert_close(m.encode(p[:,perm],normal[:,perm]),out['planes'],atol=2e-6,rtol=2e-5)
    loss=out['global_features'].square().mean()+out['dense_features'].square().mean(); loss.backward()
    assert all(a.grad is not None and torch.isfinite(a.grad).all() and a.grad.norm()>0 for a in m.parameters())
    with pytest.raises(ValueError): m(p,normal,q+2)
