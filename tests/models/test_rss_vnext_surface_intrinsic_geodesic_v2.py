import numpy as np
import pytest
import torch
from models.rss_vnext.surface_intrinsic_geodesic_v2 import surface_intrinsic_geodesic_v2 as geo


def grid(n, reverse=False):
    v=torch.tensor([(x/(n-1),y/(n-1),0.) for y in range(n) for x in range(n)],dtype=torch.float64)
    f=[]
    for y in range(n-1):
        for x in range(n-1):
            a=y*n+x; b=a+1; c=a+n; d=c+1
            f.extend([(a,b,c),(b,d,c)] if reverse else [(a,b,d),(a,d,c)])
    return v,torch.tensor(f)


def run(v,f,j,parents=(-1,)):
    return geo(vertex_xyz=v,faces=f,joint_xyz=j,joint_parents=parents)


def test_projection_refines_planar_distance_and_reindex():
    v,f=grid(9); _,g=grid(9,True)
    j=torch.tensor([[.413,.477,.1]],dtype=v.dtype)
    a=run(v,f,j); b=run(v,g,j)
    exact=(v[:,:2]-j[0,:2]).norm(dim=-1)+.1
    assert (a[:,0]-exact).abs().mean()<.01
    assert (a-b).abs().mean()<.01
    perm=torch.randperm(len(v),generator=torch.Generator().manual_seed(12)); inv=torch.argsort(perm)
    torch.testing.assert_close(run(v[perm],inv[f.flip(0)],j)[inv],a,atol=1e-9,rtol=1e-9)
    assert not a.requires_grad


def test_fold_is_not_short_circuited_and_disconnected_shells_are_finite():
    # U cross-section extruded along y; endpoints close in XYZ, far on surface.
    xz=[(0.,0.),(1.,0.),(1.,.02),(0.,.02)]
    v=torch.tensor([(x,y,z) for x,z in xz for y in (0.,.1)],dtype=torch.float64)
    f=torch.tensor([(2*i,2*i+1,2*i+2) for i in range(3)]+[(2*i+1,2*i+3,2*i+2) for i in range(3)])
    j=torch.tensor([[0.,.05,-.001]],dtype=v.dtype)
    a=run(v,f,j)
    assert a[6,0]>1.9 and a[7,0]>1.9
    v2=torch.cat((v,v[:4]+v.new_tensor([0.,0.,2.])))
    f2=torch.cat((f,f[:1]+len(v),torch.tensor([[9,11,10]])))
    d,labels=geo(vertex_xyz=v2,faces=f2,joint_xyz=j,joint_parents=(-1,),return_component_ids=True)
    assert torch.isfinite(d).all() and labels.unique().numel()==2


def test_tied_projection_reindex_and_detached_fp32_cue():
    v,f=grid(5); j=torch.tensor([[.5,.5,0.]],dtype=torch.float16)
    a=run(v.half(),f,j)
    assert a.dtype==torch.float32
    torch.testing.assert_close(a,run(v.half(),f.flip(0),j),atol=1e-7,rtol=0.)
    with pytest.raises(ValueError):
        run(v,torch.tensor([[0,0,1]]),j.double())


def test_segment_samples_and_joint_columns():
    v,f=grid(9)
    j=torch.tensor([[.125,.5,.0],[.875,.5,.0],[.125,.875,.0]],dtype=v.dtype)
    a=run(v,f,j,(-1,0,0)); b=run(v,f,j[[0,2,1]],(-1,0,0))
    torch.testing.assert_close(a,b[:,[0,2,1]],atol=1e-10,rtol=1e-10)
    assert a[4*9+4,1]<.07
