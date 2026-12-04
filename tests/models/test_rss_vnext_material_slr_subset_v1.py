import torch
from models.rss_vnext.student_layered_raster_v1 import layered_student_rgba_v1


def test_soft_instance_removal_reveals_back_with_gradient():
    xy=torch.tensor([[-.8,-.8],[.8,-.8],[0.,.8]])
    a=torch.cat((xy,torch.full((3,1),-.5),torch.ones(3,1)),1)
    b=torch.cat((xy,torch.full((3,1),.5),torch.ones(3,1)),1)
    clip=torch.cat((a,b))[None]
    f=torch.tensor([[0,1,2],[3,4,5]])
    logits=torch.zeros(2,6,5)
    logits[0,:,:3]=torch.tensor([12.,-12.,-12.])
    logits[1,:,:3]=torch.tensor([-12.,-12.,12.])
    opacity=torch.full((2,6),12.)
    kw=dict(clip=clip,faces=f,lattice=logits,opacity=opacity,subdivision=2,
        height=16,width=16,samples=1,max_layers=2)
    full,_=layered_student_rgba_v1(**kw)
    keep=torch.tensor([0.,1.],requires_grad=True)
    reveal,_=layered_student_rgba_v1(face_keep=keep,**kw)
    assert float(full[8,8,0])>.99 and float(reveal[8,8,2])>.99
    reveal[8,8,0].backward()
    assert float(keep.grad[0])>.9
