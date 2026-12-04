import torch
from models.rss_vnext.material_record_aux_probe_v1 import rotate_joint_probe_v1
from models.rss_vnext.material_record_pose_v1 import bind_to_canonical_v1
from models.rss_vnext.material_record_gamma_v1 import local_gamma_v1


def test_reference_action_is_matrix_composition_not_double_skin():
    x=torch.tensor([[1.,0.,0.]],dtype=torch.double)
    w=torch.tensor([[.5,.5]],dtype=torch.double)
    m=torch.eye(4,dtype=torch.double).repeat(2,1,1)
    m[1,:3,:3]=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]],dtype=torch.double)
    p=torch.zeros(2,3,dtype=torch.double)
    axis=torch.tensor([0.,0.,1.],dtype=torch.double)
    import math
    y=rotate_joint_probe_v1(x,w,p,(-1,-1),joint=1,axis=axis,radians=math.pi/2,reference_matrices=m)
    torch.testing.assert_close(y,torch.zeros_like(y),atol=1e-12,rtol=0.)
    wrong=rotate_joint_probe_v1(bind_to_canonical_v1(x,w,m),w,p,(-1,-1),joint=1,axis=axis,radians=math.pi/2)
    assert float(wrong.norm())>.4


def test_gamma_anatomical_address_and_bind_area_are_independent():
    b=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    a=b*2+torch.tensor([5.,0.,0.])
    f=torch.tensor([[0,1,2]])
    s=torch.ones(1,3,1)
    w=torch.ones(3,1)
    c=torch.ones(1,1)
    box=torch.tensor([[[4.,-1.,-1.],[8.,3.,1.]]])
    r=local_gamma_v1(a,f,s,w,c,box,measure_xyz=b)
    torch.testing.assert_close(r.layer_mass,torch.tensor([[.5]],dtype=torch.double))
    torch.testing.assert_close(r.numerator,torch.tensor([[[.5]]],dtype=torch.double))
    default=local_gamma_v1(a,f,s,w,c,box)
    torch.testing.assert_close(default.layer_mass,4*r.layer_mass)
