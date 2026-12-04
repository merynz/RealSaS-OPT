import math
import pytest
import torch
from models.rss_vnext.material_record_aux_probe_v1 import AuxiliaryRotationProbeV1,select_auxiliary_root_v1,rotate_joint_probe_v1
from models.rss_vnext.material_record_gamma_v1 import part_category_matrix_v1


def case():
    # Body + two separate branched instances of one category.
    x=torch.tensor([[0.,0.,0.],[-.5,0.,0.],[-.8,.2,0.],[-.8,-.2,0.],[.5,0.,0.],[.8,.2,0.],[.8,-.2,0.]],dtype=torch.double)
    ids=torch.tensor([-1,0,0,0,1,1,1]); roles=torch.tensor([0,-1,-1,-1,-1,-1,-1])
    logits=torch.tensor([[0.,0.]]+[[8.,0.]]*6,dtype=x.dtype)
    return dict(pivots=x,parents=(-1,0,1,1,0,4,4),part_ids=ids,body_roles=roles,category_probabilities=part_category_matrix_v1(ids,logits,2),min_probability=.8)


def probe(left=True):
    return AuxiliaryRotationProbeV1(0,(-1.,-1.,-1.) if left else (.1,-1.,-1.),(-.1,1.,1.) if left else (1.,1.,1.),2,math.pi/2)


def test_two_branched_same_category_instances_and_permuted_parts():
    kw=case()
    assert select_auxiliary_root_v1(probe(),**kw)==1
    assert select_auxiliary_root_v1(probe(False),**kw)==4
    ids=kw['part_ids'];kw['part_ids']=torch.where(ids>=0,1-ids,ids)
    assert select_auxiliary_root_v1(probe(),**kw)==1
    with pytest.raises(ValueError,match='AMBIGUOUS'):
        select_auxiliary_root_v1(AuxiliaryRotationProbeV1(0,(-1.,-1.,-1.),(1.,1.,1.),2,1.),**kw)


def test_independent_fk_lbs_on_branches_and_gradient():
    kw=case(); x=kw['pivots'].clone().requires_grad_(); w=torch.eye(7,dtype=x.dtype).requires_grad_()
    a=rotate_joint_probe_v1(x,w,kw['pivots'],kw['parents'],joint=select_auxiliary_root_v1(probe(),**kw),axis=x.new_tensor([0,0,1]),radians=math.pi/2)
    torch.testing.assert_close(a[[0,1,4,5,6]],x[[0,1,4,5,6]])
    torch.testing.assert_close(a[2:4],x.new_tensor([[-.7,-.3,0],[-.3,-.3,0]]))
    a.square().sum().backward(); assert x.grad.abs().sum()>0 and w.grad.abs().sum()>0
    assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()


def test_coupled_and_unknown_hold():
    kw=case();kw['part_ids']=torch.tensor([-1,0,0,-1,1,1,1])
    with pytest.raises(ValueError,match='COUPLED_PART'): select_auxiliary_root_v1(probe(),**kw)
    kw=case();kw['category_probabilities']=torch.tensor([[0.,1.]]*7,dtype=torch.double)
    with pytest.raises(ValueError,match='AMBIGUOUS'): select_auxiliary_root_v1(probe(),**kw)
