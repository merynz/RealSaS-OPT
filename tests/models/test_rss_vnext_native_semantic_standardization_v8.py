import torch
from types import SimpleNamespace
from models.rss_vnext.native_semantic_standardization_v8 import (
    reviewed_face_regions_to_vertex_v8,NativeJointMorphologyTargetsV8,masked_joint_morphology_loss_v8)
from models.rss_vnext.busted_humanoid_taxonomy_v2 import LABELS_V8,BODY_V2
from models.rss_vnext.humanoid_auxiliary_joint_owner_v1 import HumanoidAuxiliaryJointOwnerHeadV1


def test_all_joint_body_categories_train_without_changing_aux_ownership():
    head=HumanoidAuxiliaryJointOwnerHeadV1(joint_width=8,category_width=8,
        auxiliary_category_mask=tuple(i>=len(BODY_V2) for i in range(len(LABELS_V8))),function_enabled=True)
    h=torch.randn(1,3,8,requires_grad=True);c=torch.randn(1,len(LABELS_V8),8,requires_grad=True)
    p=head(joint_hidden=h,predicted_category_context=c)
    t=NativeJointMorphologyTargetsV8(torch.tensor([[5,15,-1]]),torch.tensor([[True,True,False]]),"a"*64)
    assert p.category_logits[0,0,5]==-1e4
    assert p.morphology_logits[0,0,5]>-1e4
    loss=masked_joint_morphology_loss_v8(p.morphology_logits,t)
    loss.backward()
    assert h.grad[0,0].norm()>0 and h.grad[0,2].norm()==0 and c.grad.norm()>0


def test_face_region_projection_never_overwrites_mixed_or_unknown():
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]])
    f=torch.tensor([[0,1,2],[2,1,3]])
    l,m,r=reviewed_face_regions_to_vertex_v8(x,f,torch.tensor([3,5]))
    assert l.tolist()==[3,-1,-1,5] and m.tolist()==[True,False,False,True]
    assert abs(r["mixed_area_fraction"]-2/3)<1e-12
    l,m,_=reviewed_face_regions_to_vertex_v8(x,f,torch.tensor([3,-1]))
    assert l.tolist()==[3,-1,-1,-1]
