from dataclasses import replace
import pytest
import torch
from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1
from models.rss_vnext.material_record_codec_v1 import MaterialOrientedPointerV1,OpenMaterialRecordsV1
from models.rss_vnext.material_record_edit_v1 import (MaterialEditPlanV1,MaterialSplitV1,prepare_material_edit_v1,
    propose_material_add_faces_v1,apply_material_add_faces_v1)


def fixture():
    p=MaterialShapeProposalV1('a'*64,'b'*40,'c'*64,'d'*64,2,torch.tensor([[0,0,0]]),torch.zeros(1,32),
        torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.],[-.5,0.,0.],[0.,-.5,0.]]),
        torch.tensor([[0,1,2],[0,3,4],[0,1,2]]),torch.eye(4),torch.eye(4))
    return p,torch.randn(5,8,requires_grad=True)


def prepare(p,h,plan,**kw):
    return prepare_material_edit_v1(p,h,plan,record_capacity=4,max_vertices=20,max_faces=20,**kw)


def test_exact_keep_and_split_delete_corner_lineage():
    p,h=fixture(); keep=prepare(p,h,MaterialEditPlanV1())
    assert torch.equal(keep.bank.xyz,p.vertices.double()) and torch.equal(keep.retained_faces,p.faces)
    plan=MaterialEditPlanV1((MaterialSplitV1(0,((1,0),)),),(2,))
    d=torch.zeros(6,3,requires_grad=True)
    s=prepare(p,h,plan,delta_a=d)
    assert s.retained_faces.tolist()==[[0,1,2],[5,3,4]]
    assert s.vertex_lineage[5].tolist()==[1,0,-1] and torch.equal(s.bank.xyz[5],s.bank.xyz[0])
    assert s.face_lineage.tolist()==[[0,0],[0,1]] and s.original_corner_ids.tolist()==[[0,1,2],[3,4,5]]
    assert torch.equal(p.faces,torch.tensor([[0,1,2],[0,3,4],[0,1,2]]))
    (s.bank.xyz.sum()+s.bank.features.sum()).backward()
    assert torch.equal(h.grad[0],torch.full((8,),2.)) and torch.equal(d.grad,torch.ones_like(d))


def test_native_slots_and_shared_pointer_add():
    p,h=fixture();torch.manual_seed(8)
    opened=OpenMaterialRecordsV1(torch.tensor([[0.,9.,0.,0.]]),torch.rand(1,4,3)*.2,
        torch.randn(1,4,8,requires_grad=True),torch.randn(1,8))
    a=(opened.realize().xyz+.3).requires_grad_()
    plan=MaterialEditPlanV1(add_records=(0,))
    with pytest.raises(ValueError,match='POSE_BRIDGE_REQUIRED'): prepare(p,h,plan,opened=opened)
    s=prepare(p,h,plan,opened=opened,predicted_a_xyz=a)
    assert s.vertex_lineage[-2:].tolist()==[[2,0,0],[2,0,1]]
    assert torch.equal(s.generated_bind_xyz,opened.realize().xyz) and torch.equal(s.bank.xyz[-2:],a.double())
    # Fit the actual shared pointer to a single cross-old/new triangle by
    # training its existing context and pointer loss through emitted targets.
    # Use exact native targets on the same bank addresses for this fixture.
    ptr=MaterialOrientedPointerV1(8)
    # Force STOP except owner 0 via the actual context network fitting.
    opt=torch.optim.Adam(ptr.parameters(),lr=.03)
    owners=torch.arange(7); prev=torch.full((7,2),-1,dtype=torch.long)
    from torch.nn import functional as F
    bank=replace(s.bank,features=s.bank.features.detach(),record_features=s.bank.record_features.detach())
    for _ in range(160):
        c=ptr._context(bank.features,owners,prev,torch.zeros_like(owners))
        end=ptr._context(bank.features,owners[:1],torch.tensor([[5,6]]),torch.ones(1,dtype=torch.long))
        stop=F.binary_cross_entropy_with_logits(ptr.stop(c).flatten(),torch.tensor([0.,1.,1.,1.,1.,1.,1.]))+F.binary_cross_entropy_with_logits(ptr.stop(end).flatten(),torch.ones(1))
        keys=ptr._keys(bank);u=owners[:1];v=torch.tensor([5]);w=torch.tensor([6]); q=c[:1]
        loss=stop+ptr._pointer(ptr.first(q),u,torch.tensor([-1]),bank,keys,v).mean()+ptr._pointer(ptr.second(torch.cat((q,bank.features[v]),-1)),u,v,bank,keys,w).mean()
        opt.zero_grad();loss.backward();opt.step()
    cand=propose_material_add_faces_v1(s,ptr,max_faces=20,max_steps_per_owner=4)
    assert cand.tolist()==[[0,5,6]]
    result=apply_material_add_faces_v1(s,ptr,(0,),max_candidate_faces=20,max_steps_per_owner=4,max_faces=20)
    assert torch.equal(result.retained_faces[:3],p.faces) and result.retained_faces[-1].tolist()==[0,5,6]
    assert result.face_lineage[-1].tolist()==[1,0] and result.original_corner_ids[-1].tolist()==[-1,-1,-1]
    result.bank.xyz[-2:].sum().backward();assert torch.equal(a.grad,torch.ones_like(a))


def test_invalid_edits_are_rejected_without_mutation():
    p,h=fixture()
    for plan in (MaterialEditPlanV1((MaterialSplitV1(0,((0,1),)),)),
                 MaterialEditPlanV1((MaterialSplitV1(0,((1,0),)),),(1,)),
                 MaterialEditPlanV1((MaterialSplitV1(0,((0,0),(1,0),(2,0))),)),
                 MaterialEditPlanV1(delete_faces=(2,2))):
        with pytest.raises(ValueError,match='MATERIAL_EDIT_'): prepare(p,h,plan)
    assert len(p.vertices)==5 and len(p.faces)==3
