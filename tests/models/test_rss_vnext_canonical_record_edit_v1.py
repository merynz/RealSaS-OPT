import pytest
import torch
from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1
from models.rss_vnext.material_record_edit_v1 import (
    MaterialEditPlanV1, MaterialSplitV1, prepare_material_edit_v1,
)
from models.rss_vnext.material_observation_anatomical_frame_v1 import ObservationAnatomicalFrameV1


def test_anatomical_keep_split_and_delete_preserve_proposal_addresses():
    v=torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.],[0.,0.,.5]])
    faces=torch.tensor([[0,1,2],[0,3,1]])
    eye=torch.eye(4)
    p=MaterialShapeProposalV1("a"*64,"b"*40,"c"*64,"d"*64,2,
        torch.zeros(1,3,dtype=torch.long),torch.zeros(1,32),v,faces,eye,eye)
    frame=ObservationAnatomicalFrameV1(torch.tensor([5.,-2.,1.]),torch.tensor(2.).log())
    kw=dict(record_capacity=4,max_vertices=16,max_faces=8,observation_frame=frame)
    h=torch.randn(4,8)
    s=prepare_material_edit_v1(p,h,MaterialEditPlanV1(),**kw)
    torch.testing.assert_close(s.bank.xyz,frame.points(v))
    assert torch.equal(s.retained_faces,faces)
    assert s.coordinate_space=="ANATOMICAL_REFERENCE_V1"
    assert s.generated_bind_xyz.numel()==0
    split=prepare_material_edit_v1(p,h,MaterialEditPlanV1(splits=(MaterialSplitV1(0,((0,0),)),)),**kw)
    assert split.retained_faces.tolist()==[[4,1,2],[0,3,1]]
    torch.testing.assert_close(split.bank.xyz[4],s.bank.xyz[0])
    delete=prepare_material_edit_v1(p,h,MaterialEditPlanV1(delete_faces=(0,)),**kw)
    assert torch.equal(delete.retained_faces,faces[1:])
    delta=torch.zeros(4,3,requires_grad=True)
    changed=prepare_material_edit_v1(p,h,MaterialEditPlanV1(),delta_a=delta,**kw)
    changed.bank.xyz.sum().backward()
    torch.testing.assert_close(delta.grad,torch.ones_like(delta))


def test_add_opens_canonical_record_without_second_pose_or_bind_copy():
    from models.rss_vnext.material_record_codec_v1 import OpenMaterialRecordsV1
    v=torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.]])
    faces=torch.tensor([[0,1,2]])
    eye=torch.eye(4)
    p=MaterialShapeProposalV1("a"*64,"b"*40,"c"*64,"d"*64,2,
        torch.zeros(1,3,dtype=torch.long),torch.zeros(1,32),v,faces,eye,eye)
    frame=ObservationAnatomicalFrameV1(torch.tensor([5.,-2.,1.]),torch.tensor(2.).log())
    opened=OpenMaterialRecordsV1(torch.tensor([[0.,3.]]),
        torch.tensor([[[8.,0.,0.],[9.,0.,0.]]]),torch.randn(1,2,8),torch.randn(1,8))
    a=opened.realize().xyz
    kw=dict(record_capacity=2,max_vertices=16,max_faces=8,observation_frame=frame,opened=opened)
    plan=MaterialEditPlanV1(add_records=(0,))
    h=torch.randn(3,8)
    s=prepare_material_edit_v1(p,h,plan,predicted_a_xyz=a,**kw)
    torch.testing.assert_close(s.bank.xyz[:3],frame.points(v))
    torch.testing.assert_close(s.bank.xyz[3:],a.double())
    assert s.vertex_lineage[3:].tolist()==[[2,0,0],[2,0,1]]
    assert s.generated_bind_xyz.numel()==0
    with pytest.raises(ValueError,match="DOUBLE_POSE_HOLD"):
        prepare_material_edit_v1(p,h,plan,predicted_a_xyz=frame.points(a),**kw)
