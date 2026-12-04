import pytest
import torch
from models.rss_vnext.material_record_pose_v1 import (
    MaterialCanonicalPoseBridgeV1,fuse_selected_canonical_records_v1)
from models.rss_vnext.material_record_codec_v1 import OpenMaterialRecordsV1
from models.rss_vnext.material_observation_anatomical_frame_v1 import ObservationAnatomicalFrameV1
from models.rss_vnext.material_record_edit_v1 import MaterialEditPlanV1,prepare_material_edit_v1
from tests.models.test_rss_vnext_material_record_pose_v1 import proposal


def test_selected_add_transport_preserves_coordinates_counts_keys_and_unknown():
    torch.manual_seed(43)
    p=proposal(missing=True)
    bridge=MaterialCanonicalPoseBridgeV1(8,2).double()
    frame=ObservationAnatomicalFrameV1(torch.tensor([5.,-2.,1.]),torch.tensor(2.).log())
    # First selected record contains one supported and one unknown slot.
    # Second live record is not selected and must remain byte-identical.
    grid=torch.tensor([[[0.,0.,0.],[4.,0.,0.]],[[.05,.05,.05],[0.,0.,0.]]],dtype=torch.double)
    xyz=frame.points(grid)
    opened=OpenMaterialRecordsV1(torch.tensor([[0.,3.],[3.,0.]],dtype=torch.double),
        xyz,torch.randn(2,2,8,dtype=torch.double),torch.randn(2,8,dtype=torch.double))
    enriched,a,c=fuse_selected_canonical_records_v1(bridge,p,opened,(0,),frame)
    assert c[0]>.8 and c[1]==0
    assert torch.equal(a,opened.realize().xyz)
    assert torch.equal(enriched.count_logits,opened.count_logits)
    assert torch.equal(enriched.xyz,opened.xyz)
    assert torch.equal(enriched.record_features,opened.record_features)
    assert torch.equal(enriched.features[0,1],opened.features[0,1])
    assert torch.equal(enriched.features[1],opened.features[1])
    assert not torch.equal(enriched.features[0,0],opened.features[0,0])
    h=torch.randn(3,8,dtype=torch.double)
    surface=prepare_material_edit_v1(p,h,MaterialEditPlanV1(add_records=(0,)),
        opened=enriched,predicted_a_xyz=a,observation_frame=frame,
        record_capacity=2,max_vertices=16,max_faces=16)
    assert surface.vertex_lineage[-2:].tolist()==[[2,0,0],[2,0,1]]
    assert torch.equal(surface.bank.xyz[-2:],a[:2])
    assert torch.equal(surface.bank.features[-2:],enriched.features[0])
    loss=surface.bank.features[-2:].square().sum()
    loss.backward()
    assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in bridge.fuse.parameters())
    assert bridge.fuse[-1].weight.grad.norm()>0
    assert all(q.grad is None for q in bridge.pose.parameters())
    assert all(q.grad is None for q in bridge.read.parameters())
    with pytest.raises(ValueError,match="ADD_RECORD_DOMAIN"):
        fuse_selected_canonical_records_v1(bridge,p,opened,(0,0),frame)


def test_missing_sparse_support_has_exact_prior_and_zero_fuse_gradient():
    bridge=MaterialCanonicalPoseBridgeV1(8,2).double()
    h=torch.randn(1,8,dtype=torch.double)
    x=torch.tensor([[4.,0.,0.]],dtype=torch.double)
    fused,read=bridge.read_a(proposal(),x,h,coverage_gated=True)
    assert torch.equal(h,fused) and read.coverage.item()==0
    fused.square().sum().backward()
    assert all(p.grad is not None and not p.grad.any() for p in bridge.fuse.parameters())
