from dataclasses import replace

import pytest
import torch

from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1, native_material_record_targets_v1
from models.rss_vnext.material_record_codec_v1 import MaterialRecordCodecV1, MaterialOrientedPointerV1
from models.rss_vnext.material_record_replay_v1 import (
    canonical_oriented_record_faces_v1, replay_material_records_v1, require_native_record_topology_v1,
    require_material_record_claim_v1,
)


def test_face_canonicalization_retains_orientation_and_multiplicity():
    f = torch.tensor([[0,2,1],[0,1,2],[0,2,1]])
    assert canonical_oriented_record_faces_v1(f,3).tolist()==[[0,1,2],[0,2,1],[0,2,1]]
    with pytest.raises(ValueError,match='FACE_DOMAIN'):
        canonical_oriented_record_faces_v1(torch.tensor([[0,1,1]]),3)


def test_free_native_gate_and_cpu_replay_with_duplicate_oriented_faces():
    torch.manual_seed(41)
    x=torch.tensor([[0.,0.,0.],[.2,0.,0.],[0.,.2,0.],[10.,0.,0.],[10.,.2,0.],[10.,0.,.2]])
    f=torch.tensor([[0,1,2],[0,1,2],[1,3,2],[3,4,5],[3,5,4]])
    policy=MaterialRecordPolicyV1((0.,0.,0.),1.,4)
    t=native_material_record_targets_v1(x,f,policy=policy)
    codec=MaterialRecordCodecV1(width=16,code_width=24,heads=4,policy=policy)
    ptr=MaterialOrientedPointerV1(16)
    h=torch.randn(len(x),16)
    opt=torch.optim.Adam(list(codec.parameters())+list(ptr.parameters()),lr=.02)
    for _ in range(350):
        opened=codec.open(codec.encode(x,h,t))
        loss=sum(codec.native_loss(opened,x,t).values())+sum(ptr.native_loss(opened.realize(t.counts),t,chunk=16).values())
        opt.zero_grad();loss.backward();opt.step()
    opened=codec.open(codec.encode(x,h,t))
    opts=dict(max_faces=20,max_steps_per_owner=8,max_vertices=30)
    r=replay_material_records_v1(opened,ptr,chunk=1,**opts)
    require_native_record_topology_v1(r,t)
    r2=replay_material_records_v1(opened,ptr,chunk=16,**opts)
    assert torch.equal(r.faces,r2.faces)
    assert torch.equal(r.realized.offsets,r2.realized.offsets)
    with pytest.raises(ValueError,match='FREE_FACE_HOLD'):
        require_native_record_topology_v1(replace(r,faces=r.faces[:-1]),t)
    with pytest.raises(ValueError,match='FREE_COUNT_HOLD'):
        require_native_record_topology_v1(replace(r,realized=replace(r.realized,offsets=r.realized.offsets+1)),t)
    with pytest.raises(ValueError,match='VERTEX_BUDGET_HOLD'):
        replay_material_records_v1(opened,ptr,**{**opts,'max_vertices':1})


def test_claim_rejects_tampered_geometry_counts_and_winding():
    from models.rss_vnext.material_record_codec_v1 import RealizedMaterialRecordsV1
    from models.rss_vnext.material_record_replay_v1 import MaterialRecordReplayV1
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=torch.float64)
    offsets=torch.tensor([0,2,3])
    f=torch.tensor([[0,1,2]])
    r=MaterialRecordReplayV1(RealizedMaterialRecordsV1(x,torch.zeros(3,2),torch.zeros(2,2),offsets),f)
    claim=dict(raw_xyz=x.float()[None],record_offsets=offsets,faces=f)
    require_material_record_claim_v1(r,**claim)
    for key,wrong,pattern in (("raw_xyz",x.float()[None]+1.,"XYZ_DRIFT"),
        ("record_offsets",torch.tensor([0,1,3]),"OFFSETS_DRIFT"),
        ("faces",f[:,[0,2,1]],"FACE_DRIFT")):
        with pytest.raises(ValueError,match=pattern):
            require_material_record_claim_v1(r,**{**claim,key:wrong})
