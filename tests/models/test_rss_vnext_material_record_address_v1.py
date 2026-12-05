import torch
import pytest

from models.rss_vnext.material_record_address_v1 import (
    MaterialRecordPolicyV1, native_material_record_targets_v1,
)


def policy(b, spacing=1.0):
    return MaterialRecordPolicyV1((0., 0., 0.), spacing, b)


def test_cross_record_winding_corner_identity_and_pose():
    x = torch.tensor([[0.,0.,0.],[0.,1.,0.],[1.,0.,0.],[1.,1.,0.]])
    f = torch.tensor([[0,1,2],[2,1,3]])
    uv = torch.arange(12.).reshape(2,3,2)
    posed = x + torch.tensor([10.,-3.,1.])
    w = torch.tensor([[1.,0.],[.5,.5],[0.,1.],[.2,.8]])
    for b in (1,2,4,20):
        t = native_material_record_targets_v1(x,f,policy=policy(b))
        assert torch.equal(t.restore_faces(),f)
        assert torch.equal(t.restore_corners(t.encode_corners(uv)),uv)
        assert torch.equal(t.raw_vertex_ids[t.raw_to_flat],torch.arange(len(x)))
        assert t.counts.max() <= b
        assert t.cross_record.all()
        assert torch.equal(posed[t.raw_vertex_ids][t.raw_to_flat],posed)
        # LBS row identity: reindexing commutes with applying distinct joint transforms.
        delta = w @ torch.tensor([[1.,2.,3.],[-1.,1.,0.]])
        moved = x + delta
        decoded = x[t.raw_vertex_ids] + w[t.raw_vertex_ids] @ torch.tensor([[1.,2.,3.],[-1.,1.,0.]])
        assert torch.equal(decoded[t.raw_to_flat],moved)
        h = t.handles(torch.arange(len(x)))
        assert torch.equal(t.record_offsets[h[:,0]]+h[:,1],torch.arange(len(x)))


def test_same_cell_separate_sheets_multifan_isolate_and_raw_multiplicity():
    x = torch.tensor([[0.,0.,0.],[.2,0.,0.],[0.,.2,0.],
                      [0.,0.,0.],[.2,0.,0.],[0.,.2,0.],
                      [0.,0.,.2],[.2,0.,.2],[.9,.9,.9]])
    f = torch.tensor([[0,1,2],[3,4,5],[0,6,7],[0,1,2],[0,2,1]])
    t = native_material_record_targets_v1(x,f,policy=policy(20))
    assert sorted(t.counts.tolist()) == [1,3,5]
    assert torch.equal(t.restore_faces(),f)
    assert not t.cross_record.any()
    assert t.handles(t.raw_to_flat[[0,3]])[:,0].unique().numel()==2
    assert t.owner_offsets[-1] == len(f)
    assert (t.owner_offsets.diff()==0).any()  # STOP-only owners
    assert torch.equal(t.face_addresses[:,0],t.face_addresses.min(1).values)


def test_long_faces_readdressing_half_open_and_empty_faces():
    x = torch.tensor([[-1.,0.,0.],[-.01,0.,0.],[0.,0.,0.],[99.,0.,0.]])
    f = torch.tensor([[3,0,2],[0,1,2]])
    for p in (torch.arange(4),torch.tensor([3,1,0,2])):
        inv = p.argsort()
        t = native_material_record_targets_v1(x[p],inv[f],policy=policy(1))
        assert torch.equal(p[t.restore_faces()],f)
        assert t.cross_record.all()
        assert sorted(t.record_cells[:,0].tolist()) == [-1,-1,0,99]
    t = native_material_record_targets_v1(x,torch.empty((0,3),dtype=torch.long),policy=policy(2))
    assert t.counts.tolist()==[1,1,1,1]
    assert t.restore_faces().shape==(0,3)
    assert not t.owner_offsets.any()


def test_invalid_domains():
    x = torch.zeros(3,3)
    with pytest.raises(ValueError):
        native_material_record_targets_v1(x,torch.tensor([[0,1,3]]),policy=policy(2))
    with pytest.raises(ValueError):
        native_material_record_targets_v1(x,torch.tensor([[0,1,2]]),policy=policy(0))
    with pytest.raises(ValueError):
        native_material_record_targets_v1(x,torch.tensor([[0,1,2]]),policy=policy(2,0.))
