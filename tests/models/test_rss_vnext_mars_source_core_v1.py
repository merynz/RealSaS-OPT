"""Synthetic source-only fixture; no private assets or checkpoint data."""
from hashlib import sha256
import json

import numpy as np
import pytest

from models.rss_vnext.mars_source_core_v1 import (
    EvidenceState,
    SOURCE_PURPOSE,
    SourceWeights,
    decode_local_motion,
    decode_occurrence_coordinates,
    load_optional_slr_candidate_v1,
)
from models.rss_vnext.native_factory_source_use_v8 import read_mars_factory_source_v1


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def record(path):
    return {"bytes": path.stat().st_size, "sha256": digest(path)}


def save_json(path, payload):
    path.write_text(json.dumps(payload, sort_keys=True))
    return digest(path)


@pytest.fixture
def packet(tmp_path):
    core = tmp_path / "core"
    authority = tmp_path / "authority"
    evidence = core / "evidence"
    actor = "synthetic"
    folder = core / "actors" / actor
    folder.mkdir(parents=True)
    (authority / "actors").mkdir(parents=True)
    (evidence / actor).mkdir(parents=True)
    # Distinct material occurrences 0 and 1 share exact XYZ but differ W.
    cell = np.array([[32, 32, 32], [32, 32, 32], [33, 32, 32], [32, 33, 32]],
                    np.uint8)
    offset = np.array([[0,0,0], [0,0,0], [255,0,0], [0,0,0]], np.uint8)
    faces = np.array([[0,2,3],[1,3,2]], np.uint16)
    np.savez(folder / "M.npz", cell=cell, offset=offset,
             escape_row=np.array([3],np.uint32), escape_xyz=np.array([[0,.02,0]],np.float32),
             faces=faces)
    # A forest with a child before its parent and an exterior pivot.
    parent = np.array([2,-1,-1,2,0,3],np.int32)
    np.savez(folder / "A.npz", bits=np.array(10,np.int16),
             cell=np.array([[32,32,32],[32,32,32],[-2,32,32],[34,32,32],
                            [64,32,32],[35,32,32]],np.int16),
             offset=np.zeros((6,3),np.uint16),
             escape_row=np.empty(0,np.uint16),escape_xyz=np.empty((0,3),np.float32),
             parent=parent,role=np.array([-1,0,1,2,3,4],np.int8),
             source_node_ids=np.array([9,4,22,7,16,12],np.int64))
    coords=np.array([[0,32,32,32],[0,33,32,32]],np.int32)
    np.savez(folder / "G_FLOAT.npz",coords=coords,feats=np.zeros((2,32),np.float32))
    np.savez(folder / "G_ADDRESS_PATCH.npz",index=np.array([2],np.uint32),
             G_cell=np.array([32*4096+32*64+32],np.int32))
    delta=np.broadcast_to(np.eye(4,dtype=np.float32)[:3],(2,6,3,4)).copy()
    delta[1,2,0,0]=1.4
    delta[1,0,0,1]=.3
    delta[1,1,1,3]=.2
    np.savez(folder / "LOCAL_MOTION_QUALIFICATION.npz",delta_local=delta,
             reference_index=np.array(0),pose_ids=np.array(["reference","posed"]),
             train_pose=np.array([0],np.int32),held_pose=np.array([1],np.int32))
    ids=np.array([0,1,2,3,4, 1, 2, 3],np.uint16)
    count=np.array([5,1,1,1],np.uint8)
    w=np.array([.1,.2,.3,.2,.2,1.,1.,1.],np.float32)
    weight_path=authority / "actors" / "synthetic_W32.npz"
    np.savez(weight_path,count=count,joint=ids,weight=w)
    cm=dict(representation="MARS_SOURCE_CORE_V1",source_only=True,
            admission=False,legal_control_claim=False,actors={actor:dict(
                native=4,joints=6,G_count=2,M_bits=8,A_bits=10,motion_states=2,
                vertex_pack_sha256="0"*64,
                files={p.name:record(p) for p in folder.iterdir()})})
    cp=save_json(core/"MANIFEST.json",cm)
    wm=dict(schema="MARS_R381_WEIGHT_AUTHORITY_SIDECAR_V1",
            core_manifest_sha256=cp,training_admission=False,teacher_admission=False,
            actors={actor:dict(N=4,J=6,source_vertex_sha256="0"*64,
                core_binding={name:cm["actors"][actor]["files"][name]["sha256"]
                              for name in ("M.npz","A.npz")},
                variants={"W32":dict(file="actors/synthetic_W32.npz",**record(weight_path))})})
    wp=save_json(authority/"MANIFEST.json",wm)
    slr=evidence / actor / "SLR_CANDIDATE.npz"
    np.savez(slr,face_index=np.array([0],np.uint32),surface_role=np.array([3],np.uint8),
             source_face_id=np.array([10],np.uint32))
    ep=save_json(evidence/"MANIFEST.json",dict(core_manifest_sha=cp,
                semantic_role_names=["anatomy","garment","hair","accessory"],
                actors={actor:{"files":{"SLR_CANDIDATE.npz":digest(slr)}}}))
    return core,authority,actor,cp,wp,ep


def load(packet, purpose=SOURCE_PURPOSE):
    c,w,a,cp,wp,_=packet
    return read_mars_factory_source_v1(c,w,a,source_manifest_sha256=cp,
                                     weight_manifest_sha256=wp,source_purpose=purpose)


def test_public_factory_opt_in_source_replay(packet):
    d=load(packet)
    assert d.purpose == SOURCE_PURPOSE
    np.testing.assert_array_equal(d.faces,[[0,2,3],[1,3,2]])
    np.testing.assert_array_equal(d.vertices[0],d.vertices[1])
    assert d.vertices[2,0] == 2/64  # upper-edge offset, not refloored
    assert d.joints[2,0] < -.5 and d.joints[4,0] == .5
    np.testing.assert_array_equal(d.G_link,[0,0,0,-1])
    np.testing.assert_array_equal(d.G_link_mask,[True,True,True,False])
    np.testing.assert_array_equal(d.anatomical_role_candidate_mask,[False,True,True,True,True,True])
    assert np.diff(d.W.ptr)[0] == 5  # no source K4 truncation
    dense=d.W.dense()
    np.testing.assert_allclose(dense.sum(1),1,atol=1e-15)
    assert not np.array_equal(dense[0],dense[1])
    np.testing.assert_allclose(d.posed_vertices(d.reference_index),d.vertices,atol=1e-15)
    x1=d.posed_vertices(1)
    assert not np.allclose(x1[0],x1[1])
    faces=np.array([0,1])
    bary=np.array([[.2,.3,.5],[.1,.6,.3]])
    expected=(x1[d.faces[faces]]*bary[...,None]).sum(1)
    np.testing.assert_allclose(d.surface_points(faces,bary,pose_index=1),expected)
    # Independently check corner-first and catch interpolated-W × interpolated-X cross terms.
    mixed_x=(d.vertices[d.faces[faces]]*bary[...,None]).sum(1)
    mixed_w=(dense[d.faces[faces]]*bary[...,None]).sum(1)
    mixed=np.einsum("nj,jik,nk->ni",mixed_w,d.pose_transforms[1],
                    np.c_[mixed_x,np.ones(len(mixed_x))])
    assert np.max(np.abs(mixed-expected)) > 1e-5
    with pytest.raises(ValueError,match="P1_QUERY_DOMAIN"):
        d.surface_points(np.array([-1]),np.array([[1.,0.,0.]]))
    with pytest.raises(ValueError,match="POSE_INDEX"):
        d.posed_vertices(-1)
    with pytest.raises(ValueError):
        d.vertices[0,0]=.5


def test_optional_slr_mask_no_fabricated_label(packet):
    c,w,a,cp,wp,ep=packet
    d=load(packet)
    s=load_optional_slr_candidate_v1(c,a,d,evidence_manifest_sha256=ep)
    labels,mask=s.at_faces(np.array([1,0]))
    np.testing.assert_array_equal(labels,[0,3])
    np.testing.assert_array_equal(mask,[False,True])
    np.testing.assert_array_equal(s.source_face_id,[10])
    assert EvidenceState.NO_SOURCE_SUPERVISION != EvidenceState.VERIFIED_NEGATIVE
    # No SLR file/manifest needed to read any core mechanics.
    (c/"evidence"/a/"SLR_CANDIDATE.npz").unlink()
    assert load(packet).W.dense().shape==(4,6)


def test_manifest_packet_tampering_and_purpose_fail_closed(packet):
    c,w,a,cp,wp,_=packet
    with pytest.raises(ValueError,match="PURPOSE_HOLD"):
        load(packet,purpose="TRAINING")
    with pytest.raises(ValueError,match="CHECKSUM_MISMATCH"):
        read_mars_factory_source_v1(c,w,a,source_manifest_sha256="1"*64,
                                    weight_manifest_sha256=wp,source_purpose=SOURCE_PURPOSE)
    wp2=(w/"MANIFEST.json").read_text()
    new=json.loads(wp2)
    new["actors"][a]["core_binding"]["A.npz"]="1"*64
    wrong_pin=save_json(w/"MANIFEST.json",new)
    with pytest.raises(ValueError,match="WEIGHT_DOMAIN_BINDING"):
        read_mars_factory_source_v1(c,w,a,source_manifest_sha256=cp,
                                    weight_manifest_sha256=wrong_pin,source_purpose=SOURCE_PURPOSE)
    (w/"MANIFEST.json").write_text(wp2)
    with (w/"actors/synthetic_W32.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError,match="PACKET_SIZE|CHECKSUM_MISMATCH"):
        load(packet)


def test_graph_permutation_affine_and_cycle():
    p=np.array([2,-1,-1,2,0,3])
    jp=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[.2,.3,.4],[.3,.5,.6]],float)
    d=np.broadcast_to(np.eye(4)[:3],(2,6,3,4)).copy()
    d[1,2,:3,:3]=[[1.4,.2,0],[0,.8,.1],[0,0,1.]]
    d[1,0,:3,3]=[.1,.2,.3]
    t=decode_local_motion(d,jp,p)
    # Root-joint affine around its replay pivot.
    np.testing.assert_allclose(t[1,2,:3,:3],d[1,2,:3,:3])
    np.testing.assert_allclose(t[1,2,:,3],jp[2]-d[1,2,:3,:3]@jp[2])
    perm=np.array([5,3,0,1,4,2]); inv=np.argsort(perm)
    pp=np.where(p[perm] < 0,-1,inv[p[perm]])
    tp=decode_local_motion(d[:,perm],jp[perm],pp)
    np.testing.assert_allclose(tp[:,inv],t,atol=1e-15)
    bad=p.copy();bad[2]=0
    with pytest.raises(ValueError,match="GRAPH_PARENT_CYCLE"):
        decode_local_motion(d,jp,bad)


def test_invalid_source_domains():
    kw=dict(vertex_count=1,joint_count=2)
    with pytest.raises(ValueError,match="WEIGHT_DUPLICATE_OR_ORDER"):
        SourceWeights.from_w32(np.array([2]),np.array([0,0]),np.array([.5,.5],np.float32),**kw)
    with pytest.raises(ValueError,match="WEIGHT_COUNT_DOMAIN"):
        SourceWeights.from_w32(np.array([0]),np.array([],int),np.array([],np.float32),**kw)
    with pytest.raises(ValueError,match="WEIGHT_PACKET_DOMAIN"):
        SourceWeights.from_w32(np.array([1]),np.array([0]),np.array([-1.],np.float32),**kw)
    with pytest.raises(ValueError,match="WEIGHT_SIMPLEX"):
        SourceWeights.from_w32(np.array([1]),np.array([0]),np.array([3.],np.float32),**kw)
    with pytest.raises(ValueError,match="MATERIAL_CELL_DOMAIN"):
        decode_occurrence_coordinates(np.array([[-1,1,1]]),np.array([[0,0,0]]),
           8,np.array([],int),np.empty((0,3)),material=True)
    with pytest.raises(ValueError,match="DUPLICATE_INDEX"):
        decode_occurrence_coordinates(np.array([[1,1,1]]),np.array([[0,0,0]]),
           8,np.array([0,0]),np.zeros((2,3)),material=True)


def test_npz_member_validation_and_graph_overflow():
    from io import BytesIO
    import zipfile
    from models.rss_vnext.mars_source_core_v1 import _npz
    b=BytesIO()
    arr=BytesIO()
    np.save(arr,np.array([1],np.int16))
    with zipfile.ZipFile(b,"w") as z:
        z.writestr("v.npy",arr.getvalue())
        with pytest.warns(UserWarning,match="Duplicate name"):
            z.writestr("v.npy",arr.getvalue())
    with pytest.raises(ValueError,match="NPZ_MEMBERS"):
        _npz(b.getvalue(),("v",))
    b=BytesIO()
    with zipfile.ZipFile(b,"w") as z:
        z.writestr("../v.npy",arr.getvalue())
    with pytest.raises(ValueError,match="NPZ_MEMBERS"):
        _npz(b.getvalue(),("v",))
    b=BytesIO()
    with zipfile.ZipFile(b,"w") as z:
        z.writestr("v.npy",arr.getvalue()[:-1])
    with pytest.raises(ValueError,match="NPY_HEADER_EXTENT"):
        _npz(b.getvalue(),("v",))
    d=np.broadcast_to(np.eye(4)[:3],(1,2,3,4)).copy()
    with pytest.raises(ValueError,match="GRAPH_PARENT_DOMAIN"):
        decode_local_motion(d,np.zeros((2,3)),np.array([2**64-1,0],np.uint64))


def test_escape_range_and_nonfinite_affine_fail_closed():
    # Finite input numbers can still overflow the reconstructed affine chain.
    cell=np.array([[32,32,32]],np.int32)
    offset=np.zeros((1,3),np.uint8)
    escape=np.array([0],int)
    with pytest.raises(ValueError,match="MATERIAL_ESCAPE_RANGE"):
        decode_occurrence_coordinates(cell,offset,8,escape,
                                      np.array([[1e200,0,0]]),material=True)
    with pytest.raises(ValueError,match="GRAPH_ESCAPE_RANGE"):
        decode_occurrence_coordinates(cell,offset,8,escape,
                                      np.array([[1e200,0,0]]),material=False)
    np.testing.assert_array_equal(decode_occurrence_coordinates(
        np.array([[63,0,32]]),offset,8,escape,np.array([[.5,-.5,0]]),material=True),[[.5,-.5,0]])
    np.testing.assert_array_equal(decode_occurrence_coordinates(
        np.array([[83,-26,32]]),offset,8,escape,np.array([[.8,-.9,0]]),material=False),[[.8,-.9,0]])
    # Global range alone is insufficient: escapes must still belong to their
    # own authoritative stored cell; never silently shift the address.
    for is_material in (True,False):
        with pytest.raises(ValueError,match="ESCAPE_CELL_BINDING"):
            decode_occurrence_coordinates(cell,offset,8,escape,
                                          np.array([[.2,0,0]]),material=is_material)
    p=np.arange(-1,11,dtype=np.int32)
    delta=np.broadcast_to(np.eye(4,dtype=np.float32)[:3],(2,12,3,4)).copy()
    delta[1,:,:3,:3] *= np.float32(1e38)
    with pytest.raises(ValueError,match="NONFINITE_GLOBAL_MOTION"):
        decode_local_motion(delta,np.zeros((12,3)),p)
    kw=dict(vertex_count=1,joint_count=1)
    w=SourceWeights.from_w32(np.array([1]),np.array([0]),np.array([1.],np.float32),**kw)
    t=np.eye(4)[None,:3,:].copy()
    t[0,0,0]=1e308
    with pytest.raises(ValueError,match="NONFINITE_SKIN_INFLUENCE"):
        w.deform(np.array([[2.,0.,0.]]),t)


def test_manifest_duplicate_and_nonfinite(tmp_path):
    from models.rss_vnext.mars_source_core_v1 import _manifest
    p=tmp_path/"MANIFEST.json"
    for data,match in (
        ('{"key":1,"key":2}',"MANIFEST_DUPLICATE_KEY"),
        ('{"nested":{"key":1,"key":2}}',"MANIFEST_DUPLICATE_KEY"),
        ('{"key":NaN}',"MANIFEST_NONFINITE"),
        ('{"key":Infinity}',"MANIFEST_NONFINITE"),
        ('{"key":1e999}',"MANIFEST_NONFINITE"),
    ):
        p.write_text(data)
        with pytest.raises(ValueError,match=match):
            _manifest(tmp_path,digest(p))


def _repin_synthetic(packet, changed_packet, **on_disk_arrays):
    """Produce a new externally trusted synthetic packet; not an in-place repair."""
    core, authority, actor, _, _, ep = packet
    path = core / "actors" / actor / changed_packet
    with np.load(path, allow_pickle=False) as old:
        arrays = {k: old[k] for k in old.files}
    arrays.update(on_disk_arrays)
    np.savez(path, **arrays)
    cm = json.loads((core/"MANIFEST.json").read_text())
    cm["actors"][actor]["files"][changed_packet] = record(path)
    cp = save_json(core/"MANIFEST.json", cm)
    wm = json.loads((authority/"MANIFEST.json").read_text())
    wm["core_manifest_sha256"] = cp
    if changed_packet in wm["actors"][actor]["core_binding"]:
        wm["actors"][actor]["core_binding"][changed_packet] = digest(path)
    wp = save_json(authority/"MANIFEST.json", wm)
    return core, authority, actor, cp, wp, ep


def test_authoritative_packets_and_exclusive_G_provenance(packet):
    d = load(packet)
    m, a, g, local = d.M_packet, d.A_packet, d.G_address, d.local_motion_packet
    assert m.coordinates.material and not a.coordinates.material
    assert m.coordinates.bits == 8 and a.coordinates.bits == 10
    np.testing.assert_array_equal(m.coordinates.decode(), d.vertices)
    np.testing.assert_array_equal(a.coordinates.decode(), d.joints)
    # Stored upper edge cell 33 must NOT be replaced by floor(decoded XYZ)=34.
    assert m.coordinates.cell[2,0] == 33 and m.coordinates.offset[2,0] == 255
    assert int(np.floor((d.vertices[2,0]+.5)*64)) == 34
    assert m.coordinates.cell.dtype == np.uint8
    assert m.coordinates.escape_row.dtype == np.uint32
    np.testing.assert_array_equal(m.coordinates.escape_row,[3])
    np.testing.assert_array_equal(m.coordinates.escape_xyz,[[0,np.float32(.02),0]])
    np.testing.assert_array_equal(m.faces, d.faces)
    assert m.faces.dtype == np.uint16
    # Coincident material occurrences retain different authoritative W, not welded.
    np.testing.assert_array_equal(m.coordinates.cell[0],m.coordinates.cell[1])
    np.testing.assert_array_equal(d.vertices[0],d.vertices[1])
    assert not np.array_equal(d.W.dense()[0],d.W.dense()[1])
    np.testing.assert_array_equal(a.coordinates.cell[[2,4],0],[-2,64])
    np.testing.assert_array_equal(a.parent,[2,-1,-1,2,0,3])
    np.testing.assert_array_equal(a.source_node_ids,[9,4,22,7,16,12])
    assert a.parent.dtype == np.int32
    np.testing.assert_array_equal(g.original_link,[0,0,1,-1])
    np.testing.assert_array_equal(g.effective_link,d.G_link)
    np.testing.assert_array_equal(g.patch_index,[2])
    np.testing.assert_array_equal(g.patch_cell,[32*4096+32*64+32])
    np.testing.assert_array_equal(g.exact_mask,[True,True,False,False])
    np.testing.assert_array_equal(g.patch_mask,[False,False,True,False])
    np.testing.assert_array_equal(g.missing_mask,[False,False,False,True])
    assert np.all(g.exact_mask.astype(int)+g.patch_mask+g.missing_mask == 1)
    np.testing.assert_array_equal(local.delta_local.dtype,np.float32)
    np.testing.assert_array_equal(local.pose_ids,d.pose_ids)
    np.testing.assert_array_equal(local.train_pose,d.train_pose)
    np.testing.assert_array_equal(local.held_pose,d.held_pose)
    assert local.reference_index.shape == ()
    np.testing.assert_array_equal(decode_local_motion(local.delta_local, d.joints,
                                                       d.parent),d.pose_transforms)
    # Both legacy exposed arrays and new authority views cannot be un-frozen.
    for arr in (m.coordinates.cell,m.coordinates.offset,m.coordinates.escape_row,
                m.coordinates.escape_xyz,m.faces,a.coordinates.cell,
                a.coordinates.offset,a.coordinates.escape_row,a.coordinates.escape_xyz,
                a.parent,a.source_node_ids,a.role_candidate,g.original_link,
                g.effective_link,g.patch_index,g.patch_cell,g.exact_mask,g.patch_mask,
                g.missing_mask,local.delta_local,local.reference_index,local.pose_ids,
                local.train_pose,local.held_pose,d.vertices,d.faces,d.joints,d.parent,
                d.source_node_ids,d.G_coords,d.G_features,d.G_link,d.pose_transforms,
                d.W.ptr,d.W.joint,d.W.weight,d.W.raw_weight):
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr.setflags(write=True)


def test_source_binding_and_wrong_face_pose_scope(packet):
    d = load(packet)
    b = d.source_binding
    core,authority,actor,cp,wp,_ = packet
    folder = core/"actors"/actor
    assert b.source_vertex_pack_sha256 == "0"*64
    assert b.material_packet_sha256 == digest(folder/"M.npz")
    assert b.articulation_packet_sha256 == digest(folder/"A.npz")
    assert b.G_packet_sha256 == digest(folder/"G_FLOAT.npz")
    assert b.G_patch_packet_sha256 == digest(folder/"G_ADDRESS_PATCH.npz")
    assert b.motion_packet_sha256 == digest(folder/"LOCAL_MOTION_QUALIFICATION.npz")
    assert b.W32_packet_sha256 == digest(authority/"actors/synthetic_W32.npz")
    assert b == load(packet).source_binding
    d.require_source_scope(b.source_scope_sha256)
    f=np.array([0,1]); q=np.array([[.2,.3,.5],[.1,.6,.3]])
    np.testing.assert_array_equal(
        d.surface_points(f,q,pose_index=1,face_corner_scope_sha256=b.face_corner_scope_sha256,
                         pose_scope_sha256=b.pose_scope_sha256),
        d.surface_points(f,q,pose_index=1))
    np.testing.assert_array_equal(d.posed_vertices(1,pose_scope_sha256=b.pose_scope_sha256),
                                  d.posed_vertices(1))
    with pytest.raises(ValueError,match="SOURCE_SCOPE_BINDING"):
        d.require_source_scope("1"*64)
    with pytest.raises(ValueError,match="FACE_CORNER_SCOPE_BINDING"):
        d.surface_points(f,q,face_corner_scope_sha256="1"*64)
    with pytest.raises(ValueError,match="POSE_SCOPE_BINDING"):
        d.posed_vertices(1,pose_scope_sha256="1"*64)
    # A separately trusted reordered face packet must not accept old face/corner
    # addresses, even though material occurrence XYZ and W are unchanged.
    packet2=_repin_synthetic(packet,"M.npz",faces=d.M_packet.faces[::-1])
    d2=load(packet2)
    np.testing.assert_array_equal(d2.vertices,d.vertices)
    assert d2.source_binding.face_corner_scope_sha256 != b.face_corner_scope_sha256
    with pytest.raises(ValueError,match="FACE_CORNER_SCOPE_BINDING"):
        d2.surface_points(f,q,face_corner_scope_sha256=b.face_corner_scope_sha256)
    # New pose-ID scope is distinguishable even when numerical transforms match.
    packet3=_repin_synthetic(packet2,"LOCAL_MOTION_QUALIFICATION.npz",
                             pose_ids=np.array(["reference","new_pose_id"]))
    d3=load(packet3)
    np.testing.assert_array_equal(d3.pose_transforms,d2.pose_transforms)
    assert d3.source_binding.pose_scope_sha256 != d2.source_binding.pose_scope_sha256
    with pytest.raises(ValueError,match="POSE_SCOPE_BINDING"):
        d3.surface_points(f,q,pose_index=1,
                          pose_scope_sha256=d2.source_binding.pose_scope_sha256)


def test_singular_parent_preserves_unrecoverable_raw_local_motion(packet):
    d=load(packet)
    delta=d.local_motion_packet.delta_local.copy()
    # A finite singular parent collapses descendants along every local axis.
    # Its child's translation therefore cannot be recovered from global skin.
    delta[1,2,:,:3]=0.
    packet2=_repin_synthetic(packet,"LOCAL_MOTION_QUALIFICATION.npz",delta_local=delta)
    d2=load(packet2)
    delta2=delta.copy();delta2[1,0,:,3]=[.3,.4,.5]
    packet3=_repin_synthetic(packet2,"LOCAL_MOTION_QUALIFICATION.npz",delta_local=delta2)
    d3=load(packet3)
    np.testing.assert_array_equal(d2.pose_transforms,d3.pose_transforms)
    np.testing.assert_array_equal(d2.posed_vertices(1),d3.posed_vertices(1))
    np.testing.assert_array_equal(d2.local_motion_packet.delta_local,delta)
    np.testing.assert_array_equal(d3.local_motion_packet.delta_local,delta2)
    assert not np.array_equal(d2.local_motion_packet.delta_local,d3.local_motion_packet.delta_local)
    assert d2.source_binding.pose_scope_sha256 != d3.source_binding.pose_scope_sha256


def test_explicit_G_patch_validation_entrypoint(packet):
    d=load(packet)
    # Exact G cell can be overwritten by an explicitly pinned patch, but
    # duplicate patch index and missing G target fail closed.
    assert d.G_address.original_link[2] == 1 and d.G_address.effective_link[2] == 0
    packet2=_repin_synthetic(packet,"G_ADDRESS_PATCH.npz",
                             index=np.array([2,2],np.uint32),
                             G_cell=np.array([133152,133152],np.int32))
    with pytest.raises(ValueError,match="DUPLICATE_INDEX"):
        load(packet2)
    packet3=_repin_synthetic(packet2,"G_ADDRESS_PATCH.npz",
                             index=np.array([2],np.uint32),
                             G_cell=np.array([0],np.int32))
    with pytest.raises(ValueError,match="G_PATCH_MISSING_TARGET"):
        load(packet3)
