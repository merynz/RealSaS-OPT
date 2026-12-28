"""Synthetic native affine evidence and strict provenance, no source assets."""
from hashlib import sha256
import json
import numpy as np
import pytest

from test_rss_vnext_mars_source_core_v1 import packet, record, save_json
from models.rss_vnext.native_factory_source_use_v8 import read_mars_factory_source_v1
from models.rss_vnext.mars_source_core_v1 import SOURCE_PURPOSE
from models.rss_vnext.mars_authored_frame_evidence_v1 import (
    PURPOSE,load_source_authored_frame_evidence_v1,
)

def _load_core(e):
    return read_mars_factory_source_v1(e["c"],e["w"],e["a"],source_manifest_sha256=e["cp"],
        weight_manifest_sha256=e["wp"],source_purpose=SOURCE_PURPOSE)

def _repin_core(e):
    e["cp"]=save_json(e["c"]/"MANIFEST.json",e["cm"])
    e["wm"]["core_manifest_sha256"]=e["cp"]
    e["wp"]=save_json(e["w"]/"MANIFEST.json",e["wm"])
    e["source"]=_load_core(e)

def _pin(e,embedded=False):
    path=e["c"]/"evidence"/e["a"]
    np.savez_compressed(path/"AUTHORED_REFERENCE_FRAMES.npz",**e["arrays"])
    fr=record(path/"AUTHORED_REFERENCE_FRAMES.npz")
    e["receipt"]["sidecar_sha256"]=fr["sha256"]
    ch=save_json(path/"AUTHORED_REFERENCE_CHANNELS.json",e["receipt"])
    files={"AUTHORED_REFERENCE_FRAMES.npz":fr,"AUTHORED_REFERENCE_CHANNELS.json":record(path/"AUTHORED_REFERENCE_CHANNELS.json")}
    if embedded:
        e["cm"]["actors"][e["a"]]["source_frame_evidence"]=files
        _repin_core(e);e["ep"]=None
    else:
        m=dict(scope="typed evidence ONLY; not training or physical authority",core_manifest_sha=e["cp"],
            semantic_role_names=["anatomy","garment","hair","accessory"],
            actors={e["a"]:dict(files={k:v["sha256"]for k,v in files.items()})})
        e["ep"]=save_json(e["c"]/"evidence"/"MANIFEST.json",m)

@pytest.fixture
def authored(packet):
    c,w,a,cp,wp,_=packet
    cm=json.loads((c/"MANIFEST.json").read_bytes());wm=json.loads((w/"MANIFEST.json").read_bytes())
    mp=c/"actors"/a/"LOCAL_MOTION_QUALIFICATION.npz"
    with np.load(mp,allow_pickle=False) as z: m={k:z[k]for k in z.files}
    m["pose_ids"]=np.array(["default","clip:0:t:1.0"])
    np.savez_compressed(mp,**m);cm["actors"][a]["files"][mp.name]=record(mp)
    e=dict(c=c,w=w,a=a,cp=cp,wp=wp,cm=cm,wm=wm)
    _repin_core(e);s=e["source"]
    jids=s.source_node_ids
    ids=np.array([13,9,4,22,7,16,12,99])
    par=np.array([22,13,-1,-1,22,9,7,13])
    ix={int(n):i for i,n in enumerate(ids)}
    rows=np.array([ix[int(n)]for n in jids]);N=len(ids);J=len(jids)
    source_to_mars=np.eye(4)
    world=np.broadcast_to(np.eye(4),(N,4,4)).copy()
    world[rows,:3,3]=s.joints
    world[0,:3,:3]=[[1,.1,0],[0,2,0],[0,0,.5]]
    world[0,:3,3]=[-.2,.1,.3]
    world[7,:3,3]=[2.,3.,4.]
    # Different authored frame bases at coincident source pivots.
    world[2,:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]
    local=np.stack([world[i]if p<0 else np.linalg.inv(world[ix[int(p)]])@world[i]for i,p in enumerate(par)])
    contracted=world[rows];graphlocal=np.stack([contracted[i] if p<0 else np.linalg.inv(contracted[p])@contracted[i]for i,p in enumerate(s.parent)])
    params=np.zeros((N,4),bool);params[:,0]=True
    # Node 22 is a simple authored translation, not a matrix.
    idx=ix[22];params[idx]=[False,True,False,False]
    trans=np.zeros((N,3));trans[idx]=local[idx,:3,3]
    palette=np.array([9,4,22,99,13,9,7,12]) # same node in two skins, valid original palette
    ib=np.broadcast_to(np.eye(4),(len(palette),4,4)).copy();ib[5,:3,3]=[1,2,3];explicit=np.ones(len(palette),bool);explicit[:4]=False
    channel0=dict(clip=0,clip_name="clip",native_target_node=13,retained_joint_row=None,path="scale",
        sampler=0,time_accessor=0,value_accessor=1,interpolation="LINEAR",keys=2,span=[0.0,1.0])
    channel1=dict(clip=0,clip_name="clip",native_target_node=9,retained_joint_row=0,path="rotation",
        sampler=1,time_accessor=2,value_accessor=3,interpolation="STEP",keys=2,span=[0.0,1.0])
    e["arrays"]=dict(native_node_ids=ids,native_node_names=np.array(["native"]*N),native_parent_ids=par,
        source_joint_node_ids=jids,retained_joint_parent=s.parent,native_default_local=local,
        native_default_world=world,native_reference_local=local.copy(),native_reference_world=world.copy(),
        native_default_param_present=params,native_default_rotation_xyzw=np.tile([0.,0.,0.,1.],(N,1)),
        native_default_translation=trans,native_default_scale=np.ones((N,3)),source_to_mars_similarity=source_to_mars,
        canonical_reference_world_frames_all_nodes=world.copy(),canonical_reference_world_frames_retained=contracted,
        canonical_reference_graph_local_frames=graphlocal,native_intermediate_path_ptr=np.array([0,1,1,1,1,1,1]),
        native_intermediate_path_nodes=np.array([13]),original_ibm_skin_ptr=np.array([0,4,8]),
        original_ibm_palette_node_ids=palette,original_ibm_matrices=ib,original_ibm_explicit=explicit,
        reference_index=np.array(s.reference_index,dtype=np.int64),pose_ids=s.pose_ids,train_pose=s.train_pose,held_pose=s.held_pose,
        source_sample_clips=np.array([-1,0]),source_sample_time_mask=np.array([False,True]),
        source_sample_times=np.array([0.,1.]))
    e["receipt"]=dict(actor=a,raw_source_pins={"zip":{"id":"synthetic","sha":"a"*64}},
        frame_kind="ACTUAL_SOURCE_AUTHORED_REFERENCE_AFFINE",
        canonical_transform="source_to_mars_similarity @ native_world_frame",
        both_glTF_default_and_selected_reference_saved=True,
        exact_semantic_control_provenance="SOURCE_ANIMATION_CHANNELS_ONLY_NO_LIMIT_OR_IK_INFERENCE",
        ref_index=0,ref_id="default",ref_clip=-1,ref_time=None,sample_states=2,validated_joint_nodes=J,total_native_nodes=N,
        intermediate_joint_edges=1,intermediate_native_node_addresses=[13],native_nonjoint_animated_nodes=[13],
        channel_counts={"scale":1,"rotation":1},nonjoint_target_channel_counts={"scale":1},cfx=0.,
        validation=dict(w_exact=True,packed_world_matrix_max_error=0.,native_pos_maxerr=0.,joint_pivot_maxerr=0.),
        channel_records=[channel0,channel1],sidecar_sha256="")
    _pin(e);return e

def _read(e,**kwargs):
    k=dict(purpose=PURPOSE,evidence_manifest_sha256=e["ep"]);k.update(kwargs)
    return load_source_authored_frame_evidence_v1(e["c"],e["source"],**k)

def test_external_source_frames_preserve_raw_arrays_and_absence(authored):
    x=_read(authored);s=authored["source"]
    assert x.source_scope_sha256==s.source_binding.source_scope_sha256 and x.pose_scope_sha256==s.source_binding.pose_scope_sha256
    assert not x.animation_key_values_available and not x.legal_control_claim and not x.canonical_frame_admission
    for k,v in authored["arrays"].items():
        np.testing.assert_array_equal(x.arrays[k],v)
        assert x.arrays[k].dtype == v.dtype
        with pytest.raises(ValueError):x.arrays[k].setflags(write=True)
    assert x.channels[0].retained_joint_row is None and x.channels[1].retained_joint_row==0
    assert len(x.arrays["source_joint_node_ids"])!=len(x.arrays["original_ibm_palette_node_ids"])
    assert x.arrays["original_ibm_skin_ptr"].tolist()==[0,4,8]
    assert not x.arrays["original_ibm_explicit"][2]
    assert max(x.diagnostics.values())<1e-12
    with pytest.raises(TypeError):x.arrays["native_node_ids"]=np.arange(3)
    with pytest.raises(ValueError,match="ADDRESS_SCOPE"):x.require_source_scope("0"*64,x.pose_scope_sha256)

def test_embedded_b6_scope_requires_new_owner_token(authored):
    old=authored["source"].source_binding.source_scope_sha256;old_ep=authored["ep"]
    _pin(authored,embedded=True);x=_read(authored)
    assert x.evidence_manifest_sha256==authored["cp"] and x.source_scope_sha256!=old
    with pytest.raises(ValueError,match="EMBEDDED_BINDING"):_read(authored,evidence_manifest_sha256=old_ep)
    assert x.arrays["original_ibm_palette_node_ids"].shape==(8,)

@pytest.mark.parametrize("change",[
    "native_cycle","wrong_parent","wrong_retained_id","unsigned_overflow","wrong_frame","wrong_graph_local",
    "wrong_path","wrong_path_length","wrong_matrix_mask","wrong_trs","bad_quaternion","bad_ibm","ibm_duplicate",
    "mixed_ibm_presence","bad_source_pose","bad_mode","bad_clip_time","bad_channel_node","bad_channel_row","bad_channel_dup",
    "bad_channel_count","bad_ref_time","bad_raw_pin","bad_authority","reflection","anisotropic_calibration","pivot_escape",
    "nonfinite","fk_overflow","bad_cfx"
])
def test_repinned_bad_evidence_fails_closed(authored,change):
    f=authored["arrays"];r=authored["receipt"]
    if change=="native_cycle":f["native_parent_ids"][0]=99
    elif change=="wrong_parent":f["retained_joint_parent"]=np.array([-1,-1,-1,2,0,3])
    elif change=="wrong_retained_id":f["source_joint_node_ids"]=f["source_joint_node_ids"][::-1]
    elif change=="unsigned_overflow":f["native_node_ids"]=f["native_node_ids"].astype(np.uint64);f["native_node_ids"][0]=2**63
    elif change=="wrong_frame":f["native_default_world"][0,1,3]+=.01
    elif change=="wrong_graph_local":f["canonical_reference_graph_local_frames"][0,1,1]+=.01
    elif change=="wrong_path":f["native_intermediate_path_nodes"][0]=99
    elif change=="wrong_path_length":f["native_intermediate_path_ptr"][1]=0
    elif change=="wrong_matrix_mask":f["native_default_param_present"][0,1]=True
    elif change=="wrong_trs":f["native_default_translation"][3,0]+=.01
    elif change=="bad_quaternion":f["native_default_rotation_xyzw"][0]=0
    elif change=="bad_ibm":f["original_ibm_matrices"][2,1,3]=1
    elif change=="ibm_duplicate":f["original_ibm_palette_node_ids"][0]=f["original_ibm_palette_node_ids"][1]
    elif change=="mixed_ibm_presence":f["original_ibm_explicit"][0]=True
    elif change=="bad_source_pose":f["pose_ids"]=np.array(["default","clip:0:t:0.5"])
    elif change=="bad_mode":f["source_sample_time_mask"][0]=True
    elif change=="bad_clip_time":f["source_sample_times"][1]=.5
    elif change=="bad_channel_node":r["channel_records"][0]["native_target_node"]=400
    elif change=="bad_channel_row":r["channel_records"][0]["retained_joint_row"]=0
    elif change=="bad_channel_dup":r["channel_records"].append(dict(r["channel_records"][0]))
    elif change=="bad_channel_count":r["channel_counts"]={"scale":50}
    elif change=="bad_ref_time":r["ref_time"]=0
    elif change=="bad_raw_pin":r["raw_source_pins"]["zip"]["sha"]="x"
    elif change=="bad_authority":r["exact_semantic_control_provenance"]="new physical controls"
    elif change=="reflection":f["source_to_mars_similarity"][0,0]=-1
    elif change=="anisotropic_calibration":f["source_to_mars_similarity"][0,0]=2
    elif change=="pivot_escape":
        # A consistent graph/frame translation is still wrong source cell address.
        for key in ["native_default_world","native_reference_world","canonical_reference_world_frames_all_nodes",
                    "canonical_reference_world_frames_retained"]:
            f[key]=f[key].copy();f[key][:,0,3]+=.1
        for key in ["native_default_local","native_reference_local"]:
            f[key]=f[key].copy();f[key][f["native_parent_ids"]<0,0,3]+=.1
        f["native_default_translation"][3,0]+=.1
        f["canonical_reference_graph_local_frames"][f["retained_joint_parent"]<0,0,3]+=.1
    elif change=="nonfinite":f["native_reference_local"][0,0,0]=np.nan
    elif change=="fk_overflow":
        f["native_default_local"][3,0,0]=1e308;f["native_default_local"][0,0,0]=1e308
    elif change=="bad_cfx":r["cfx"]=1.0
    _pin(authored)
    with pytest.raises(ValueError):_read(authored)

def test_missing_pin_and_wrong_purpose_and_changed_bytes(authored):
    with pytest.raises(ValueError,match="EXTERNAL_EVIDENCE_PIN"):_read(authored,evidence_manifest_sha256=None)
    with pytest.raises(ValueError,match="SOURCE_DOMAIN"):_read(authored,purpose=SOURCE_PURPOSE)
    with pytest.raises(ValueError,match="CHECKSUM_MISMATCH"):_read(authored,evidence_manifest_sha256="0"*64)
    p=authored["c"]/"evidence"/authored["a"]/"AUTHORED_REFERENCE_CHANNELS.json"
    p.write_bytes(p.read_bytes()+b" ")
    with pytest.raises(ValueError,match="CHECKSUM_MISMATCH"):_read(authored)

def test_absence_and_affine_scale_are_preserved_not_guessed(authored):
    # Genuine source singular world affine is permitted if exact composition.
    # Node 99 is a non-retained leaf and an original palette member.
    f=authored["arrays"]
    i=int(np.flatnonzero(f["native_node_ids"]==99)[0]);pa=int(np.flatnonzero(f["native_node_ids"]==13)[0])
    for key in ("native_default_local","native_reference_local"):
        f[key][i,:3,0]=0.
    for l,w in (("native_default_local","native_default_world"),("native_reference_local","native_reference_world")):
        f[w][i]=f[w][pa]@f[l][i]
    f["canonical_reference_world_frames_all_nodes"][i]=f["native_reference_world"][i]
    _pin(authored);x=_read(authored)
    assert np.linalg.det(x.arrays["native_reference_world"][i,:3,:3])==0.
    assert not x.legal_control_claim
