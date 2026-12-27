"""Synthetic isolated full source replay materialization; no private fixtures."""
import io,json,zipfile,warnings
from hashlib import sha256
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest

from models.rss_vnext.mars_source_bundle_writer_v1 import (
    SourceActorBundleInput, SourceActorBundlePins, write_source_replay_bundle_v1,
)
from models.rss_vnext.mars_source_g_linkage_v1 import SourceGArtifactPins
from models.rss_vnext.mars_source_core_v1 import SOURCE_PURPOSE, decode_local_motion
from models.rss_vnext.native_factory_source_use_v8 import read_mars_factory_source_v1

h=lambda v:sha256(v).hexdigest()
def npz(**x):
    b=io.BytesIO();np.savez_compressed(b,**x);return b.getvalue()
def jsonb(x):return json.dumps(x,allow_nan=False).encode()
def ids(x):return np.array(x,np.int64)


def fixture(actor="synthetic"):
    x=np.array([[0,0,0],[.015625,0,0],[0,.015625,0],[.015625,0,0]],np.float32)
    faces=np.array([[0,1,2],[0,3,2]],np.int32)
    joints=np.array([[.125,0,0],[0,0,0]],np.float32)
    parent=np.array([1,-1],np.int32);nodes=ids([20,10]);roles=np.array([1,-1],np.int8)
    d=np.broadcast_to(np.eye(4)[:3],(2,2,3,4)).copy()
    d[1,1,0,3]=.1;d[1,0,1,0]=.2
    T=decode_local_motion(d,joints,parent).astype(np.float32)
    pose_ids=np.array(["default","sample"])
    train=np.array([0],np.int32);held=np.array([1],np.int32)
    W=np.array([[1.,0.],[.25,.75],[0.,1.],[.75,.25]],np.float32)
    bary=np.array([[.2,.3,.5],[.5,.25,.25]],np.float32);area_face=np.array([0,1],np.int32)
    area=np.einsum("ni,nij->nj",bary,x[faces[area_face]])
    wa=np.einsum("ni,nij->nj",bary,W[faces[area_face]]).astype(np.float16)
    def key(a,b,c):return a*4096+b*64+c
    keys=np.array([key(32,32,32),key(33,32,32),key(32,33,32)],np.int32)
    b=dict(eval_native_X=x,joints=joints,parent=parent,source_node_ids=nodes,pose=T,
           pose_ids=pose_ids,train_pose=train,held_pose=held,cell=keys,
           eval_native_cell=np.array([0,1,2,1],np.int32),eval_area_face=area_face,
           eval_area_bary=bary,eval_area_X=area,eval_native_W=W.astype(np.float16),eval_area_W=wa)
    v=dict(faces=faces,skin_indptr=np.array([0,1,3,4,6],np.int32),
           skin_columns=np.array([0,0,1,1,0,1],np.uint16),
           skin_weights=np.array([1,.25,.75,1,.75,.25],np.float32),roles=roles)
    C=np.eye(4);native_nodes=ids([10,20]);world=np.broadcast_to(np.eye(4),(2,4,4)).copy()
    world[1,:3,3]=joints[0]
    f=dict(native_node_ids=native_nodes,native_reference_world=world,
           source_joint_node_ids=nodes,retained_joint_parent=parent,
           source_to_mars_similarity=C,canonical_reference_world_frames_all_nodes=world,
           canonical_reference_world_frames_retained=world[::-1],reference_index=np.array(0,np.int64),
           pose_ids=pose_ids,train_pose=train,held_pose=held)
    fb=npz(**f)
    c=dict(actor=actor,frame_kind="ACTUAL_SOURCE_AUTHORED_REFERENCE_AFFINE",
           both_glTF_default_and_selected_reference_saved=True,
           exact_semantic_control_provenance="SOURCE_ANIMATION_CHANNELS_ONLY_NO_LIMIT_OR_IK_INFERENCE",
           sidecar_sha256=h(fb),ref_index=0,ref_id="default",sample_states=2,
           validated_joint_nodes=2,total_native_nodes=2,
           validation=dict(packed_world_matrix_max_error=0.,native_pos_maxerr=0.,joint_pivot_maxerr=0.,w_exact=True))
    cb=jsonb(c);pb=npz(index=np.empty(0,np.uint32),G_cell=np.empty(0,np.int32))
    coords=np.array([[0,32,32,32],[0,33,32,32],[0,32,33,32]],np.int32);features=np.arange(96,dtype=np.float32).reshape(3,32)
    gb=npz(coords=coords,feats=features)
    rr=dict(actor=actor,resolution=1024,latent_resolution=64,
            status="COMPLETE_SOURCE_G_QUALIFICATION_DIAGNOSTIC",optimizer_steps=0,
            training_admission=False,production_admission=False,teacher_admission=False,
            artifacts={"G_FLOAT.npz":{"sha256":h(gb),"bytes":len(gb)}},
            stages={k:{"status":"PASS"}for k in ("SOURCE_OVOXEL","DIRECT_OVOXEL_DECODE","STRICT_SOURCE_VAE_RESTORE","SOURCE_FLOAT_VAE_CACHE_FREE")},
            source_npz_sha256="a"*64,checkpoint_pins={"encoder":"b"*64,"decoder":"c"*64,"decoder_resolution":1024})
    rb=jsonb(rr);g=SourceGArtifactPins(actor,h(gb),h(rb),"a"*64,"b"*64,"c"*64)
    bb=npz(**b);vb=npz(**v)
    p=SourceActorBundlePins(actor,h(bb),h(vb),h(fb),h(cb),h(pb),g,8,8)
    return SourceActorBundleInput(p,bb,vb,fb,cb,pb,gb,rb),b,v,f,c


def rebase(inp,b):
    z=npz(**b);return replace(inp,source_pack_bytes=z,pins=replace(inp.pins,source_pack_sha256=h(z)))


def revertex(inp,v):
    z=npz(**v);return replace(inp,vertex_pack_bytes=z,pins=replace(inp.pins,vertex_pack_sha256=h(z)))


def reframe(inp,f,c):
    z=npz(**f);c["sidecar_sha256"]=h(z);cb=jsonb(c)
    return replace(inp,authored_frames_bytes=z,authored_channels_bytes=cb,
                   pins=replace(inp.pins,authored_frames_sha256=h(z),authored_channels_sha256=h(cb)))


def write(inp,dest):
    return write_source_replay_bundle_v1([inp],dest,source_purpose=SOURCE_PURPOSE)


def test_complete_staged_source_bundle_and_actual_owner_readout(tmp_path):
    inp,b,v,f,c=fixture()
    r=write(inp,tmp_path/"deliverable")
    assert r.actors==1 and r.bundle_root==tmp_path/"deliverable"/"bundle"
    assert h((r.source_root/"MANIFEST.json").read_bytes())==r.source_manifest_sha256
    assert h((r.weight_root/"MANIFEST.json").read_bytes())==r.weight_manifest_sha256
    assert h((r.bundle_root/"VERIFICATION.json").read_bytes())==r.verification_sha256
    m=json.loads((r.source_root/"MANIFEST.json").read_text())
    assert m["source_only"] is True and m["admission"] is False and not m["compact_R_included"]
    folder=r.source_root/"actors"/"synthetic"
    assert set(z.name for z in folder.iterdir())=={
        "M.npz","A.npz","G_FLOAT.npz","G_SOURCE_RECEIPT.json","G_ADDRESS_PATCH.npz","LOCAL_MOTION_QUALIFICATION.npz"}
    assert (folder/"G_FLOAT.npz").read_bytes()==inp.g_packet_bytes
    assert (r.source_root/"evidence"/"synthetic"/"AUTHORED_REFERENCE_FRAMES.npz").read_bytes()==inp.authored_frames_bytes
    d=read_mars_factory_source_v1(r.source_root,r.weight_root,"synthetic",
          source_manifest_sha256=r.source_manifest_sha256,weight_manifest_sha256=r.weight_manifest_sha256,
          source_purpose=SOURCE_PURPOSE)
    np.testing.assert_array_equal(d.vertices,b["eval_native_X"])
    np.testing.assert_array_equal(d.faces,v["faces"])
    np.testing.assert_array_equal(d.source_node_ids,b["source_node_ids"])
    assert d.W.dense()[1,0]!=d.W.dense()[3,0] # duplicate geometry, independent material address
    np.testing.assert_array_equal(d.surface_points(b["eval_area_face"],b["eval_area_bary"],pose_index=0),
         np.einsum("ni,nij->nj",b["eval_area_bary"].astype(float),d.vertices[v["faces"]]))
    verify=json.loads((r.bundle_root/"VERIFICATION.json").read_text())
    assert verify["status"]=="SOURCE_REPLAY_BUNDLE_VERIFIED" and not verify["visual_admission"]
    assert verify["actors"]["synthetic"]["replay"]["splits"]["held"]["native"]["fine"]==0


def test_deterministic_manifest_and_order_independent(tmp_path):
    a,*_=fixture("a");b,*_=fixture("b")
    ra=write_source_replay_bundle_v1([a,b],tmp_path/"one",source_purpose=SOURCE_PURPOSE)
    rb=write_source_replay_bundle_v1([b,a],tmp_path/"two",source_purpose=SOURCE_PURPOSE)
    assert (ra.source_manifest_sha256,ra.weight_manifest_sha256,ra.verification_sha256)==(
            rb.source_manifest_sha256,rb.weight_manifest_sha256,rb.verification_sha256)


def test_no_overwrite_existing_destination(tmp_path):
    inp,*_=fixture();dest=tmp_path/"existing";dest.mkdir();sentinel=dest/"sentinel";sentinel.write_text("keep")
    with pytest.raises(ValueError,match="DESTINATION_EXISTS_OR_INVALID"):write(inp,dest)
    assert sentinel.read_text()=="keep"
    assert len(list(dest.iterdir()))==1


def test_source_replay_only_no_admission(tmp_path):
    inp,*_=fixture();dest=tmp_path/"bad"
    with pytest.raises(ValueError,match="PURPOSE_HOLD"):
        write_source_replay_bundle_v1([inp],dest,source_purpose="TRAINING")
    assert not dest.exists()


@pytest.mark.parametrize("actors",[["../unsafe"],["a","A"],["CON"],["a."],[""]])
def test_actor_path_safety(tmp_path,actors):
    inputs=[fixture(x)[0] for x in actors];dest=tmp_path/"bad"
    with pytest.raises(ValueError,match="ACTOR_SCOPE"):
        write_source_replay_bundle_v1(inputs,dest,source_purpose=SOURCE_PURPOSE)
    assert not dest.exists()


def test_all_actor_preflight_before_any_staging(tmp_path,monkeypatch):
    import models.rss_vnext.mars_source_bundle_writer_v1 as mod
    a,*_=fixture("first");b,*_=fixture("second")
    b=replace(b,source_pack_bytes=b.source_pack_bytes+b'wrong')
    def forbidden(*args,**kwargs):raise AssertionError("stage created before preflight finished")
    monkeypatch.setattr(mod.tempfile,"mkdtemp",forbidden)
    with pytest.raises(ValueError,match="EXTERNAL_INPUT_PIN"):
        write_source_replay_bundle_v1([a,b],tmp_path/"bad",source_purpose=SOURCE_PURPOSE)
    assert not (tmp_path/"bad").exists()


def test_raw_face_order_mismatch_fails_scope_even_if_repinned(tmp_path):
    inp,b,v,f,c=fixture()
    v["faces"]=v["faces"][:,::-1].copy()
    with pytest.raises(ValueError,match="SOURCE_OCCURRENCE_FACE_BINDING"):
        write(revertex(inp,v),tmp_path/"bad")
    assert not (tmp_path/"bad").exists()


def test_raw_W_occurrence_mismatch_fails_scope_even_if_repinned(tmp_path):
    inp,b,v,f,c=fixture()
    v["skin_weights"][1:3]=[.75,.25]
    with pytest.raises(ValueError,match="SOURCE_OCCURRENCE_WEIGHT_BINDING"):
        write(revertex(inp,v),tmp_path/"bad")
    assert not (tmp_path/"bad").exists()


def test_genuine_zero_skin_source_row_not_materialized(tmp_path):
    inp,b,v,f,c=fixture()
    v["skin_indptr"]=np.array([0,0,2,3,5],np.int32)
    v["skin_columns"]=v["skin_columns"][1:];v["skin_weights"]=v["skin_weights"][1:]
    with pytest.raises(ValueError,match="UNSKINNED_SCOPE_HOLD"):
        write(revertex(inp,v),tmp_path/"bad")
    assert not (tmp_path/"bad").exists()


def test_authored_frame_ids_and_actual_raw_pivot_binding(tmp_path):
    inp,b,v,f,c=fixture()
    f["source_joint_node_ids"]=f["source_joint_node_ids"][::-1]
    with pytest.raises(ValueError,match="FRAME_SOURCE_GRAPH_OR_POSE_BINDING"):
        write(reframe(inp,f,c),tmp_path/"bad")
    inp,b,v,f,c=fixture()
    f["native_reference_world"][1,0,3]=.25
    f["canonical_reference_world_frames_all_nodes"]=f["native_reference_world"].copy()
    f["canonical_reference_world_frames_retained"]=f["native_reference_world"][::-1].copy()
    with pytest.raises(ValueError,match="FRAME_NUMERIC_BINDING"):
        write(reframe(inp,f,c),tmp_path/"bad2")


def test_source_frame_receipt_must_be_noncontrol_and_qualified(tmp_path):
    inp,b,v,f,c=fixture();c["exact_semantic_control_provenance"]="INFERRED_LEGAL_LIMITS"
    cb=jsonb(c);inp=replace(inp,authored_channels_bytes=cb,
                             pins=replace(inp.pins,authored_channels_sha256=h(cb)))
    with pytest.raises(ValueError,match="FRAME_RECEIPT"):
        write(inp,tmp_path/"bad")


def test_unreviewed_G_patch_rejected_even_when_source_pack_pin_matches(tmp_path):
    inp,b,v,f,c=fixture();b["eval_native_cell"][0]=1
    with pytest.raises(ValueError,match="UNREVIEWED_OVERRIDE"):
        write(rebase(inp,b),tmp_path/"bad")


def test_source_NPZ_duplicate_members_rejected(tmp_path):
    inp,b,v,f,c=fixture();buf=io.BytesIO(inp.source_pack_bytes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with zipfile.ZipFile(buf,"a") as z:z.writestr("eval_native_X.npy",z.read("eval_native_X.npy"))
    bb=buf.getvalue();inp=replace(inp,source_pack_bytes=bb,pins=replace(inp.pins,source_pack_sha256=h(bb)))
    with pytest.raises(ValueError,match="SOURCE_NPZ_MEMBERS"):write(inp,tmp_path/"bad")


def test_owner_readout_failure_never_publishes_partial_bundle(tmp_path,monkeypatch):
    import models.rss_vnext.mars_source_bundle_writer_v1 as mod
    inp,*_=fixture()
    def fail(*args,**kwargs):raise ValueError("actual readout rejected")
    monkeypatch.setattr(mod,"read_mars_factory_source_v1",fail)
    with pytest.raises(ValueError,match="actual readout rejected"):write(inp,tmp_path/"bad")
    assert not (tmp_path/"bad").exists()
    assert not list(tmp_path.glob(".mars_source_stage_*"))


def test_failed_independent_replay_court_never_publishes(tmp_path,monkeypatch):
    import models.rss_vnext.mars_source_bundle_writer_v1 as mod
    inp,*_=fixture()
    # Lower threshold below representational FP32 drift; production threshold
    # is not caller configurable. Verify actual owner readout/court gates publish.
    monkeypatch.setattr(mod,"_FINE",-1.)
    with pytest.raises(ValueError,match="SOURCE_MECHANICAL_REPLAY_HOLD"):write(inp,tmp_path/"bad")
    assert not (tmp_path/"bad").exists()
    assert not list(tmp_path.glob(".mars_source_stage_*"))


def test_scope_check_chunking_keeps_same_bound_and_outputs(tmp_path,monkeypatch):
    import models.rss_vnext.mars_source_bundle_writer_v1 as mod
    inp,*_=fixture()
    a=write(inp,tmp_path/"normal")
    monkeypatch.setattr(mod,"_SCOPE_BLOCK_COEFFICIENTS",3)
    b=write(inp,tmp_path/"chunked")
    assert a.source_manifest_sha256==b.source_manifest_sha256
    assert a.weight_manifest_sha256==b.weight_manifest_sha256
    assert a.verification_sha256==b.verification_sha256


def test_output_memory_budget_fails_before_staging(tmp_path,monkeypatch):
    import models.rss_vnext.mars_source_bundle_writer_v1 as mod
    inp,*_=fixture()
    monkeypatch.setattr(mod,"MAX_BUNDLE_OUTPUT_BYTES",1)
    def forbidden(*args,**kwargs):raise AssertionError("staged after budget hold")
    monkeypatch.setattr(mod.tempfile,"mkdtemp",forbidden)
    with pytest.raises(ValueError,match="BUNDLE_OUTPUT_BUDGET"):write(inp,tmp_path/"bad")


def test_staged_provenance_file_readback_tamper_never_publishes(tmp_path,monkeypatch):
    inp,*_=fixture()
    write_bytes=Path.write_bytes
    def bad(path,b):
        n=write_bytes(path,b)
        if path.name=="G_SOURCE_RECEIPT.json":
            write_bytes(path,b[:-1]+b"x")
        return n
    monkeypatch.setattr(Path,"write_bytes",bad)
    with pytest.raises(ValueError,match="STAGED_FILE_READBACK"):
        write(inp,tmp_path/"bad")
    assert not (tmp_path/"bad").exists()
    assert not list(tmp_path.glob(".mars_source_stage_*"))
