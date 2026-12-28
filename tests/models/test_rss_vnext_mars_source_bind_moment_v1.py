"""Synthetic source-only moment sidecar tests. No user source packets."""
import copy
from dataclasses import replace
import numpy as np
import pytest
from test_rss_vnext_mars_source_core_v1 import packet, record, save_json
from test_rss_vnext_mars_authored_frame_evidence_v1 import authored, _read
import test_rss_vnext_mars_typed_source_operator_v1 as direct_fixture
from models.rss_vnext.mars_source_core_v1 import SourceWeights
from models.rss_vnext.mars_source_bind_moment_v1 import (
    SCHEMA, PURPOSE, SKINNED, RIGID_NODE, BindReplayMode,
    SourceBindMomentV1, source_bind_moment_binding_v1,
    source_bind_moment_addresses_v1, load_source_bind_moment_v1,
    source_bind_pose_v1, source_bind_surface_v1,
)
REF = BindReplayMode.MARS_REFERENCE_RELATIVE_PLUS_MOMENT
DIRECT = BindReplayMode.AUTHORED_BIND_DIRECT

@pytest.fixture
def example(authored, tmp_path):
    s, a = authored["source"], _read(authored)
    mode=np.array([SKINNED,RIGID_NODE,SKINNED,SKINNED],np.uint8)
    owner=np.array([-1,1,-1,-1],np.int64)
    anchor, slots=source_bind_moment_addresses_v1(s,mode,owner)
    # Five carriers on row0; exact zero-sum anchor is hidden, one rigid row
    # with existing exact historical W. Coincident material rows 0/1 distinct.
    assert np.array_equal(anchor,[2,-1,6,7]) and np.array_equal(slots,[0,1,3,4])
    code=np.array([[.01,.02,0],[.03,-.01,0],[-.02,0,.01],[0,-.02,.01]],np.float64)
    q=dict(material_mode=mode,rigid_owner_graph_row=owner,anchor_slot=anchor.copy(),
           nonanchor_slot=slots.copy(),moment_code=code,moment_scale=np.array(1.,np.float64))
    root=tmp_path/"moment";(root/s.source_actor_key).mkdir(parents=True)
    m=dict(schema=SCHEMA,purpose=PURPOSE,actors={s.source_actor_key:dict(
        binding=source_bind_moment_binding_v1(s,a),encoding="F64",
        source_qualification_receipt_sha256="a"*64,packet={})})
    return s,a,root,q,m

def write(e, *, mutate_packet=None, mutate_manifest=None):
    s,a,root,q,m=e;q=copy.deepcopy(q);m=copy.deepcopy(m)
    if mutate_packet:mutate_packet(q)
    path=root/s.source_actor_key/"BIND_MOMENT.npz";np.savez(path,**q)
    m["actors"][s.source_actor_key]["packet"]=record(path)
    if mutate_manifest:mutate_manifest(m["actors"][s.source_actor_key])
    pin=save_json(root/"MANIFEST.json",m)
    return pin

def read(e,pin=None,**kw):
    s,a,root,q,m=e
    return load_source_bind_moment_v1(root,s,a,
        moment_manifest_sha256=pin or write(e),purpose=kw.pop("purpose",PURPOSE),**kw)

def args(o):
    b=o.source_binding
    return dict(moment_scope_sha256=b.moment_scope_sha256,
                pose_scope_sha256=b.pose_scope_sha256)

def oracle(s, o, k):
    # Independent direct per-slot reference q=m+u/w (not the moment formula).
    W=s.W;D=s.pose_transforms[k];u=np.zeros((len(W.joint),3))
    u[o.nonanchor_slot]=o.nonanchor_moment
    for i in range(len(s.vertices)):
        anchor=o.anchor_slot[i];sl=slice(W.ptr[i],W.ptr[i+1])
        if anchor>=0:u[anchor]=-u[sl].sum(0)
    x=np.zeros_like(s.vertices)
    for i in range(len(s.vertices)):
        for t in range(W.ptr[i],W.ptr[i+1]):
            q=s.vertices[i]+u[t]/W.weight[t]
            x[i]+=W.weight[t]*(D[W.joint[t],:,:3]@q+D[W.joint[t],:,3])
    return x

def test_exact_sparse_slot_oracle_and_corner_first(example):
    s,_,_,_,_=example;o=read(example);kw=args(o)
    old=s.posed_vertices(1).copy();now=o.posed_vertices(1,**kw)
    np.testing.assert_allclose(now,oracle(s,o,1),atol=1e-15,rtol=0)
    assert np.max(abs(now-old))>1e-4
    np.testing.assert_array_equal(now[1:],old[1:]) # rigid and no-moment rows unchanged
    np.testing.assert_allclose(o.posed_vertices(0,**kw),s.vertices,atol=1e-15,rtol=0)
    np.testing.assert_array_equal(s.posed_vertices(1),old)
    np.testing.assert_array_equal(o.material_mode,[SKINNED,RIGID_NODE,SKINNED,SKINNED])
    ids=np.array([0,1]);bary=np.array([[.2,.3,.5],[.1,.6,.3]])
    out=source_bind_surface_v1(ids,bary,mode=REF,moment=o,pose_index=1,
             face_corner_scope_sha256=o.source_binding.face_corner_scope_sha256,**kw)
    np.testing.assert_allclose(out,np.sum(now[s.faces[ids]]*bary[:,:,None],axis=1),atol=1e-15,rtol=0)
    assert not o.teacher_admission and not o.training_admission and not o.production_admission
    np.testing.assert_array_equal(source_bind_pose_v1(mode=REF,moment=o,pose_index=1,**kw),now)
    for v in (o.material_mode,o.anchor_slot,o.nonanchor_moment,o.carrier_graph_rows,
              o.anchor_graph_rows,o.moment_code,o.moment_scale,o.rigid_owner_graph_row):
        with pytest.raises(ValueError):v.setflags(write=True)
    with pytest.raises(AttributeError):o._locked=False

@pytest.mark.parametrize("encoding,top,dtype",[("INT8",127,np.int8),("INT16",32767,np.int16)])
def test_quantized_reconstructs_exact_decoded_oracle(example,encoding,top,dtype):
    def p(q):
        scale=.03;q["moment_code"]=np.rint(q["moment_code"]/scale*top).astype(dtype)
        q["moment_scale"]=np.array(scale,np.float64)
    o=read(example,write(example,mutate_packet=p,mutate_manifest=lambda r:r.update(encoding=encoding)))
    np.testing.assert_allclose(o.posed_vertices(1,**args(o)),oracle(example[0],o,1),atol=1e-15,rtol=0)

@pytest.mark.parametrize("bad,reason",[
    (lambda q:q["rigid_owner_graph_row"].__setitem__(1,2),"RIGID_NOT_EXACT_LEGACY_OWNER"),
    (lambda q:q["material_mode"].__setitem__(0,RIGID_NODE),"RIGID_OWNER_DOMAIN"),
    (lambda q:(q["material_mode"].__setitem__(0,RIGID_NODE),q["rigid_owner_graph_row"].__setitem__(0,2)),"RIGID_NOT_EXACT_LEGACY_OWNER"),
    (lambda q:q["material_mode"].__setitem__(1,0),"MATERIAL_MODE_HOLD"),
    (lambda q:q["anchor_slot"].__setitem__(0,1),"CSR_ADDRESS"),
    (lambda q:q["nonanchor_slot"].__setitem__(0,2),"CSR_ADDRESS"),
    (lambda q:q["nonanchor_slot"].__setitem__(1,0),"CSR_ADDRESS"),
    (lambda q:q["nonanchor_slot"].__setitem__(0,5),"CSR_ADDRESS"),
    (lambda q:q.update(nonanchor_slot=q["nonanchor_slot"][:-1]),"CSR_ADDRESS"),
    (lambda q:q["moment_code"].__setitem__((0,0),np.nan),"F64_DOMAIN"),
    (lambda q:q.update(moment_scale=np.array(2.,np.float64)),"F64_DOMAIN"),
    (lambda q:q.update(moment_code=q["moment_code"].astype(np.float32)),"MOMENT_ENCODING"),
    (lambda q:q.update(moment_scale=np.array(-1.,np.float64)),"MOMENT_ENCODING"),
    (lambda q:q.update(moment_code=np.full((4,3),1e308)),"ANCHOR_NONFINITE"),
])
def test_bad_packet_rejected(example,bad,reason):
    with pytest.raises(ValueError,match=reason):
        read(example,write(example,mutate_packet=bad))

def test_quantized_minimum_and_bad_manifest(example):
    def p(q):
        q["moment_code"]=np.full((4,3),-128,np.int8);q["moment_scale"]=np.array(.01,np.float64)
    with pytest.raises(ValueError,match="QUANTIZED_DOMAIN"):
        read(example,write(example,mutate_packet=p,mutate_manifest=lambda r:r.update(encoding="INT8")))
    for key in example[4]["actors"][example[0].source_actor_key]["binding"]:
        with pytest.raises(ValueError,match="SOURCE_BINDING"):
            read(example,write(example,mutate_manifest=lambda r:r["binding"].update({key:"0"*64})))
    with pytest.raises(ValueError,match="SOURCE_QUALIFICATION_RECEIPT"):
        read(example,write(example,mutate_manifest=lambda r:r.update(source_qualification_receipt_sha256="bad")))
    with pytest.raises(ValueError,match="PURPOSE_HOLD"):read(example,purpose="TRAIN")
    with pytest.raises(ValueError,match="CHECKSUM"):read(example,"0"*64)

def test_scope_frame_dispatch_and_direct_existing_owner(example,tmp_path):
    o=read(example);kw=args(o)
    with pytest.raises(ValueError,match="MOMENT_SCOPE"):
        o.posed_vertices(1,moment_scope_sha256="0"*64,pose_scope_sha256=kw["pose_scope_sha256"])
    with pytest.raises(ValueError,match="POSE_SCOPE"):
        o.posed_vertices(1,**dict(kw,pose_scope_sha256="0"*64))
    with pytest.raises(ValueError,match="POSE_INDEX"):o.posed_vertices(True,**kw)
    with pytest.raises(ValueError,match="FACE_CORNER_SCOPE"):
        o.surface_points(np.array([0]),np.array([[1.,0,0]]),pose_index=1,
                         face_corner_scope_sha256="0"*64,**kw)
    with pytest.raises(ValueError,match="REFERENCE_FRAME_OVERRIDE"):
        source_bind_pose_v1(mode=REF,moment=o,pose_index=1,frame="mars",**kw)
    q=direct_fixture.packet();(tmp_path/"direct").mkdir();d=direct_fixture.load(tmp_path/"direct",q)
    z=dict(mode=DIRECT,authored_direct=d,pose_index=2,frame="source",
           frame_scope_sha256=d.frame_scope_sha256("source"),
           pose_scope_sha256=d.source_binding.pose_scope_sha256)
    np.testing.assert_array_equal(source_bind_pose_v1(**z),d.posed_vertices(2))
    ids=np.array([0,1]);b=np.array([[.2,.3,.5],[1.,0,0]])
    np.testing.assert_array_equal(source_bind_surface_v1(ids,b,**z,
        face_corner_scope_sha256=d.source_binding.face_corner_scope_sha256),
        d.surface_points(ids,b,pose_index=2))
    with pytest.raises(ValueError,match="EXACTLY_ONE_AUTHORED_DIRECT_OWNER"):
        source_bind_pose_v1(**z,moment=o)
    with pytest.raises(ValueError,match="EXACTLY_ONE_REFERENCE_MOMENT_OWNER"):
        source_bind_pose_v1(mode=REF,moment=o,authored_direct=d,pose_index=1,**kw)
    with pytest.raises(ValueError,match="DIRECT_SCOPE_HOLD"):
        source_bind_pose_v1(**z,moment_scope_sha256=kw["moment_scope_sha256"])
    with pytest.raises(ValueError,match="DIRECT_SCOPE_HOLD"):
        source_bind_pose_v1(**dict(z,frame_scope_sha256=None))
    with pytest.raises(ValueError,match="REPLAY_MODE"):
        source_bind_pose_v1(mode="unknown",moment=o,pose_index=1,**kw)

def test_anchor_tie_native_identity_not_graph_order(example):
    s=example[0];q=example[3]
    # Same tied max mass at graph rows 0 and 1; native IDs 9 and 4.
    W=SourceWeights.from_w32(np.array([5,1,1,1]),np.array([0,1,2,3,4,1,2,3]),
        np.array([.3,.3,.2,.1,.1,1.,1.,1.],np.float32),vertex_count=4,joint_count=6)
    t=replace(s,W=W)
    a,n=source_bind_moment_addresses_v1(t,q["material_mode"],q["rigid_owner_graph_row"])
    assert a[0]==1 and 1 not in n

def test_unverified_constructor_rejected(example):
    with pytest.raises(ValueError,match="UNVERIFIED_CONSTRUCTION"):
        SourceBindMomentV1(None,None,None,None,None,None)
