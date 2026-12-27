"""Independent synthetic tests for source-only semantic readback."""
from hashlib import sha256
import json
import numpy as np
import pytest
from models.rss_vnext.mars_source_core_v1 import SOURCE_PURPOSE, load_mars_source_core_v1
from models.rss_vnext.mars_semantic_source_v1 import (
    SCHEMA, PURPOSE, A19, MORPHOLOGY, SLR, PREDICATES, SemanticState as S,
    load_mars_semantic_source_v1,
)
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



def load_core(packet):
    c,w,a,cp,wp,_=packet
    return load_mars_source_core_v1(c,w,a,source_manifest_sha256=cp,
        weight_manifest_sha256=wp,purpose=SOURCE_PURPOSE)

@pytest.fixture
def semantic(tmp_path,packet):
    src=load_core(packet)
    root=tmp_path/"sigma";folder=root/src.source_actor_key;folder.mkdir(parents=True)
    b=src.source_binding
    m=dict(schema=SCHEMA,purpose=PURPOSE,source_only=True,
        source_manifest_sha256=src.source_manifest_sha256,
        weight_manifest_sha256=src.weight_manifest_sha256,
        admission=dict(training=False,teacher=False,production=False,image_inference=False),
        actors={src.source_actor_key:dict(binding={k:getattr(b,k) for k in (
        "source_scope_sha256","face_corner_scope_sha256","articulation_packet_sha256",
        "material_packet_sha256")},frame_evidence_sha256=None,fields={})})
    fields={
      "anchors":dict(role=[0,1,2,3,4],graph_row=[2,0,-1,-1,-1],
          source_node_id=[22,9,-1,-1,-1],state=[1,0,3,2,4]),
      "joint_morphology":dict(graph_row=[0,2],source_node_id=[9,22],
          value=[3,0],state=[0,1]),
      "slr_face_role":dict(face_row=[0,1],source_face_id=[40,37],
          ordered_corners=[[0,2,3],[1,3,2]],value=[0,2],state=[1,0]),
      "part_instance":dict(graph_row=[0,2],source_node_id=[9,22],
          value=[7,11],state=[0,1]),
      "joint_function":dict(graph_row=[2,2,5],source_node_id=[22,22,12],
          predicate=[0,1,2],state=[1,2,3])}
    for name,f in fields.items():
        np.savez(folder/(name+".npz"),**{k:np.asarray(v,dtype=np.int64)for k,v in f.items()})
        m["actors"][src.source_actor_key]["fields"][name]={
          "file":record(folder/(name+".npz")),"evidence_pins":["a"*64]}
    pin=save_json(root/"MANIFEST.json",m)
    return root,src,m,fields,pin

def read(s,**kw):
    root,src,m,fields,pin=s
    return load_mars_semantic_source_v1(root,src,evidence_manifest_sha256=pin,
        purpose=PURPOSE,**kw)

def repin(s,name=None,**updates):
    root,src,m,fields,_=s
    if name is not None:
        p=root/src.source_actor_key/(name+".npz")
        f=fields[name];f.update(updates)
        np.savez(p,**{k:np.asarray(v) for k,v in f.items()})
        m["actors"][src.source_actor_key]["fields"][name]["file"]=record(p)
    return root,src,m,fields,save_json(root/"MANIFEST.json",m)

def test_typed_query_and_same_xyz_occurrences(semantic):
    q=read(semantic)
    a=q.anchors.at(np.arange(6))
    assert a.value.tolist()==[2,0,-1,-1,-1,-1]
    assert a.state.tolist()==[1,0,3,2,4,0]
    assert a.verified_positive_mask.tolist()==[1,0,0,0,0,0]
    assert a.reviewed_candidate_mask.tolist()==[0,1,0,0,0,0]
    assert a.verified_negative_mask.tolist()==[0,0,0,1,0,0]
    assert q.joint_morphology.at(np.arange(3)).value.tolist()==[3,-1,0]
    assert q.slr_face_role.at([1,0,1]).value.tolist()==[2,0,2]
    assert q.slr_face_role.at([1]).reviewed_candidate_mask[0]
    assert q.part_instance.at([0,2]).verified_positive_mask.tolist()==[False,True]
    assert q.joint_function.at([2,2,5,1],[0,1,2,0]).value.tolist()==[1,0,-1,-1]
    assert q.joint_function.at([2],[1]).verified_negative_mask[0]
    assert q.source_only and not q.training_admission and not q.image_inference_allowed
    with pytest.raises(ValueError): q.slr_face_role.value.setflags(write=True)
    with pytest.raises(ValueError): a.value.setflags(write=True)

@pytest.mark.parametrize("name,updates,match",[
  ("anchors",dict(graph_row=[1,0,-1,-1,-1]),"A19_POINTER"),
  ("anchors",dict(role=[0,0,2,3,4]),"KEY_ORDER_OR_DUPLICATE"),
  ("anchors",dict(graph_row=[2,2,-1,-1,-1],source_node_id=[22,22,-1,-1,-1],state=[1,1,3,2,4]),"A19_POSITIVE_ALIAS"),
  ("anchors",dict(state=[2,0,3,2,4]),"VALUE_STATE"),
  ("anchors",dict(role=np.array(0)),"ROW_VECTOR"),
  ("joint_morphology",dict(value=[25,0]),"VALUE_DOMAIN"),
  ("joint_morphology",dict(state=[2,1]),"NEGATIVE_CATEGORICAL"),
  ("joint_morphology",dict(source_node_id=[4,22]),"GRAPH_POINTER"),
  ("joint_morphology",dict(value=[-1,0]),"EMPTY_RECORD"),
  ("slr_face_role",dict(ordered_corners=[[0,3,2],[1,3,2]]),"FACE_CORNER_BINDING"),
  ("slr_face_role",dict(source_face_id=[40,40]),"SOURCE_FACE_DUPLICATE"),
  ("slr_face_role",dict(value=[4,2]),"VALUE_DOMAIN"),
  ("part_instance",dict(graph_row=[2,0],source_node_id=[22,9]),"KEY_ORDER_OR_DUPLICATE"),
  ("joint_function",dict(predicate=[0,3,2]),"PREDICATE_ID"),
  ("joint_function",dict(state=[1,0,3]),"EMPTY_PREDICATE_RECORD"),
  ("joint_function",dict(predicate=[0,0,2]),"KEY_ORDER_OR_DUPLICATE"),
])
def test_typed_negative_packets(semantic,name,updates,match):
    with pytest.raises(ValueError,match=match):read(repin(semantic,name,**updates))

def test_absent_fields_no_source_supervision(semantic):
    root,src,m,fields,pin=semantic
    m["actors"][src.source_actor_key]["fields"]={}
    q=read(repin(semantic))
    assert np.all(q.anchors.at(np.arange(19)).state==S.NO_SOURCE_SUPERVISION)
    assert np.all(q.slr_face_role.at([0,1]).value==-1)
    assert not q.joint_function.at([0],[0]).verified_negative_mask[0]

def test_binding_pins_and_frame(semantic):
    root,src,m,fields,pin=semantic
    r=m["actors"][src.source_actor_key]
    r["frame_evidence_sha256"]="b"*64
    s=repin(semantic)
    with pytest.raises(ValueError,match="FRAME_PIN"):read(s)
    q=read(s,frame_evidence_sha256="b"*64)
    assert q.frame_evidence_sha256=="b"*64
    r["binding"]["face_corner_scope_sha256"]="c"*64
    with pytest.raises(ValueError,match="ADDRESS_SCOPE"):read(repin(semantic),frame_evidence_sha256="b"*64)

def test_manifest_and_payload_tampering(semantic):
    root,src,m,fields,pin=semantic
    p=root/src.source_actor_key/"anchors.npz";p.write_bytes(p.read_bytes()+b"tamper")
    with pytest.raises(ValueError,match="PACKET_SIZE"):read(semantic)
    m["admission"]["training"]=True
    with pytest.raises(ValueError,match="MANIFEST_BINDING"):read(repin(semantic))

def test_independent_review_pins_and_query_validation(semantic):
    q=read(semantic)
    for ids in [[-1],[6],[0.2]]:
        with pytest.raises(ValueError):q.joint_morphology.at(ids)
    root,src,m,fields,pin=semantic
    m["actors"][src.source_actor_key]["fields"]["anchors"]["evidence_pins"]=[]
    with pytest.raises(ValueError,match="REVIEW_PINS"):read(repin(semantic))

def test_manifest_scope_and_integer_boolean_guards(semantic):
    root,src,m,fields,pin=semantic
    with pytest.raises(ValueError,match="SOURCE_DOMAIN"):
        load_mars_semantic_source_v1(root,src,evidence_manifest_sha256=pin,purpose="IMAGE")
    m["admission"]["teacher"]=0
    with pytest.raises(ValueError,match="MANIFEST_BINDING"):read(repin(semantic))
    m["admission"]["teacher"]=False
    m["source_manifest_sha256"]="f"*64
    with pytest.raises(ValueError,match="MANIFEST_BINDING"):read(repin(semantic))

def test_unsigned_overflow_and_noninteger_query(semantic):
    with pytest.raises(ValueError,match="QUERY_ROW"):
        read(semantic).slr_face_role.at(np.array([2**64-1],np.uint64))
    with pytest.raises(ValueError,match="VALUE_DOMAIN"):
        read(repin(semantic,"part_instance",value=np.array([2**64-1,11],np.uint64)))

def test_unknown_field_rejected(semantic):
    root,src,m,fields,pin=semantic
    m["actors"][src.source_actor_key]["fields"]["attachment"]=m["actors"][src.source_actor_key]["fields"]["anchors"]
    with pytest.raises(ValueError,match="FIELD_NAMES"):read(repin(semantic))
