import numpy as np
from contextlib import contextmanager
@contextmanager
def fails(match=None):
    try: yield
    except ValueError as e:
        assert match is None or match in str(e), str(e)
    else: raise AssertionError("expected HOLD")
from models.rss_vnext import mars_factory_scope_v1 as s

def fixture():
    # Exact distinct native occurrence rows; 0/1 share a native node through
    # different slots. Geometry may coincide, but occurrence IDs must not.
    faces=np.array([[0,1,2],[3,4,5],[6,7,8]])
    addresses=np.array([[0,0,0],[1,0,0],[2,0,0]])
    return dict(faces=faces,source_vertex_address=np.array([[i//3,0,i%3]for i in range(9)]),
        source_face_address=addresses,source_skin_indptr=np.array([0,2,3,4,5,6,7,8,9,10]),
        source_skin_columns=np.array([0,1,0,1,2,2,2,3,3,3]),
        source_skin_raw_values=np.array([.6,.4,1,1,1,1,1,1,1,1]),
        source_skin_palette=np.array([1,1,2,3]),source_parent=np.array([-1,0,0,0]),
        source_topological_order=np.arange(4),rigid_source_node=np.full(9,-1),rigid_host_node=np.full(9,-1))
def test_scope_and_non_destructive_native_support():
    q=fixture();face=q["source_face_address"].copy();dom=np.arange(3);kind=np.array([s.HOST,s.PROP,s.OUTLINE])
    pin=s.policy_sha256("1"*64,"2"*64,face,dom,kind)
    p=s._partition(q,"1"*64,"2"*64,face,dom,kind,pin)
    assert p.physical_face_rows.tolist()==[0,1] and p.excluded_face_rows.tolist()==[2]
    assert p.domains[0].native_skin_direct.tolist()==[1] and p.domains[1].native_skin_direct.tolist()==[2]
    assert p.domains[0].native_ancestor_or_self.tolist()==[0,1] and p.domains[2].native_skin_direct.size==0
    assert q["source_skin_raw_values"][:2].tolist()==[.6,.4]
    assert not p.training_admission and not p.semantic_holder_admission
    with fails(match="FACE_ADDRESS"):
        s._partition(q,"1"*64,"2"*64,face[::-1],dom,kind,pin)
    with fails(match="POLICY_PIN"):
        s._partition(q,"1"*64,"2"*64,face,dom,np.array([s.HOST,s.AUXILIARY,s.OUTLINE]),pin)
    with fails():
        p.physical_face_rows[0]=9
def test_explicit_domain_frame_and_no_host_resize():
    v=np.array([[0.,0,0],[.2,0,0],[0,.2,0],[2.,0,0],[2.2,0,0],[2,.2,0]])
    f=np.array([[0,1,2],[3,4,5]])
    h=s._local_geometry(v,f,np.array([0]),preserve_frame=True)
    a=s._local_geometry(v,f,np.array([1]),preserve_frame=False)
    assert np.array_equal(h["xyz"],v[:3]) and h["host_to_local_scale"]==1.
    assert np.max(np.abs(a["xyz"]/a["host_to_local_scale"]+a["local_to_host_center"]-v[3:]))<1e-12
    with fails(match="HOST_FRAME_OUTSIDE_CUBE"):
        s._local_geometry(v,f,np.array([0,1]),preserve_frame=True)
def test_exact_g_never_nearest():
    x=np.array([[-.1,0,0],[0,0,0],[.49,0,0]],np.float64)
    c=np.array([[0,25,32,32],[0,32,32,32]])
    r=s.exact_material_g_cells_v1(x,x.astype(np.float32),c)
    assert r["material_index"].tolist()==[0,1,-1] and r["common_exact"].tolist()==[True,True,False]
    with fails(match="G_DUPLICATE_CELL"):
        s.exact_material_g_cells_v1(x,x.astype(np.float32),np.vstack([c,c[0]]))
def test_uniform_camera_gauge_and_reject_reflection():
    cam=np.r_[np.array([0.,0,2]),np.eye(3).ravel(),.7]
    Q=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    T=np.eye(4);T[:3,:3]=Q*.8;T[:3,3]=[.2,.1,.3]
    c=s.transport_orthographic_camera_v1(cam,T)
    v=np.array([[0.,.2,.1],[.1,.3,-.1]])
    old=(v-cam[:3])@cam[3:12].reshape(3,3).T/cam[12]
    new=(v@T[:3,:3].T+T[:3,3]-c[:3])@c[3:12].reshape(3,3).T/c[12]
    assert np.max(np.abs(old-new))<1e-12
    T[0,:3]*=-1
    with fails(match="CAMERA_SIMILARITY"):
        s.transport_orthographic_camera_v1(cam,T)

def test_host_witness_separate_from_whole_cube():
    T=np.eye(4);T[:3,3]=[.1,.2,.3]
    p=s.host_frame_sha256("1"*64,"2"*64,"3"*64,T)
    assert len(p)==64 and p!=s.host_frame_sha256("1"*64,"2"*64,"4"*64,T)
    T[0,0]=-1
    with fails(match="FRAME_PROPER_SIMILARITY"):
        s.host_frame_sha256("1"*64,"2"*64,"3"*64,T)

def test_verified_typed_source_end_to_end():
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from hashlib import sha256
    import json
    from models.rss_vnext.mars_source_core_v1 import SOURCE_PURPOSE
    from models.rss_vnext.mars_typed_source_operator_v1 import TYPED_SOURCE_SCHEMA, load_mars_typed_source_v1
    # Two real indexed triangles; a skinned host and rigid distant component.
    xyz=np.array([[0.,0,0],[.2,0,0],[0,.2,0],[2.,0,0],[2.2,0,0],[2,.2,0]])
    n=6; f=2; N=3
    q=dict(policy=np.array("SOURCE_SUPERVISION_RESEARCH_ONLY_NO_IMAGE_INFERENCE"),source_sha256=np.array("a"*64),
           source_vertex_address=np.c_[np.repeat([1,2],3),np.zeros(n,int),np.tile(np.arange(3),2)],
           source_face_address=np.array([[1,0,0],[2,0,0]]),faces=np.array([[0,1,2],[3,4,5]]),
           face_material_source_id=np.full(f,-1),source_bind_xyz=xyz,reference_world_xyz=xyz,
           reference_state_index=np.array(0),source_states=np.array([[-1.,0.]]),
           source_local_states=np.broadcast_to(np.eye(4),(1,N,4,4)).copy(),
           source_parent=np.array([-1,0,0]),source_topological_order=np.arange(N),
           source_skin_palette=np.array([0]),source_inverse_bind=np.eye(4)[None],
           source_skin_indptr=np.array([0,1,2,3,3,3,3]),source_skin_columns=np.zeros(3,int),
           source_skin_raw_values=np.ones(3),operator_kind=np.array([0,0,0,2,2,2]),
           rigid_source_node=np.array([-1,-1,-1,2,2,2]),rigid_host_node=np.full(n,-1),
           scope_names=np.array(["host","part"]),face_scope=np.array([0,1]),
           vertex_scope_membership=np.repeat(np.eye(2,dtype=bool),3,axis=0),
           source_historical_transform=np.eye(4),source_role_candidate_names=np.array([str(i)for i in range(19)]),
           role_candidate_nodes=np.full(19,-1),role_candidate_known=np.zeros(19,bool),
           role_ancestry_conflict=np.zeros(19,bool),role_teacher_mask=np.zeros(19,bool),
           face_slr_candidate=np.full(f,-1),face_teacher_mask=np.zeros(f,bool),source_skin_teacher_mask=np.zeros(n,bool),
           teacher_admission=np.array(False),training_admission=np.array(False),production_admission=np.array(False))
    with TemporaryDirectory()as tmp:
        p=Path(tmp); np.savez_compressed(p/"fixture.npz",**q)
        b=(p/"fixture.npz").read_bytes(); d=sha256(b).hexdigest()
        m=dict(schema=TYPED_SOURCE_SCHEMA,source_only=True,teacher_admission=False,training_admission=False,
               production_admission=False,legal_control_claim=False,
               actors={"synthetic":dict(version=1,source_sha256="a"*64,sha256=d,bytes=len(b),file="fixture.npz",legacy_single_skin_audit=True)})
        mb=json.dumps(m).encode();(p/"MANIFEST.json").write_bytes(mb)
        op=load_mars_typed_source_v1(p,"synthetic",source_manifest_sha256=sha256(mb).hexdigest(),purpose=SOURCE_PURPOSE)
        assert op.mars_frame_status=="HOLD_NO_VERIFIED_SOURCE_TO_MARS"
        bb=op.source_binding;face=q["source_face_address"];dom=np.array([0,1]);kind=np.array([s.HOST,s.PROP])
        pp=s.policy_sha256(bb.source_scope_sha256,bb.face_corner_scope_sha256,face,dom,kind)
        scope=s.partition_typed_source_v1(op,face_address=face,face_domain=dom,domain_kind=kind,expected_policy_sha256=pp)
        assert scope.domains[0].native_skin_direct.tolist()==[0]
        assert scope.domains[1].native_rigid_direct.tolist()==[2] and scope.domains[1].native_skin_direct.size==0
        M=np.eye(4);frame=op.frame_scope_sha256("source");fp=s.host_frame_sha256(bb.source_scope_sha256,frame,pp,M)
        cases=s.shape_inputs_v1(op,scope,source_frame_scope_sha256=frame,expected_policy_sha256=pp,
                               source_to_host_similarity=M,expected_host_frame_sha256=fp)
        assert set(cases)=={"host","1"} and np.array_equal(cases["host"]["xyz"],xyz[:3])
        a=cases["1"];assert np.max(abs(a["xyz"]/a["host_to_local_scale"]+a["local_to_host_center"]-xyz[3:]))<1e-12
        assert np.array_equal(op.posed_vertices(0),xyz)
        with fails(match="HOST_FRAME_PIN"):
            s.shape_inputs_v1(op,scope,source_frame_scope_sha256=frame,expected_policy_sha256=pp,
                              source_to_host_similarity=M,expected_host_frame_sha256="f"*64)
