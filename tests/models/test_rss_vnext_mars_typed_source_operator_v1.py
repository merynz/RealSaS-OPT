"""Synthetic typed source contract tests, no private assets or hashes."""
import copy
import hashlib
import json

import numpy as np
import pytest

from models.rss_vnext.mars_source_core_v1 import SOURCE_PURPOSE, EvidenceState, _scope_digest
from models.rss_vnext.mars_typed_source_operator_v1 import (
    TYPED_SOURCE_SCHEMA, FRAME_WITNESS_SCHEMA, _BASE, _MORPH, _HOST,
    load_mars_typed_source_v1,
)
from models.rss_vnext.native_factory_source_use_v8 import read_mars_typed_factory_source_v1

SHA = "a" * 64
digest = lambda b: hashlib.sha256(b).hexdigest()


def direct(q, i):
    """Independent hand-authored 4-node graph; no host-reference inverses."""
    l = q["source_local_states"][i]
    w = [l[0]]
    for j in range(1, 4):
        w.append(w[-1] @ l[j])
    x = q["source_bind_xyz"].copy()
    if "morph_control_coefficients" in q:
        c = q["morph_control_coefficients"][i]
        for k, t in enumerate(q["morph_target_control"]):
            a, b = q["morph_basis_offsets"][k:k+2]
            x[q["morph_basis_vertex_rows"][a:b]] += c[t]*q["morph_basis_position"][a:b]
    y = []
    for k, op in enumerate(q["operator_kind"]):
        if op == 0:
            a, b = q["source_skin_indptr"][k:k+2]
            z = q["source_skin_raw_values"][a:b]
            y.append(sum(float(v/z.sum())*(w[q["source_skin_palette"][j]]@q["source_inverse_bind"][j]@np.r_[x[k],1])[:3]
                         for j,v in zip(q["source_skin_columns"][a:b],z)))
        else:
            y.append((w[q["rigid_source_node"][k]]@np.r_[x[k],1])[:3])
    return np.asarray(y)


def packet():
    n = p = 4; s = 4; f = 2
    q = dict(contract_version=np.array(3), policy=np.array("SOURCE_SUPERVISION_RESEARCH_ONLY_NO_IMAGE_INFERENCE"),
             morph_composition=np.array("SOURCE_BIND_PLUS_TYPED_MORPH_THEN_NATIVE_OPERATOR"), source_sha256=np.array(SHA),
             source_vertex_address=np.c_[np.full(n,3), np.zeros(n,int), np.arange(n)],
             source_face_address=np.c_[np.full(f,3), np.zeros(f,int), np.arange(f)],
             faces=np.array([[0,1,2],[0,2,3]]), face_material_source_id=np.array([-1,-1]),
             source_bind_xyz=np.array([[0.,0,0],[1.,0,0],[0.,1.,0],[0,0,0]]),
             reference_world_xyz=np.zeros((n,3)), reference_state_index=np.array(2),
             source_states=np.array([[-1.,0],[0,0],[0,.5],[0,1.]]),
             source_local_states=np.broadcast_to(np.eye(4),(s,p,4,4)).copy(),
             source_parent=np.array([-1,0,1,2]), source_topological_order=np.arange(p),
             source_skin_palette=np.array([1]), source_inverse_bind=np.eye(4)[None],
             source_skin_indptr=np.array([0,1,1,1,1]), source_skin_columns=np.array([0]), source_skin_raw_values=np.array([.75]),
             source_skin_slot_skin_id=np.array([7]),source_skin_slot_index=np.array([0]),source_vertex_skin_id=np.array([7,-1,-1,-1]),
             operator_kind=np.array([0,1,2,3],np.int8),rigid_source_node=np.array([-1,3,3,3]),
             rigid_host_node=np.array([-1,1,-1,-1]),scope_names=np.array(["host"]),face_scope=np.zeros(f,int),
             vertex_scope_membership=np.ones((n,1),bool),source_historical_transform=np.eye(4),
             source_role_candidate_names=np.array([str(j) for j in range(19)]),role_candidate_nodes=np.full(19,-1),
             role_candidate_known=np.zeros(19,bool),role_ancestry_conflict=np.zeros(19,bool),
             role_teacher_mask=np.zeros(19,bool),face_slr_candidate=np.full(f,-1),face_teacher_mask=np.zeros(f,bool),
             source_skin_teacher_mask=np.zeros(n,bool),teacher_admission=np.array(False),training_admission=np.array(False),
             production_admission=np.array(False),morph_control_addresses=np.array([[3,0],[3,1]]),
             morph_control_default=np.array([.2,.3]),morph_control_curve_ids=np.array([[0,1]]),
             morph_target_addresses=np.array([[3,0,0],[3,0,1]]),morph_target_control=np.array([0,1]),
             morph_target_position_accessor=np.array([0,1]),morph_target_normal_accessor=np.array([-1,2]),
             morph_basis_offsets=np.array([0,n,2*n]),morph_basis_vertex_rows=np.tile(np.arange(n),2),
             morph_basis_position=np.r_[np.tile([.1,0,0],(n,1)),np.tile([0,.2,0],(n,1))],
             morph_basis_normal=np.r_[np.zeros((n,3)),np.tile([0,0,.3],(n,1))],
             morph_curve_time_offsets=np.array([0,2,4]),morph_curve_value_offsets=np.array([0,2,4]),
             morph_curve_times=np.array([0.,1,0,1]),morph_curve_values=np.array([0.,1,1,2]),
             morph_curve_interpolation=np.array(["LINEAR","STEP"]),
             morph_control_coefficients=np.array([[.2,.3],[0.,1],[.5,1],[1,2]]),
             source_animated_local_nodes=np.array([1]),rigid_graph_host_node=np.array([-1,-1,-1,1]),
             rigid_graph_mesh_nodes=np.array([3]),rigid_graph_hosts=np.array([1]),
             rigid_graph_path_offsets=np.array([0,2]),rigid_graph_path_nodes=np.array([3,2]))
    q["source_local_states"][:,1,0,0]=[2,3,0,4] # finite singular selected reference
    q["source_local_states"][:,1,0,3]=[.1,.2,.3,.4]
    q["source_local_states"][:,2,1,3]=.17
    q["source_local_states"][:,3,0,3]=.25
    q["reference_world_xyz"]=direct(q,2)
    return q


def write(tmp,q,*,legacy=False,frame=None,mutate=None):
    p=tmp/"fixture.npz";np.savez_compressed(p,**q);b=p.read_bytes()
    ver=int(q.get("contract_version",1));rec=dict(version=ver,source_sha256=SHA,sha256=digest(b),bytes=len(b),file=p.name)
    if legacy:
        rec["legacy_single_skin_audit"]=True
    if frame is not None:
        source_scope = _scope_digest("MARS_TYPED_SOURCE_SCOPE_V1",actor="synthetic",packet=rec["sha256"],source=SHA)
        witness=dict(schema=FRAME_WITNESS_SCHEMA,source_scope_sha256=source_scope,
                     source_only=True,training_admission=False,production_admission=False,
                     state="VERIFIED_SOURCE_TO_MARS",matrix=frame.tolist())
        w=tmp/"frame.json";wb=json.dumps(witness).encode();w.write_bytes(wb)
        rec["mars_frame"]={**{k:witness[k]for k in ("state","source_scope_sha256","matrix")},
                           "evidence_file":w.name,"evidence_bytes":len(wb),"evidence_sha256":digest(wb)}
    m=dict(schema=TYPED_SOURCE_SCHEMA,source_only=True,teacher_admission=False,training_admission=False,
           production_admission=False,legal_control_claim=False,actors={"synthetic":rec})
    if mutate:
        mutate(m)
    b=json.dumps(m,sort_keys=True).encode();(tmp/"MANIFEST.json").write_bytes(b)
    return digest(b)


def load(tmp,q,**kw):
    pin=write(tmp,q,**kw)
    return read_mars_typed_factory_source_v1(tmp,"synthetic",source_manifest_sha256=pin,source_purpose=SOURCE_PURPOSE)


def test_all_tags_morph_corner_first_singular_reference(tmp_path):
    q=packet();d=load(tmp_path,q)
    assert d.mars_frame_status=="HOLD_NO_VERIFIED_SOURCE_TO_MARS"
    assert d.host_path_scope=="RETAINED_STATES_ONLY" and d.morph_applicable
    assert np.array_equal(d.skin_applicable,[True,False,False,False])
    assert d.attachment_evidence is EvidenceState.NO_SOURCE_SUPERVISION
    assert d.normal_direction_evidence is EvidenceState.NO_SOURCE_SUPERVISION
    assert q["source_bind_xyz"][0].tolist()==q["source_bind_xyz"][3].tolist()
    for i,y in d.iter_poses():
        np.testing.assert_allclose(y,direct(q,i),atol=1e-14,rtol=0)
        fs=np.array([0,1]);beta=np.array([[.1,.2,.7],[.2,.3,.5]])
        np.testing.assert_allclose(d.surface_points(fs,beta,pose_index=i),np.einsum("ni,nij->nj",beta,y[q["faces"][fs]]),atol=1e-14)
    # The nonzero morph coefficient changes *local* x before native affine.
    assert np.linalg.norm(d.posed_vertices(3)[2]-q["source_bind_xyz"][2])>.1
    assert np.linalg.det(d.world_at(2)[1,:3,:3])==0
    with pytest.raises(ValueError,match="MARS_FRAME_HOLD"):
        d.posed_vertices(0,frame="mars")
    with pytest.raises(ValueError,match="POSE_SCOPE"):
        d.posed_vertices(0,pose_scope_sha256="0"*64)
    with pytest.raises(ValueError,match="FACE_CORNER_SCOPE"):
        d.surface_points(np.array([0]),np.array([[1.,0,0]]),face_corner_scope_sha256="0"*64)
    with pytest.raises(ValueError,match="P1_QUERY_DOMAIN"):
        d.surface_points(np.array([0]),np.array([[.2,.3,.6]]))
    with pytest.raises(ValueError,match="POSE_INDEX"):
        d.posed_vertices(True)
    with pytest.raises(ValueError):
        d.source["faces"].setflags(write=True)
    with pytest.raises(AttributeError):
        d._binding=None


def test_cubic_and_two_independent_controls(tmp_path):
    q=packet()
    q["morph_curve_interpolation"]=np.array(["CUBICSPLINE","STEP"])
    # tangent-out at first=2, tangent-in at second=0, Hermite midpoint=.75
    q["morph_curve_values"]=np.array([0.,0,2,0,1,0,1,2])
    q["morph_curve_value_offsets"]=np.array([0,6,8]);q["morph_control_coefficients"][2,0]=.75
    q["reference_world_xyz"]=direct(q,2)
    d=load(tmp_path,q);np.testing.assert_allclose(d.posed_vertices(2),direct(q,2),atol=1e-14)


def test_no_skin_zero_morph_zero_supervision(tmp_path):
    q=packet()
    q["operator_kind"][:]=2;q["rigid_source_node"][:]=3;q["rigid_host_node"][:]=-1
    q["source_skin_palette"]=np.empty(0,int);q["source_inverse_bind"]=np.empty((0,4,4))
    q["source_skin_indptr"][:]=0;q["source_skin_columns"]=np.empty(0,int);q["source_skin_raw_values"]=np.empty(0)
    q["source_skin_slot_skin_id"]=np.empty(0,int);q["source_skin_slot_index"]=np.empty(0,int);q["source_vertex_skin_id"][:]=-1
    q["rigid_graph_host_node"][:]=-1
    for k in ("rigid_graph_mesh_nodes","rigid_graph_hosts","rigid_graph_path_nodes"):
        q[k]=np.empty(0,int)
    q["rigid_graph_path_offsets"]=np.array([0])
    for k in ("morph_control_addresses","morph_target_addresses","morph_basis_position","morph_basis_normal"):
        q[k]=q[k][:0]
    for k in ("morph_control_default","morph_target_control","morph_target_position_accessor","morph_target_normal_accessor",
              "morph_basis_vertex_rows","morph_curve_times","morph_curve_values","morph_curve_interpolation"):
        q[k]=q[k][:0]
    for k in ("morph_basis_offsets","morph_curve_time_offsets","morph_curve_value_offsets"):
        q[k]=np.array([0])
    q["morph_control_curve_ids"]=np.empty((1,0),int);q["morph_control_coefficients"]=np.empty((4,0))
    q["reference_world_xyz"]=direct(q,2)
    d=load(tmp_path,q);assert not d.skin_applicable.any() and not d.morph_applicable
    assert d.attachment_evidence is EvidenceState.NO_SOURCE_SUPERVISION
    np.testing.assert_allclose(d.posed_vertices(2),direct(q,2),atol=1e-14)


def test_legacy_only_with_explicit_single_skin_authority(tmp_path):
    q=packet();q["operator_kind"][3]=2
    q={k:q[k]for k in _BASE};q["reference_world_xyz"]=direct(q,2)
    with pytest.raises(ValueError,match="LEGACY_SINGLE_SKIN_AUTHORITY"):
        load(tmp_path,q)
    d=load(tmp_path,q,legacy=True)
    assert not d.morph_applicable and d.source["source_skin_slot_skin_id"].tolist()==[0]
    np.testing.assert_allclose(d.posed_vertices(2),direct(q,2),atol=1e-14)


@pytest.mark.parametrize("bad",[
    "duplicate_address","face_primitive","graph_cycle","graph_order","raw_node","wrong_host","dynamic_path",
    "animated_path","wrong_graph_path","fake_skin","empty_skin","wrong_skin_namespace","singular_bind",
    "morph_cross_primitive","wrong_curve","duplicate_state","admission","role_teacher","reference",
    "nonfinite","multi_skin","bad_shape"])
def test_negative_packet_controls(tmp_path,bad):
    q=packet()
    if bad=="duplicate_address":q["source_vertex_address"][1]=q["source_vertex_address"][0]
    elif bad=="face_primitive":q["source_face_address"][0,1]=1
    elif bad=="graph_cycle":q["source_parent"][1]=3
    elif bad=="graph_order":q["source_topological_order"][[0,1]]=q["source_topological_order"][[1,0]]
    elif bad=="raw_node":q["rigid_source_node"][2]=2
    elif bad=="wrong_host":q["rigid_host_node"][1]=2
    elif bad=="dynamic_path":q["source_local_states"][3,2,0,3]=.1
    elif bad=="animated_path":q["source_animated_local_nodes"]=np.array([1,2])
    elif bad=="wrong_graph_path":q["rigid_graph_path_nodes"]=np.array([2,3])
    elif bad=="fake_skin":q["source_skin_indptr"]=np.array([0,1,2,2,2]);q["source_skin_columns"]=np.array([0,0]);q["source_skin_raw_values"]=np.array([.75,.1])
    elif bad=="empty_skin":q["source_skin_indptr"][:]=0;q["source_skin_columns"]=np.empty(0,int);q["source_skin_raw_values"]=np.empty(0)
    elif bad=="wrong_skin_namespace":q["source_vertex_skin_id"][0]=0
    elif bad=="singular_bind":q["source_inverse_bind"][0,0,0]=0
    elif bad=="morph_cross_primitive":q["morph_target_addresses"][0,1]=1
    elif bad=="wrong_curve":q["morph_control_coefficients"][2,0]=.6
    elif bad=="duplicate_state":q["source_states"][1]=q["source_states"][2]
    elif bad=="admission":q["production_admission"]=np.array(True)
    elif bad=="role_teacher":q["role_teacher_mask"][1]=True
    elif bad=="reference":q["reference_world_xyz"][0,0]+=.1
    elif bad=="nonfinite":q["source_local_states"][0,0,0,0]=np.nan
    elif bad=="multi_skin":
        q["source_skin_palette"]=np.array([1,2]);q["source_inverse_bind"]=np.broadcast_to(np.eye(4),(2,4,4)).copy()
        q["source_skin_slot_skin_id"]=np.array([7,8]);q["source_skin_slot_index"]=np.array([0,0])
    elif bad=="bad_shape":q["source_bind_xyz"]=np.array(1.)
    with pytest.raises(ValueError):load(tmp_path,q)


def test_verified_frame_and_no_historical_coordinate_guess(tmp_path):
    q=packet();T=np.eye(4);T[:3,:3]*=.05
    d=load(tmp_path,q,frame=T)
    assert d.mars_frame_status=="VERIFIED_SOURCE_TO_MARS"
    np.testing.assert_allclose(d.posed_vertices(0,frame="mars"),direct(q,0)*.05)
    T[0,0]*=-1
    with pytest.raises(ValueError,match="MARS_FRAME_PROPER_SIMILARITY"):
        load(tmp_path,q,frame=T)
    T[0,0]*=-1
    with pytest.raises(ValueError,match="CHECKSUM_MISMATCH"):
        load(tmp_path,q,frame=T,mutate=lambda m:m["actors"]["synthetic"]["mars_frame"].update(evidence_sha256="0"*64))
    with pytest.raises(ValueError,match="MARS_FRAME_AUTHORITY"):
        load(tmp_path,q,frame=T,mutate=lambda m:m["actors"]["synthetic"]["mars_frame"].update(source_scope_sha256="0"*64))
    T=np.eye(4);T[:3,3]=10
    with pytest.raises(ValueError,match="MARS_REFERENCE_FRAME_DOMAIN"):
        load(tmp_path,q,frame=T)


def test_byte_hash_duplicate_fields_and_purpose(tmp_path):
    q=packet();pin=write(tmp_path,q)
    with pytest.raises(ValueError,match="PURPOSE_HOLD"):
        load_mars_typed_source_v1(tmp_path,"synthetic",source_manifest_sha256=pin,purpose="TRAIN")
    with pytest.raises(ValueError,match="CHECKSUM_MISMATCH"):
        load_mars_typed_source_v1(tmp_path,"synthetic",source_manifest_sha256="0"*64,purpose=SOURCE_PURPOSE)
    p=tmp_path/"fixture.npz";b=p.read_bytes();p.write_bytes(bytes([b[0]^1])+b[1:])
    with pytest.raises(ValueError,match="CHECKSUM_MISMATCH"):
        load_mars_typed_source_v1(tmp_path,"synthetic",source_manifest_sha256=pin,purpose=SOURCE_PURPOSE)
    q["unexpected"]=np.array(0)
    with pytest.raises(ValueError,match="NPZ_MEMBERS"):load(tmp_path,q)


def test_dormant_normal_basis_not_deleted(tmp_path):
    q=packet()
    # Both true source controls are dormant, but nonzero normal deltas remain.
    q["morph_control_default"][:]=0
    q["morph_curve_values"][:]=0
    q["morph_control_coefficients"][:]=0
    q["reference_world_xyz"]=direct(q,2)
    d=load(tmp_path,q)
    assert d.morph_applicable
    assert np.count_nonzero(d.source["morph_basis_normal"]) > 0
    assert d.normal_direction_evidence is EvidenceState.NO_SOURCE_SUPERVISION
    np.testing.assert_array_equal(d.source["morph_basis_normal"], q["morph_basis_normal"])
    np.testing.assert_allclose(d.posed_vertices(3), direct(q,3), atol=1e-14)


def test_raw_scope_stable_frame_scope_rebind_rejected(tmp_path):
    q=packet();T=np.eye(4);T[:3,:3]*=.05
    d=load(tmp_path,q,frame=T)
    first=d.frame_scope_sha256("mars")
    source=d.source_binding
    expected=d.posed_vertices(0,frame="mars",frame_scope_sha256=first)
    T[:3,3]=.01
    d2=load(tmp_path,q,frame=T)
    assert d2.source_binding.source_scope_sha256==source.source_scope_sha256
    assert d2.source_binding.face_corner_scope_sha256==source.face_corner_scope_sha256
    assert d2.source_binding.pose_scope_sha256==source.pose_scope_sha256
    second=d2.frame_scope_sha256("mars")
    assert second!=first and d2.source_binding.manifest_sha256!=source.manifest_sha256
    np.testing.assert_allclose(d2.posed_vertices(0,frame="mars",frame_scope_sha256=second),expected+.01)
    with pytest.raises(ValueError,match="FRAME_SCOPE"):
        d2.posed_vertices(0,frame="mars",frame_scope_sha256=first)
    with pytest.raises(ValueError,match="FRAME_SCOPE"):
        d2.surface_points(np.array([0]),np.array([[1.,0,0]]),frame="mars",frame_scope_sha256=first)
    assert d2.frame_scope_sha256("source") != d2.frame_scope_sha256("historical")
    with pytest.raises(ValueError,match="FRAME_SCOPE"):
        d2.posed_vertices(0,frame="historical",frame_scope_sha256=d2.frame_scope_sha256("source"))


def multi_packet():
    # Equal raw graph nodes and equal normalized W under two DIFFERENT source
    # skin namespaces, but distinct bind affines. No new private source.
    q=packet();n=6
    q.update(source_vertex_address=np.r_[np.c_[np.full(3,2),np.zeros(3,int),np.arange(3)],
                                          np.c_[np.full(3,3),np.zeros(3,int),np.arange(3)]],
             source_face_address=np.array([[2,0,0],[3,0,0]]),
             faces=np.array([[0,1,2],[3,4,5]]),source_bind_xyz=np.tile([[0.,0,0],[1,0,0],[0,1,0]],(2,1)),
             reference_state_index=np.array(0),source_states=np.array([[-1.,0],[0,1]]),
             source_local_states=np.broadcast_to(np.eye(4),(2,4,4,4)).copy(),
             source_parent=np.array([-1,0,0,0]),source_topological_order=np.arange(4),
             source_skin_palette=np.array([0,1,0,1]),source_skin_slot_skin_id=np.array([7,7,9,9]),
             source_skin_slot_index=np.array([0,1,0,1]),source_vertex_skin_id=np.repeat([7,9],3),
             source_inverse_bind=np.broadcast_to(np.eye(4),(4,4,4)).copy(),
             source_skin_indptr=np.arange(0,13,2),source_skin_columns=np.r_[np.tile([0,1],3),np.tile([2,3],3)],
             source_skin_raw_values=np.tile([2.,6.,1.,3.,.5,1.5],2),
             operator_kind=np.zeros(n,np.int8),rigid_source_node=np.full(n,-1),rigid_host_node=np.full(n,-1),
             vertex_scope_membership=np.ones((n,1),bool),source_skin_teacher_mask=np.zeros(n,bool),
             rigid_graph_host_node=np.full(n,-1),rigid_graph_mesh_nodes=np.empty(0,int),
             rigid_graph_hosts=np.empty(0,int),rigid_graph_path_offsets=np.array([0]),rigid_graph_path_nodes=np.empty(0,int),
             source_animated_local_nodes=np.array([0,1]))
    q['source_inverse_bind'][1,0,3]=-1
    q['source_inverse_bind'][2,0,3]=2
    q['source_inverse_bind'][3,1,1]=2
    q['source_local_states'][1,0,:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]
    q['source_local_states'][1,0,:3,3]=[1,2,0]
    q['source_local_states'][1,1,1,3]=1
    q['reference_world_xyz']=np.array([[-.75,0,0],[.25,0,0],[-.75,1,0],[.5,0,0],[1.5,0,0],[.5,1.75,0]])
    for k in ("morph_control_addresses","morph_target_addresses","morph_basis_position","morph_basis_normal",
              "morph_control_default","morph_target_control","morph_target_position_accessor",
              "morph_target_normal_accessor","morph_basis_vertex_rows","morph_curve_times","morph_curve_values",
              "morph_curve_interpolation"):
        q[k]=q[k][:0]
    for k in ("morph_basis_offsets","morph_curve_time_offsets","morph_curve_value_offsets"):
        q[k]=np.array([0])
    q["morph_control_curve_ids"]=np.empty((1,0),int)
    q["morph_control_coefficients"]=np.empty((2,0))
    return q


def multi_witness(tmp,q,pin,*,mutate=None,raw_bytes=None):
    from models.rss_vnext.mars_typed_source_operator_v1 import (
        MULTI_SKIN_WITNESS_SCHEMA,MULTI_SKIN_NORMALIZATION,MULTI_SKIN_WITNESS_ARRAYS,
        multi_skin_witness_array_sha256,multi_skin_witness_semantic_sha256)
    m=json.loads((tmp/"MANIFEST.json").read_text());rec=m["actors"]["synthetic"]
    si=q['source_skin_slot_skin_id'];u,c=np.unique(si,return_counts=True)
    w=dict(schema=MULTI_SKIN_WITNESS_SCHEMA,state="VERIFIED_SOURCE_NAMESPACE_AND_RAW_WEIGHT_POLICY",
           source_only=True,teacher_admission=False,training_admission=False,production_admission=False,
           legal_control_claim=False,source_sha256=SHA,source_manifest_sha256=pin,
           packet_sha256=rec['sha256'],source_scope_sha256=_scope_digest("MARS_TYPED_SOURCE_SCOPE_V1",
             actor="synthetic",packet=rec['sha256'],source=SHA),
           source_audit_sha256="b"*64,source_normalization_policy_receipt_sha256="c"*64,
           source_replay_evidence_sha256="d"*64,normalization=MULTI_SKIN_NORMALIZATION,
           mesh_node_skin_rows=[[2,7],[3,9]],skin_slot_counts=np.c_[u,c].tolist(),
           array_sha256={k:multi_skin_witness_array_sha256(q[k]) for k in MULTI_SKIN_WITNESS_ARRAYS},
           semantic_sha256=multi_skin_witness_semantic_sha256(q))
    if mutate:mutate(w)
    b=json.dumps(w,sort_keys=True).encode() if raw_bytes is None else raw_bytes
    f=tmp/"namespace.json";f.write_bytes(b)
    return dict(file=f.name,sha256=digest(b),bytes=len(b))


def multi_load(tmp,q,*,mutate=None):
    pin=write(tmp,q)
    w=multi_witness(tmp,q,pin,mutate=mutate)
    d=read_mars_typed_factory_source_v1(tmp,"synthetic",source_manifest_sha256=pin,
                             source_purpose=SOURCE_PURPOSE,multi_skin_witness=w)
    return d,w


def test_explicit_multiskin_independent_ibms_raw_slot_math_and_corner_query(tmp_path):
    q=multi_packet();pin=write(tmp_path,q);w=multi_witness(tmp_path,q,pin)
    with pytest.raises(ValueError,match="MULTI_SKIN_UNSUPPORTED"):
        read_mars_typed_factory_source_v1(tmp_path,"synthetic",source_manifest_sha256=pin,source_purpose=SOURCE_PURPOSE)
    d=read_mars_typed_factory_source_v1(tmp_path,"synthetic",source_manifest_sha256=pin,
                                      source_purpose=SOURCE_PURPOSE,multi_skin_witness=w)
    assert d.source_binding.multi_skin_witness_sha256==w["sha256"]
    assert d.source_binding.multi_skin_source_audit_sha256=="b"*64
    assert d.source_binding.multi_skin_normalization_policy_sha256=="c"*64
    assert d.source_binding.multi_skin_replay_evidence_sha256=="d"*64
    np.testing.assert_array_equal(d.posed_vertices(0),q["reference_world_xyz"])
    expected=np.array([[.25,1.25,0],[.25,2.25,0],[-.75,1.25,0],
                       [.25,2.5,0],[.25,3.5,0],[-1.5,2.5,0]])
    np.testing.assert_array_equal(d.posed_vertices(1),expected)
    np.testing.assert_allclose(d.surface_points(np.array([0,1]),np.tile([.2,.3,.5],(2,1)),pose_index=1),
                     [[-.25,1.55,0],[-.625,2.8,0]],atol=1e-15)
    assert np.max(np.linalg.norm(expected[:3]-expected[3:],axis=1))>1.4 # collapsing IBM by raw node is wrong
    for k in ("source_skin_raw_values","source_skin_columns","source_inverse_bind","source_skin_palette"):
        assert d.source[k].tobytes()==q[k].tobytes()
        with pytest.raises(ValueError):d.source[k].setflags(write=True)
    assert d.mars_frame_status=="HOLD_NO_VERIFIED_SOURCE_TO_MARS"
    with pytest.raises(ValueError,match="MARS_FRAME_HOLD"):d.posed_vertices(1,frame="mars")


def test_multiskin_flat_permutation_new_packet_same_semantic_digest(tmp_path):
    from models.rss_vnext.mars_typed_source_operator_v1 import multi_skin_witness_semantic_sha256
    q=multi_packet();a,w=multi_load(tmp_path,q)
    sem=multi_skin_witness_semantic_sha256(q)
    perm=np.array([1,2,0,3]);inv=np.argsort(perm)
    for k in ("source_skin_slot_skin_id","source_skin_slot_index","source_skin_palette","source_inverse_bind"):
        q[k]=q[k][perm]
    q["source_skin_columns"]=inv[q["source_skin_columns"]]
    assert multi_skin_witness_semantic_sha256(q)==sem
    b,_=multi_load(tmp_path,q)
    assert b.source_binding.source_scope_sha256!=a.source_binding.source_scope_sha256
    for pose in (0,1):
        np.testing.assert_array_equal(a.posed_vertices(pose),b.posed_vertices(pose))


def test_multiskin_unequal_palette_sizes_and_unused_slots(tmp_path):
    q=multi_packet()
    q["source_skin_palette"]=np.r_[q["source_skin_palette"],2]
    q["source_inverse_bind"]=np.concatenate([q["source_inverse_bind"],np.eye(4)[None]])
    q["source_skin_slot_skin_id"]=np.r_[q["source_skin_slot_skin_id"],7]
    q["source_skin_slot_index"]=np.r_[q["source_skin_slot_index"],2]
    d,_=multi_load(tmp_path,q)
    assert len(d.source["source_skin_palette"])==5 and 4 not in d.source["source_skin_columns"]
    np.testing.assert_array_equal(d.posed_vertices(0),q["reference_world_xyz"])


@pytest.mark.parametrize("bad",["missing_field","unknown_field","wrong_source","wrong_packet",
    "wrong_manifest","wrong_scope","wrong_policy","teacher","production","legal","source_only",
    "audit_pin","array_pin","semantic_pin","wrong_counts","bool_count","mesh_missing","mesh_reordered",
    "mesh_wrong_skin","bad_mesh_bool"])
def test_multiskin_witness_rejects_semantic_mutations(tmp_path,bad):
    q=multi_packet();pin=write(tmp_path,q)
    def mutate(w):
        if bad=="missing_field":w.pop("normalization")
        elif bad=="unknown_field":w["new"]=True
        elif bad=="wrong_source":w["source_sha256"]="e"*64
        elif bad=="wrong_packet":w["packet_sha256"]="e"*64
        elif bad=="wrong_manifest":w["source_manifest_sha256"]="e"*64
        elif bad=="wrong_scope":w["source_scope_sha256"]="e"*64
        elif bad=="wrong_policy":w["normalization"]="UNREVIEWED_RUNTIME"
        elif bad=="teacher":w["teacher_admission"]=True
        elif bad=="production":w["production_admission"]=True
        elif bad=="legal":w["legal_control_claim"]=True
        elif bad=="source_only":w["source_only"]=False
        elif bad=="audit_pin":w["source_normalization_policy_receipt_sha256"]="invalid"
        elif bad=="array_pin":w["array_sha256"]["source_skin_raw_values"]="e"*64
        elif bad=="semantic_pin":w["semantic_sha256"]["slot_semantic_sha256"]="e"*64
        elif bad=="wrong_counts":w["skin_slot_counts"][0][1]+=1
        elif bad=="bool_count":w["skin_slot_counts"][0][1]=True
        elif bad=="mesh_missing":w["mesh_node_skin_rows"].pop()
        elif bad=="mesh_reordered":w["mesh_node_skin_rows"].reverse()
        elif bad=="mesh_wrong_skin":w["mesh_node_skin_rows"][0][1]=9
        elif bad=="bad_mesh_bool":w["mesh_node_skin_rows"][0][0]=True
    w=multi_witness(tmp_path,q,pin,mutate=mutate)
    with pytest.raises(ValueError,match="MULTI_SKIN_WITNESS"):
        load_mars_typed_source_v1(tmp_path,"synthetic",source_manifest_sha256=pin,purpose=SOURCE_PURPOSE,multi_skin_witness=w)


@pytest.mark.parametrize("bad",["negative_skin","negative_slot","duplicate_slot","hole_slot",
    "duplicate_node","cross_skin","vs_bad","raw_weight_zero","raw_weight_negative",
    "raw_weight_nonfinite","duplicate_csr","singular_ibm","same_raw_node_two_skins"])
def test_multiskin_bad_packet_even_with_authentic_witness(tmp_path,bad):
    q=multi_packet()
    if bad=="negative_skin":q["source_skin_slot_skin_id"][0]=-1
    elif bad=="negative_slot":q["source_skin_slot_index"][0]=-1
    elif bad=="duplicate_slot":q["source_skin_slot_index"][1]=0
    elif bad=="hole_slot":q["source_skin_slot_index"][1]=2
    elif bad=="duplicate_node":q["source_skin_palette"][1]=0
    elif bad=="cross_skin":q["source_skin_columns"][0]=2
    elif bad=="vs_bad":q["source_vertex_skin_id"][0]=-1
    elif bad=="raw_weight_zero":q["source_skin_raw_values"][0]=0.
    elif bad=="raw_weight_negative":q["source_skin_raw_values"][0]=-1.
    elif bad=="raw_weight_nonfinite":q["source_skin_raw_values"][0]=np.nan
    elif bad=="duplicate_csr":q["source_skin_columns"][1]=0
    elif bad=="singular_ibm":q["source_inverse_bind"][0,0,0]=0.
    elif bad=="same_raw_node_two_skins":
        q["source_vertex_skin_id"][0]=9;q["source_skin_columns"][:2]=[2,3]
    pin=write(tmp_path,q);w=multi_witness(tmp_path,q,pin)
    with pytest.raises(ValueError):
        load_mars_typed_source_v1(tmp_path,"synthetic",source_manifest_sha256=pin,
                                  purpose=SOURCE_PURPOSE,multi_skin_witness=w)


def test_multiskin_witness_external_pin_and_json_no_auto_enable(tmp_path):
    q=multi_packet();pin=write(tmp_path,q,mutate=lambda m:m["actors"]["synthetic"].update(multi_skin_witness=True))
    w=multi_witness(tmp_path,q,pin)
    default=dict(source_manifest_sha256=pin,purpose=SOURCE_PURPOSE)
    with pytest.raises(ValueError,match="MULTI_SKIN_UNSUPPORTED"):
        load_mars_typed_source_v1(tmp_path,"synthetic",**default)
    for bad in (True,{},dict(w,sha256="0"*64),dict(w,bytes=w["bytes"]+1),
                dict(w,file="../namespace.json"),dict(w,file="missing.json")):
        with pytest.raises(ValueError):
            load_mars_typed_source_v1(tmp_path,"synthetic",**default,multi_skin_witness=bad)
    w=multi_witness(tmp_path,q,pin,raw_bytes=b'{"schema":"a","schema":"b"}')
    with pytest.raises(ValueError,match="DUPLICATE_KEY"):
        load_mars_typed_source_v1(tmp_path,"synthetic",**default,multi_skin_witness=w)
    w=multi_witness(tmp_path,q,pin,raw_bytes=b'{"a":NaN}')
    with pytest.raises(ValueError,match="NONINTEGER"):
        load_mars_typed_source_v1(tmp_path,"synthetic",**default,multi_skin_witness=w)
    # Same raw values but distinct packet byte address, stale witness rejected.
    oldw=multi_witness(tmp_path,q,pin)
    q["source_skin_raw_values"][0]*=2
    newpin=write(tmp_path,q)
    with pytest.raises(ValueError,match="MULTI_SKIN_WITNESS_SCOPE"):
        load_mars_typed_source_v1(tmp_path,"synthetic",source_manifest_sha256=newpin,purpose=SOURCE_PURPOSE,
                                  multi_skin_witness=oldw)


def test_multiskin_morph_before_slot_ibm_and_existing_scope_guards(tmp_path):
    q=multi_packet()
    q.update(morph_control_addresses=np.array([[3,0]]),morph_control_default=np.array([0.]),
             morph_control_curve_ids=np.array([[0]]),morph_target_addresses=np.array([[3,0,0]]),
             morph_target_control=np.array([0]),morph_target_position_accessor=np.array([0]),
             morph_target_normal_accessor=np.array([-1]),morph_basis_offsets=np.array([0,3]),
             morph_basis_vertex_rows=np.array([3,4,5]),morph_basis_position=np.tile([.2,0,0],(3,1)),
             morph_basis_normal=np.zeros((3,3)),morph_curve_time_offsets=np.array([0,2]),
             morph_curve_value_offsets=np.array([0,2]),morph_curve_times=np.array([0.,1.]),
             morph_curve_values=np.array([0.,1.]),morph_curve_interpolation=np.array(["LINEAR"]),
             morph_control_coefficients=np.array([[0.],[1.]]))
    d,_=multi_load(tmp_path,q)
    assert d.morph_applicable
    expected=np.array([[.25,1.25,0],[.25,2.25,0],[-.75,1.25,0],
                       [.25,2.7,0],[.25,3.7,0],[-1.5,2.7,0]])
    np.testing.assert_allclose(d.posed_vertices(1),expected,atol=1e-15,rtol=0)
    with pytest.raises(ValueError,match="FACE_CORNER_SCOPE"):
        d.surface_points(np.array([0]),np.array([[.2,.3,.5]]),face_corner_scope_sha256="0"*64)
    with pytest.raises(ValueError,match="POSE_SCOPE"):
        d.posed_vertices(1,pose_scope_sha256="0"*64)
    with pytest.raises(ValueError,match="FRAME_SCOPE"):
        d.posed_vertices(1,frame_scope_sha256="0"*64)


def test_multiskin_rigid_host_uses_shared_graph_world_not_any_skin_ibm(tmp_path):
    q=multi_packet()
    # A third source mesh is rigid, bound by a static verified ancestor path
    # to raw graph joint1, shared by both skins. It has NO skin weights.
    q["source_parent"]=np.r_[q["source_parent"],1];q["source_topological_order"]=np.arange(5)
    local=np.broadcast_to(np.eye(4),(2,5,4,4)).copy();local[:,:4]=q["source_local_states"]
    local[:,4,0,3]=.5;q["source_local_states"]=local
    q["source_vertex_address"]=np.r_[q["source_vertex_address"],np.c_[np.full(3,4),np.zeros(3,int),np.arange(3)]]
    q["source_face_address"]=np.r_[q["source_face_address"],[[4,0,0]]]
    q["source_bind_xyz"]=np.r_[q["source_bind_xyz"],[[0.,0,0],[1,0,0],[0,1,0]]]
    q["reference_world_xyz"]=np.r_[q["reference_world_xyz"],[[.5,0,0],[1.5,0,0],[.5,1,0]]]
    q["faces"]=np.r_[q["faces"],[[6,7,8]]];q["face_scope"]=np.zeros(3,int)
    q["face_material_source_id"]=np.full(3,-1);q["face_slr_candidate"]=np.full(3,-1)
    q["face_teacher_mask"]=np.zeros(3,bool);q["vertex_scope_membership"]=np.ones((9,1),bool)
    q["operator_kind"]=np.r_[q["operator_kind"],[1,1,1]]
    q["source_vertex_skin_id"]=np.r_[q["source_vertex_skin_id"],[-1,-1,-1]]
    q["rigid_source_node"]=np.r_[q["rigid_source_node"],[4,4,4]]
    q["rigid_host_node"]=np.r_[q["rigid_host_node"],[1,1,1]]
    q["rigid_graph_host_node"]=np.r_[q["rigid_graph_host_node"],[-1,-1,-1]]
    q["source_skin_indptr"]=np.r_[q["source_skin_indptr"],[12,12,12]]
    q["source_skin_teacher_mask"]=np.zeros(9,bool)
    def add_rigid(w):w["mesh_node_skin_rows"].append([4,-1])
    d,_=multi_load(tmp_path,q,mutate=add_rigid)
    np.testing.assert_array_equal(d.posed_vertices(0)[6:],q["reference_world_xyz"][6:])
    np.testing.assert_array_equal(d.posed_vertices(1)[6:],[[0,2.5,0],[0,3.5,0],[-1,2.5,0]])
    assert not d.skin_applicable[6:].any()
    q["source_local_states"][1,4,0,3]=.6
    pin=write(tmp_path,q);w=multi_witness(tmp_path,q,pin,mutate=add_rigid)
    with pytest.raises(ValueError,match="DYNAMIC_HOST_PATH"):
        load_mars_typed_source_v1(tmp_path,"synthetic",source_manifest_sha256=pin,purpose=SOURCE_PURPOSE,
                                  multi_skin_witness=w)


def test_multiskin_witness_not_applicable_legacy_or_single(tmp_path):
    q=packet();pin=write(tmp_path,q)
    # Existing single skin is still permitted WITHOUT a multi-skin witness.
    d=load_mars_typed_source_v1(tmp_path,"synthetic",source_manifest_sha256=pin,purpose=SOURCE_PURPOSE)
    assert d.source_binding.multi_skin_witness_sha256 is None
    with pytest.raises(ValueError,match="MULTI_SKIN_WITNESS_NOT_APPLICABLE"):
        load_mars_typed_source_v1(tmp_path,"synthetic",source_manifest_sha256=pin,purpose=SOURCE_PURPOSE,
                                  multi_skin_witness={"file":"none","sha256":"a"*64,"bytes":1})
    q=multi_packet();q={k:q[k] for k in _BASE+_MORPH};q["contract_version"]=np.array(2)
    pin=write(tmp_path,q)
    with pytest.raises(ValueError,match="MULTI_SKIN_WITNESS_VERSION"):
        load_mars_typed_source_v1(tmp_path,"synthetic",source_manifest_sha256=pin,purpose=SOURCE_PURPOSE,
                                  multi_skin_witness={"file":"none","sha256":"a"*64,"bytes":1})
