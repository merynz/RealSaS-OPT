"""Synthetic coordinate-view and camera contract, no private sources."""
from hashlib import sha256
import json

import numpy as np
import pytest

from models.rss_vnext.mars_source_core_v1 import SOURCE_PURPOSE, decode_local_motion
from models.rss_vnext.mars_source_frame_v1 import (
    FRAME_VIEW_SCHEMA, ProperSimilarityV1, SourceCoordinateViewV1,
    project_camera13_v1, reorder_camera13_v1,
    source_base_frame_scope_sha256_v1, transform_camera13_v1,
)
# Existing actual owner fixtures are synthetic and exercised through their
# original loaders. Do not construct unverified source dataclass mocks.
from test_rss_vnext_mars_source_core_v1 import packet, load as load_core
from test_rss_vnext_mars_typed_source_operator_v1 import packet as typed_packet, load as load_typed


def similarity(scale=2.3, translation=(.18,-.27,.14)):
    a=.53;b=-.87
    Qx=np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
    Qz=np.array([[np.cos(b),-np.sin(b),0],[np.sin(b),np.cos(b),0],[0,0,1]])
    H=np.eye(4);H[:3,:3]=scale*Qz@Qx;H[:3,3]=translation
    return H


def witness(src,H,base="source",name="review_gauge",**changes):
    d=dict(schema=FRAME_VIEW_SCHEMA,status="COORDINATE_VIEW_ONLY",
           source_scope_sha256=src.source_binding.source_scope_sha256,
           base_frame=base,base_frame_scope_sha256=source_base_frame_scope_sha256_v1(src,base),
           frame_name=name,matrix=H.tolist(),source_purpose=SOURCE_PURPOSE,
           canonical_frame_admission=False,teacher_admission=False,
           training_admission=False,production_admission=False)
    d.update(changes)
    data=json.dumps(d,sort_keys=True,allow_nan=False).encode()
    return data,sha256(data).hexdigest()


def view(src,H,base="source",**changes):
    b,p=witness(src,H,base,**changes)
    return SourceCoordinateViewV1(src,witness_bytes=b,witness_sha256=p)


def test_arbitrary_proper_similarity_covariance_and_immutability():
    H=similarity();a=ProperSimilarityV1(H)
    q=H[:3,:3]/2.3
    assert np.isclose(a.scale,2.3) and np.isclose(np.linalg.det(a.rotation),1)
    for x in [a.matrix,a.inverse_matrix,a.rotation,a.linear,a.inverse_linear]:
        assert not x.flags.writeable
        with pytest.raises(ValueError):x.setflags(write=True)
    H[:3,3]=9
    assert not np.array_equal(a.matrix,H)
    x=np.array([[1.,-1.3,.7],[0,0,0],[-.4,1.,.4]])
    y=a.points(x)
    np.testing.assert_allclose(a.inverse_points(y),x,atol=1e-14)
    d=x[1]-x[0];e=x[2]-x[0]
    normal=np.cross(d,e);unit=normal/np.linalg.norm(normal)
    n=np.cross(y[1]-y[0],y[2]-y[0])
    np.testing.assert_allclose(a.oriented_area_vectors(normal),n,atol=1e-14)
    np.testing.assert_allclose(a.unit_normals(unit),q@unit,atol=1e-14)
    np.testing.assert_allclose(a.vectors(d),y[1]-y[0],atol=1e-14)
    np.testing.assert_array_equal(a.oriented_area_vectors(np.zeros(3)),np.zeros(3))


@pytest.mark.parametrize("case",["reflection","shear","nonuniform","zero_scale","negative_uniform",
                                "tiny","huge","nonfinite","bad_hom","bad_hom_scale",
                                "inverse_too_large","translation_too_large","bad_shape","projective",
                                "complex","bool"])
def test_denied_nonproper_or_numerically_unbounded_gauges(case):
    h=np.eye(4)
    if case=="reflection":h[0,0]=-1
    elif case=="shear":h[0,1]=.01
    elif case=="nonuniform":h[1,1]=2
    elif case=="zero_scale":h[:3,:3]=0
    elif case=="negative_uniform":h[:3,:3]*=-1
    elif case=="tiny":h[:3,:3]*=1e-9
    elif case=="huge":h[:3,:3]*=1e9
    elif case=="nonfinite":h[2,0]=np.nan
    elif case=="bad_hom":h[3,0]=1e-20
    elif case=="bad_hom_scale":h[3,3]=1.000001
    elif case=="inverse_too_large":h[:3,:3]*=1e-7;h[0,3]=100
    elif case=="translation_too_large":h[0,3]=1e9
    elif case=="bad_shape":h=h[:3]
    elif case=="projective":h[3,2]=.2
    elif case=="complex":h=h.astype(complex)
    elif case=="bool":h=h.astype(bool)
    with pytest.raises(ValueError,match="MARS_SOURCE_FRAME"):ProperSimilarityV1(h)


def test_finite_singular_pose_and_local_gauge_need_linear_only():
    a=ProperSimilarityV1(similarity())
    p=np.array([[.2,.1,.3],[.08,-.7,.4],[-.5,.3,.1],[.2,.1,.3]])
    parent=np.array([1,-1,0,-1]) # forest, out-of-order row, coincident pivots
    d=np.broadcast_to(np.eye(4)[:3],(2,4,3,4)).copy()
    d[1,1,0,0]=0 # singular parent, retained local affine directly
    d[1,1,1,1]=1.7;d[1,0,0,1]=.25;d[1,2,1,3]=-.63;d[1,3,2,3]=.9
    T=decode_local_motion(d,p,parent)
    got=decode_local_motion(a.replay_local_deltas(d),a.points(p),parent)
    exp=a.skin_affines(T)
    np.testing.assert_allclose(got,exp,atol=1e-13,rtol=0)
    wrong=decode_local_motion(a.skin_affines(d),a.points(p),parent)
    assert np.max(np.abs(wrong-exp))>.01
    x=np.array([.3,.4,.5]);y=T[1,2,:,:3]@x+T[1,2,:,3]
    Tx=exp[1,2,:,:3]@a.points(x)+exp[1,2,:,3]
    np.testing.assert_allclose(Tx,a.points(y),atol=1e-13)


def test_affine_nonfinite_and_projective_results_fail_closed():
    a=ProperSimilarityV1(similarity(scale=2,translation=(0,0,0)))
    with pytest.raises(ValueError,match="NONFINITE_POINT_RESULT"):a.points([1e308,1e308,1e308])
    with pytest.raises(ValueError,match="NONFINITE_VECTOR_RESULT"):a.vectors([1e308,1e308,1e308])
    with pytest.raises(ValueError,match="NORMAL_NOT_UNIT"):a.unit_normals(np.zeros(3))
    h=np.eye(4);h[3,1]=.01
    with pytest.raises(ValueError,match="AFFINE_HOMOGENEOUS"):a.skin_affines(h)
    h=np.eye(4);h[0,0]=np.inf
    with pytest.raises(ValueError,match="AFFINE_DOMAIN"):a.replay_local_deltas(h)
    h=np.eye(4);h[:3,3]=1e308
    with pytest.raises(ValueError,match="NONFINITE_AFFINE_RESULT"):a.replay_local_deltas(h)


def cameras():
    # Orthographic cardinal arrangement with explicit row right/up/view;
    # camera direction points toward the scene, basis has determinant +1.
    c=[]
    for az in np.arange(8)*np.pi/4:
        pos=np.array([2*np.sin(az),0,2*np.cos(az)])
        right=np.array([-np.cos(az),0,np.sin(az)])
        up=np.array([0.,1.,0.]); forward=-pos/2
        c.append(np.r_[pos,right,up,forward,1.7])
    return np.asarray(c)


def test_camera13_uv_depth_and_explicit_reordering():
    a=ProperSimilarityV1(similarity())
    c=cameras()
    x=np.array([[.2,.6,-.32],[0,1.1,.5],[-.4,.23,.09]])
    cc=transform_camera13_v1(c,a)
    for i in range(len(c)):
        raw=project_camera13_v1(x,c[i])
        got=project_camera13_v1(a.points(x),cc[i])
        np.testing.assert_allclose(raw[:,:2],got[:,:2],atol=2e-14,rtol=0)
        np.testing.assert_allclose(raw[:,2]*a.scale,got[:,2],atol=2e-14,rtol=0)
    h=np.diag([-1.,1.,-1.,1.]);q=ProperSimilarityV1(h)
    ids=(np.arange(8)+4)%8
    np.testing.assert_allclose(reorder_camera13_v1(transform_camera13_v1(c,q),ids),c,atol=1e-14)
    for bad in ([0]*8,[-1]+list(range(1,8)),list(range(7))+[8],np.arange(8,dtype=float)):
        with pytest.raises(ValueError,match="CAMERA_REORDER_BIJECTION"):
            reorder_camera13_v1(c,bad)


@pytest.mark.parametrize("kind",["negative_extent","zero_extent","reflect_basis","nonunit",
                                 "nan","wrong_shape","nonorthogonal"])
def test_invalid_camera13(kind):
    c=cameras()[0]
    if kind=="negative_extent":c[12]=-1
    elif kind=="zero_extent":c[12]=0
    elif kind=="reflect_basis":c[3:6]*=-1
    elif kind=="nonunit":c[3:6]*=2
    elif kind=="nan":c[0]=np.nan
    elif kind=="wrong_shape":c=c[:-1]
    elif kind=="nonorthogonal":c[3:6]=c[6:9]
    with pytest.raises(ValueError,match="CAMERA13"):
        transform_camera13_v1(c,ProperSimilarityV1(similarity()))


def test_exact_owner_core_view_retains_raw_addresses_and_g_vectors(packet):
    src=load_core(packet);h=similarity();v=view(src,h);f=v.frame_scope_sha256
    assert v.source is src and v.source_binding is src.source_binding
    assert v.source_scope_sha256==src.source_binding.source_scope_sha256
    assert v.base_frame_scope_sha256!=v.source_scope_sha256 and f!=v.base_frame_scope_sha256
    before=[a.copy() for a in (src.M_packet.coordinates.cell,src.A_packet.coordinates.cell,
                              src.faces,src.parent,src.source_node_ids,src.G_coords,src.G_features,
                              src.G_address.effective_link,src.W.weight)]
    got=v.material_vertices(frame_scope_sha256=f);p=v.joint_pivots(frame_scope_sha256=f)
    assert np.array_equal(got[0],got[1]) # separate occurrence still, same point
    np.testing.assert_allclose(v.inverse_points(got,frame_scope_sha256=f),src.vertices,atol=1e-14)
    T=decode_local_motion(v.replay_local_deltas(frame_scope_sha256=f),p,src.parent)
    np.testing.assert_allclose(T,v.skin_affines(frame_scope_sha256=f),atol=1e-13)
    fs=np.array([0,1]);b=np.array([[.2,.3,.5],[.4,.3,.3]])
    for i in range(len(src.pose_ids)):
        y=v.posed_vertices(i,frame_scope_sha256=f,pose_scope_sha256=src.source_binding.pose_scope_sha256)
        np.testing.assert_allclose(y,src.W.deform(got,T[i]),atol=1e-13)
        z=v.surface_points(fs,b,pose_index=i,frame_scope_sha256=f,
                           face_corner_scope_sha256=src.source_binding.face_corner_scope_sha256)
        np.testing.assert_allclose(z,np.einsum("ni,nij->nj",b,y[src.faces[fs]]),atol=1e-13)
    after=(src.M_packet.coordinates.cell,src.A_packet.coordinates.cell,src.faces,src.parent,
           src.source_node_ids,src.G_coords,src.G_features,src.G_address.effective_link,src.W.weight)
    assert all(np.array_equal(x,y) for x,y in zip(before,after))
    assert v.source.G_features is src.G_features and v.source.G_address is src.G_address
    v2=view(src,similarity(1.8))
    with pytest.raises(ValueError,match="VIEW_FRAME_SCOPE"):v2.posed_vertices(1,frame_scope_sha256=f)
    with pytest.raises(ValueError,match="VIEW_FRAME_SCOPE"):
        v.surface_points(fs,b,frame_scope_sha256=v.base_frame_scope_sha256)
    with pytest.raises(ValueError,match="FACE_CORNER_SCOPE_BINDING"):
        v.surface_points(fs,b,frame_scope_sha256=f,face_corner_scope_sha256="0"*64)
    with pytest.raises(ValueError,match="CORE_SOURCE_FRAME"):
        source_base_frame_scope_sha256_v1(src,"historical")


@pytest.mark.parametrize("change",[{"source_scope_sha256":"0"*64},
                                   {"base_frame_scope_sha256":"0"*64},
                                   {"canonical_frame_admission":True},
                                   {"training_admission":True},
                                   {"production_admission":True},
                                   {"status":"VERIFIED_SOURCE_TO_MARS"},
                                   {"source_purpose":"TRAIN"},
                                   {"frame_name":"../wrong"},
                                   {"matrix":[[True,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
                                   {"extra":0}])
def test_witness_denials(packet,change):
    src=load_core(packet)
    b,p=witness(src,similarity(),**change)
    with pytest.raises(ValueError,match="MARS_SOURCE_FRAME"):
        SourceCoordinateViewV1(src,witness_bytes=b,witness_sha256=p)


def test_witness_digest_duplicate_nonfinite_and_immutable(packet):
    src=load_core(packet);b,p=witness(src,similarity())
    v=SourceCoordinateViewV1(src,witness_bytes=b,witness_sha256=p)
    with pytest.raises(ValueError,match="WITNESS_PIN"):
        SourceCoordinateViewV1(src,witness_bytes=b,witness_sha256="0"*64)
    bad=b[:-1]+b', "frame_name":"second"}'
    with pytest.raises(ValueError,match="WITNESS_DUPLICATE_KEY"):
        SourceCoordinateViewV1(src,witness_bytes=bad,witness_sha256=sha256(bad).hexdigest())
    bad=b[:-1]+b', "bad":1e309}'
    with pytest.raises(ValueError,match="WITNESS_NONFINITE"):
        SourceCoordinateViewV1(src,witness_bytes=bad,witness_sha256=sha256(bad).hexdigest())
    with pytest.raises((AttributeError,TypeError)):
        v.frame_scope_sha256="0"*64


def test_typed_raw_and_historical_frames_post_operator_no_control_rewrite(tmp_path):
    q=typed_packet()
    q["source_historical_transform"]=similarity(3.1)
    src=load_typed(tmp_path,q)
    v0=view(src,similarity());v1=view(src,similarity(),base="historical")
    assert v0.frame_scope_sha256!=v1.frame_scope_sha256
    assert v0.source_binding is v1.source_binding is src.source_binding
    raw=src.source["source_local_states"];ibm=src.source["source_inverse_bind"]
    for i in range(len(q["source_states"])):
        for v,frame in ((v0,"source"),(v1,"historical")):
            y=v.posed_vertices(i,frame_scope_sha256=v.frame_scope_sha256)
            np.testing.assert_allclose(y,v.similarity.points(src.posed_vertices(i,frame=frame)),atol=1e-13)
            z=v.surface_points(np.array([0]),np.array([[.2,.3,.5]]),pose_index=i,frame_scope_sha256=v.frame_scope_sha256)
            np.testing.assert_allclose(z,np.einsum("ni,nij->nj",[[.2,.3,.5]],y[q["faces"][[0]]]))
    assert src.source["source_local_states"] is raw and src.source["source_inverse_bind"] is ibm
    with pytest.raises(ValueError,match="CORE_REPLAY_GAUGE_REQUIRED"):
        v0.replay_local_deltas(frame_scope_sha256=v0.frame_scope_sha256)
    with pytest.raises(ValueError,match="VIEW_FRAME_SCOPE"):
        v1.posed_vertices(1,frame_scope_sha256=v0.frame_scope_sha256)
    with pytest.raises(ValueError,match="MARS_FRAME_HOLD"):
        source_base_frame_scope_sha256_v1(src,"mars")
