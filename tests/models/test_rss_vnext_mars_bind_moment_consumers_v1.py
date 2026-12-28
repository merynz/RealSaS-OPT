"""Synthetic corrected replay composition. No private source data."""
from dataclasses import replace
from hashlib import sha256
import numpy as np
import pytest
from test_rss_vnext_mars_source_core_v1 import packet
from test_rss_vnext_mars_authored_frame_evidence_v1 import authored
from test_rss_vnext_mars_source_bind_moment_v1 import example,read,write,args,oracle
from test_rss_vnext_mars_source_frame_v1 import similarity,view,witness
from test_rss_vnext_mars_typed_source_operator_v1 import packet as direct_packet,load as direct_load
from models.rss_vnext.mars_source_frame_v1 import SourceCoordinateViewV1,source_base_frame_scope_sha256_v1
from models.rss_vnext.mars_source_attachment_readout_v1 import SourceDirectedResponseWitnessV1
from models.rss_vnext.mars_source_core_v1 import _immutable_array

def pair(o):
    b=o.source_binding
    # Consumer unit test: a synthetic witness on loaded, pinned owner. Actual
    # evidence loader is separately exercised by source-gap regression tests.
    return SourceDirectedResponseWitnessV1(
        _immutable_array(np.array([[0,1]],np.int64)),
        _immutable_array(np.array([[[.25,.25,.5],[.4,.1,.5]]])),
        _immutable_array(np.array([[19,25]],np.int64)),_immutable_array(np.array([2])),
        _immutable_array(np.array([22])),("a"*64,),("sample",),(("surface",None),),
        _immutable_array(np.array([2])),"MEASURED",b.source_scope_sha256,
        b.face_corner_scope_sha256,b.pose_scope_sha256,"b"*64,"c"*64)

def addr(o):
    b=o.source_binding
    return dict(source_scope_sha256=b.source_scope_sha256,
                face_corner_scope_sha256=b.face_corner_scope_sha256,
                pose_scope_sha256=b.pose_scope_sha256)

def token(v): return dict(frame_scope_sha256=v.frame_scope_sha256)

def test_corrected_pose_and_corner_first_covariance(example):
    s=example[0];o=read(example);v=view(o,similarity());kw=args(o)
    old=v.similarity.points(s.posed_vertices(1))
    direct=oracle(s,o,1);y=v.posed_vertices(1,**token(v),**kw)
    np.testing.assert_allclose(y,v.similarity.points(direct),atol=1e-14,rtol=0)
    assert np.max(np.abs(y-old))>1e-4
    np.testing.assert_allclose(v.inverse_points(y,**token(v)),direct,atol=1e-14,rtol=0)
    p=pair(o);b=o.source_binding;fk=dict(face_corner_scope_sha256=b.face_corner_scope_sha256)
    f=p.face_rows.ravel();bar=p.barycentric.reshape(-1,3)
    expected=np.sum(y[s.faces[f]]*bar[...,None],axis=1)
    actual=v.surface_points(f,bar,pose_index=1,**token(v),**kw,**fk)
    np.testing.assert_allclose(actual,expected,atol=1e-14,rtol=0)
    raw=p.endpoints(o,1,**addr(o),moment_scope_sha256=b.moment_scope_sha256)
    transformed=p.endpoints(o,1,**addr(o),moment_scope_sha256=b.moment_scope_sha256,coordinate_view=v,**token(v))
    np.testing.assert_allclose(transformed,v.similarity.points(raw),atol=1e-14,rtol=0)
    np.testing.assert_allclose(transformed.reshape(-1,3),actual,atol=1e-14,rtol=0)
    assert not transformed.flags.writeable and not p.physical_constraint_claim
    assert o.pose_count==len(s.pose_ids)

def test_encoding_scope_and_legacy_token_refusals(example):
    s=example[0];o=read(example);H=similarity();v=view(o,H);legacy=view(s,H)
    def quant(q):
        q['moment_code']=np.rint(q['moment_code']/.03*32767).astype(np.int16)
        q['moment_scale']=np.array(.03,np.float64)
    other=read(example,write(example,mutate_packet=quant,mutate_manifest=lambda r:r.update(encoding='INT16')))
    vo=view(other,H)
    assert len({v.frame_scope_sha256,vo.frame_scope_sha256,legacy.frame_scope_sha256})==3
    assert len({v.base_frame_scope_sha256,vo.base_frame_scope_sha256,legacy.base_frame_scope_sha256})==3
    for src,old in ((o,s),(other,o)):
        data,pin=witness(old,H)
        with pytest.raises(ValueError,match='WITNESS_BINDING'):
            SourceCoordinateViewV1(src,witness_bytes=data,witness_sha256=pin)
    for bad in ('historical','mars','reference'):
        with pytest.raises(ValueError,match='MOMENT_SOURCE_FRAME'):
            source_base_frame_scope_sha256_v1(o,bad)
    with pytest.raises(ValueError,match='VIEW_FRAME_SCOPE'):
        v.posed_vertices(1,**token(vo),**args(o))
    with pytest.raises(ValueError,match='MOMENT_SCOPE'):
        v.posed_vertices(1,**token(v),**args(other))
    with pytest.raises(ValueError,match='MOMENT_SCOPE'):
        v.posed_vertices(1,**token(v),pose_scope_sha256=o.source_binding.pose_scope_sha256)
    with pytest.raises(ValueError,match='POSE_SCOPE'):
        v.posed_vertices(1,**token(v),moment_scope_sha256=o.source_binding.moment_scope_sha256)
    with pytest.raises(ValueError,match='UNEXPECTED_MOMENT_SCOPE'):
        legacy.posed_vertices(1,**token(legacy),**args(o))
    for method in ('material_vertices','joint_pivots','skin_affines','replay_local_deltas'):
        with pytest.raises(ValueError,match='CORE_REPLAY_GAUGE_REQUIRED'):
            getattr(v,method)(**token(v))
    with pytest.raises(ValueError,match='POSE_INDEX'):
        v.surface_points(np.array([0]),np.array([[1.,0,0]]),
            face_corner_scope_sha256=o.source_binding.face_corner_scope_sha256,**token(v),**args(o))
    with pytest.raises(ValueError,match='FACE_CORNER_SCOPE'):
        v.surface_points(np.array([0]),np.array([[1.,0,0]]),pose_index=1,
            **token(v),**args(o))

def test_endpoint_scope_empty_and_view_identity(example):
    s=example[0];o=read(example);v=view(o,similarity());legacy=view(s,similarity())
    p=pair(o);kw=addr(o);scope=o.source_binding.moment_scope_sha256
    for bad in [p,replace(p,face_rows=p.face_rows[:0],barycentric=p.barycentric[:0])]:
        with pytest.raises(ValueError,match='MOMENT_SCOPE'):
            bad.endpoints(o,1,**kw)
        with pytest.raises(ValueError,match='MOMENT_SCOPE'):
            bad.endpoints(o,1,**kw,moment_scope_sha256='0'*64)
        with pytest.raises(ValueError,match='COORDINATE_VIEW_SOURCE'):
            bad.endpoints(o,1,**kw,moment_scope_sha256=scope,coordinate_view=legacy,**token(legacy))
        with pytest.raises(ValueError,match='VIEW_FRAME_SCOPE'):
            bad.endpoints(o,1,**kw,moment_scope_sha256=scope,coordinate_view=v,**token(legacy))
        with pytest.raises(ValueError,match='COORDINATE_VIEW_REQUIRED'):
            bad.endpoints(o,1,**kw,moment_scope_sha256=scope,**token(v))
        with pytest.raises(ValueError,match='POSE_INDEX'):
            bad.endpoints(o,True,**kw,moment_scope_sha256=scope)
        for k in kw:
            with pytest.raises(ValueError,match='ADDRESS_SCOPE'):
                bad.endpoints(o,1,**dict(kw,**{k:'0'*64}),moment_scope_sha256=scope)
        with pytest.raises(ValueError,match='UNEXPECTED_MOMENT_SCOPE'):
            bad.endpoints(s,1,**kw,moment_scope_sha256=scope)
    empty=replace(p,face_rows=p.face_rows[:0],barycentric=p.barycentric[:0])
    y=empty.endpoints(o,1,**kw,moment_scope_sha256=scope,coordinate_view=v,**token(v))
    assert y.shape==(0,2,3) and not y.flags.writeable

def test_existing_direct_exact_source_and_historical_refuse_moment(tmp_path):
    d=direct_load(tmp_path,direct_packet());b=d.source_binding
    H=similarity()
    for base in ('source','historical'):
        v=view(d,H,base)
        old=d.posed_vertices(2,frame=base,frame_scope_sha256=d.frame_scope_sha256(base),
                             pose_scope_sha256=b.pose_scope_sha256)
        np.testing.assert_array_equal(v.posed_vertices(2,**token(v),pose_scope_sha256=b.pose_scope_sha256),
                                      v.similarity.points(old))
        with pytest.raises(ValueError,match='UNEXPECTED_MOMENT_SCOPE'):
            v.posed_vertices(2,**token(v),pose_scope_sha256=b.pose_scope_sha256,moment_scope_sha256='a'*64)
        with pytest.raises(ValueError,match='UNEXPECTED_MOMENT_SCOPE'):
            v.surface_points(np.array([0]),np.array([[1.,0,0]]),pose_index=2,
                **token(v),pose_scope_sha256=b.pose_scope_sha256,
                face_corner_scope_sha256=b.face_corner_scope_sha256,moment_scope_sha256='a'*64)
