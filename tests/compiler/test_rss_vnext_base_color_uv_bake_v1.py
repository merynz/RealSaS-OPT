import numpy as np
import pytest
from compiler.rss_vnext.workers.rss_vnext_base_color_uv_bake_v1 import bake_page, chart_layout, archive

def parent():
    charts=np.array([[0,0,16,16],[16,0,16,16],[0,16,8,8]],np.int32)
    uv=np.array([[[ (x+2.5)/32,(y+2.5)/24],[(x+s-2.5)/32,(y+2.5)/24],[(x+2.5)/32,(y+s-2.5)/24]] for x,y,s,_ in charts],np.float32)
    return dict(face_chart_xywh_i32=charts,face_vertex_uv_f32=uv,texture_rgba_u8=np.full((2,24,32,4),137,np.uint8)),dict(atlas_size=[32,24],face_count=3,per_face_chart_gutter_px=2)

def test_exact_queries_and_legacy_unchanged():
    a,m=parent(); old={k:v.copy() for k,v in a.items()}; tri=np.array([[[0,0,0],[1,0,0],[0,1,0]],[[0,0,1],[1,0,1],[0,1,1]],[[0,0,-1],[1,0,-1],[0,1,-1]]],np.float32); seen=[]
    def q(x):
        assert x.dtype==np.float32 and len(x)<=13
        seen.append(x.copy()); return x*4
    rgb,mask=bake_page(a,m,tri,q,chunk=13)
    assert mask.sum()==166 and sum(map(len,seen))==166
    assert rgb.dtype==np.uint16 and not rgb[mask==0].any()
    assert rgb[2,2].tolist()==[32768]*3
    assert rgb[2,13,0]>64000 and rgb[2,18,2]>64000
    assert rgb[18,2,2]<1500
    for k in a: np.testing.assert_array_equal(a[k],old[k])
    assert archive(dict(rgb=rgb,mask=mask),m)==archive(dict(rgb=rgb,mask=mask),m)

def test_bad_chart():
    a,m=parent();a['face_chart_xywh_i32'][1,0]=0
    with pytest.raises(ValueError,match='OVERLAP'): chart_layout(a,m)

def test_bad_uv():
    a,m=parent();a['face_vertex_uv_f32'][0,0,0]+=.001
    with pytest.raises(ValueError,match='UV_DRIFT'): chart_layout(a,m)

def test_nonfinite_logits():
    a,m=parent(); tri=np.zeros((3,3,3),np.float32)
    with pytest.raises(ValueError,match='LOGITS_DOMAIN'): bake_page(a,m,tri,lambda x: np.full(x.shape,np.nan))

def test_bad_chunk_and_rest():
    a,m=parent(); tri=np.zeros((3,3,3),np.float32)
    with pytest.raises(ValueError,match='CHUNK'): bake_page(a,m,tri,lambda x:x,chunk=8193)
    with pytest.raises(ValueError,match='REST_DOMAIN'): bake_page(a,m,tri+2,lambda x:x)
