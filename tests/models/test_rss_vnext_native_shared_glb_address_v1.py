import copy
import numpy as np
import pytest
from tools.truth_foundry.native_source_shared_rows_v1 import externalize_embedded_glb_buffer_v1 as externalize, EMBEDDED_BUFFER_URI
from tools.truth_foundry.native_source_address_v8 import tag_scene,ATTR

def test_embedded_buffer_exact_and_immutable():
    d={'buffers':[{'byteLength':5}], 'bufferViews':[{'buffer':0,'byteOffset':1,'byteLength':4}], 'images':[{'bufferView':0,'mimeType':'image/png'}]}
    out,b=externalize(d,[(0x004e4942,b'abcde\0\0\0')]);assert b==b'abcde' and out['buffers'][0]['uri']==EMBEDDED_BUFFER_URI and 'uri' not in d['buffers'][0]
    out['buffers'][0].pop('uri');assert out==d

def test_nonzero_padding_and_out_of_bounds():
    d={'buffers':[{'byteLength':5}], 'bufferViews':[{'buffer':0,'byteLength':6}]}
    with pytest.raises(ValueError,match='BUFFER_LENGTH'):externalize(d,[(0x004e4942,b'abcde\0\0x')])
    with pytest.raises(ValueError,match='VIEW_BOUNDS'):externalize(d,[(0x004e4942,b'abcde\0\0\0')])

def fixture():
    attrs={'POSITION':0,'NORMAL':1};p={'attributes':attrs.copy(),'indices':2,'material':0};q={'attributes':attrs.copy(),'indices':3,'material':1}
    d=dict(buffers=[{'byteLength':4,'uri':'data.bin'}],bufferViews=[],accessors=[{'count':4}],nodes=[{'mesh':0,'skin':0}],meshes=[{'primitives':[p,q]}])
    rows=[dict(node=0,mesh=0,primitive=i,skin=0,vertex_start=0,vertex_count=4,attributes=attrs.copy()) for i in range(2)]
    return d,rows

def test_tag_shared_accessors_exact_once():
    d,r=fixture();prior=copy.deepcopy(d);q,b=tag_scene(d,r,4,shared_accessor_rows=True)
    assert d==prior and len(b)==16 and np.frombuffer(b,'<f4').tolist()==[1,2,3,4]
    a=[p['attributes'][ATTR] for p in q['meshes'][0]['primitives']];assert a[0]==a[1]
    with pytest.raises(ValueError,match='OVERLAP'):tag_scene(d,r,4)

def test_conflicting_row_address_and_attribute_hold():
    d,r=fixture();r[1]['vertex_start']=1
    with pytest.raises(ValueError,match='SHARED_ROW_ADDRESS_DRIFT'):tag_scene(d,r,5,shared_accessor_rows=True)
    d,r=fixture();d['meshes'][0]['primitives'][1]['attributes']['NORMAL']=5;r[1]['attributes']['NORMAL']=5
    with pytest.raises(ValueError,match='CONFLICT_HOLD'):tag_scene(d,r,4,shared_accessor_rows=True)
