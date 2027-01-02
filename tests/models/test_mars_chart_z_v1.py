from hashlib import sha256
from io import BytesIO
import numpy as np
import pytest
from models.rss_vnext.mars_chart_z_v1 import (
    validate_mars_chart_packet_v1,read_mars_chart_packet_v1,decode_mars_chart_components_v1)

L=dict(max_rows=20,max_links=20,max_components=5)

def packet():
    return dict(node_cell=np.array([0,1,0,1],np.int32),local_slot=np.array([0,0,1,1],np.int16),
                features=np.arange(128,dtype=np.float32).reshape(4,32),
                links26=np.array([[0,1],[2,3]],np.int32),dtype=np.array("torch.float32"))

def test_chart_packet_preserves_coincident_occurrences_and_canonical_components():
    p=packet();x=validate_mars_chart_packet_v1(p,**L)
    assert len(list(x.components()))==2 and len(np.unique(x.labels))==2
    perm=np.array([3,2,0,1]);inv=np.empty_like(perm);inv[perm]=np.arange(4)
    q={**p,"node_cell":p["node_cell"][perm],"local_slot":p["local_slot"][perm],
       "features":p["features"][perm],"links26":inv[p["links26"]].astype(np.int32)}
    y=validate_mars_chart_packet_v1(q,**L)
    assert np.array_equal(x.labels,y.labels[inv])
    for a,b in zip(x.components(),y.components()):
        assert np.array_equal(a.coords,b.coords) and np.array_equal(a.features,b.features)
    def decoder(c,z,dtype):
        assert dtype=="torch.float32" and c.shape==(2,4)
        return np.array([[0.,0.,0.],[0.,.1,0.],[.1,0.,0.]],np.float32),np.array([[0,1,2]],np.int64)
    m=decode_mars_chart_components_v1(x,decoder,max_vertices=6,max_faces=2)
    assert np.array_equal(m["faces"],[[0,1,2],[3,4,5]])
    assert np.array_equal(m["vertex_component"],[0,0,0,1,1,1])
    with pytest.raises(ValueError,match="REALIZATION_LIMIT"):
        decode_mars_chart_components_v1(x,decoder,max_vertices=5,max_faces=2)

def test_chart_packet_rejects_cross_chart_collision_and_bad_links():
    p=packet()
    for bad,reason in [
        ({**p,"links26":np.array([[0,1],[2,3],[1,2]],np.int32)},"COMPONENT_CELL_COLLISION"),
        ({**p,"links26":np.array([[0,2]],np.int32)},"LINK_LOCALITY"),
        ({**p,"links26":np.array([[0,1],[1,0]],np.int32)},"DUPLICATE_LINK"),
        ({**p,"links26":np.array([[0,4]],np.int32)},"LINK_RANGE"),
        ({**p,"local_slot":np.zeros(4,np.int16)},"DUPLICATE_OCCURRENCE")]:
        with pytest.raises(ValueError,match=reason):validate_mars_chart_packet_v1(bad,**L)

def test_chart_packet_hash_and_resource_gate():
    p=packet();buf=BytesIO();np.savez_compressed(buf,**p);raw=buf.getvalue()
    h=sha256(raw).hexdigest()
    assert len(read_mars_chart_packet_v1(raw,expected_sha256=h,**L).cell)==4
    with pytest.raises(ValueError,match="PIN"):
        read_mars_chart_packet_v1(raw,expected_sha256="0"*64,**L)
    with pytest.raises(ValueError,match="CELL"):
        read_mars_chart_packet_v1(raw,expected_sha256=h,**{**L,"max_rows":3})
