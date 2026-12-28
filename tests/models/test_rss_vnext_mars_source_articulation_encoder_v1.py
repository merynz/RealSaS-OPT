"""Synthetic A source pivot chart tests, no fitted/private assets."""

import numpy as np
import pytest

from models.rss_vnext.mars_source_articulation_encoder_v1 import (
    encode_source_articulation_v1, select_source_articulation_precision_v1,
)


def arr(x):
    return np.array(x, np.float32)


def i(x):
    return np.array(x, np.int64)


def fixture():
    # Two roots, non-topological graph order, exact zero-length parent edge,
    # separate same-pivot rows, and an exterior source pivot.
    p = arr([[.001,0,0],[.00101,0,0],[.001,0,0],[-.75,0,.75],[.5,0,0]])
    parent = i([2,2,-1,-1,3])
    ids = i([30,7,9,1,99])
    roles = i([-1,5,1,-1,5])
    return p,parent,ids,roles


@pytest.mark.parametrize("bits",[8,10])
def test_graph_rows_coincident_classes_and_zero_edges(bits):
    p,parent,ids,roles=fixture()
    a=encode_source_articulation_v1(p,parent,ids,roles,bits=bits)
    z=a.npz_arrays()
    np.testing.assert_array_equal(z['parent'],parent)
    np.testing.assert_array_equal(z['source_node_ids'],ids)
    np.testing.assert_array_equal(z['role'],roles)
    assert z['parent'].dtype==np.int32 and z['source_node_ids'].dtype==np.int64
    assert z['role'].dtype==np.int8 and z['cell'].dtype==np.int16
    assert z['offset'].dtype==(np.uint8 if bits==8 else np.uint16)
    assert z['escape_row'].dtype==np.uint16 and z['escape_xyz'].dtype==np.float32
    assert z['bits'].dtype==np.int16 and int(z['bits'])==bits
    y=a.articulation.coordinates.decode()
    same=lambda x:(x[:,None]==x[None,:]).all(-1)
    np.testing.assert_array_equal(same(y),same(p))
    valid=parent>=0
    np.testing.assert_array_equal((y[valid]==y[parent[valid]]).all(1),
                                  (p[valid]==p[parent[valid]]).all(1))
    assert a.diagnostics.source_zero_length_edges==1
    assert a.diagnostics.exact_coincident_extra_nodes==1
    assert a.diagnostics.exterior_cell_nodes==2
    np.testing.assert_array_equal(z['cell'][3],[-16,32,80])
    np.testing.assert_array_equal(z['cell'][4],[64,32,32])


def test_whole_coordinate_class_restoration_false_pair_count():
    p,parent,ids,roles=fixture()
    a=encode_source_articulation_v1(p,parent,ids,roles,bits=8)
    np.testing.assert_array_equal(a.npz_arrays()['escape_row'],[0,1,2])
    np.testing.assert_array_equal(a.articulation.coordinates.decode()[:3],p[:3])
    assert a.diagnostics.initial_false_coincident_pairs==2
    assert a.diagnostics.initial_false_coincident_nodes==3
    assert a.diagnostics.escape_classes==2 and a.diagnostics.escape_rows==3


def test_permutation_changes_row_addresses_only():
    p,parent,ids,roles=fixture()
    a=encode_source_articulation_v1(p,parent,ids,roles)
    order=np.array([4,2,3,0,1]);inv=np.argsort(order)
    remapped=np.where(parent[order]>=0,inv[np.maximum(parent[order],0)],-1)
    b=encode_source_articulation_v1(p[order],remapped,ids[order],roles[order])
    np.testing.assert_array_equal(a.articulation.coordinates.decode(),b.articulation.coordinates.decode()[inv])
    np.testing.assert_array_equal(b.articulation.parent,remapped)
    np.testing.assert_array_equal(b.articulation.source_node_ids[inv],ids)
    np.testing.assert_array_equal(b.articulation.role_candidate[inv],roles)
    np.testing.assert_array_equal(a.npz_arrays()['cell'],b.npz_arrays()['cell'][inv])
    np.testing.assert_array_equal(a.npz_arrays()['offset'],b.npz_arrays()['offset'][inv])


def test_signed_extended_address_and_exact_boundary():
    tiny=np.nextafter(np.float32(0),np.float32(-1))
    p=arr([[-1000,1000,.5],[tiny,0,0],[0,0,0],[-.5,.5,-.5]])
    a=encode_source_articulation_v1(p,i([-1,0,0,0]),i([0,1,2,3]),i([-1,-1,-1,-1]))
    z=a.npz_arrays()
    assert z['cell'].dtype==np.int32
    np.testing.assert_array_equal(z['cell'],
        [[-63968,64032,64],[31,32,32],[32,32,32],[0,64,0]])
    np.testing.assert_array_equal(z['escape_row'],[1,2])
    np.testing.assert_array_equal(a.articulation.coordinates.decode(),p)


def test_extended_int32_domain_checked_before_cast():
    # Adjacent representable FP32 values on either side of largest allowable
    # positive signed cell; no int wrapping or clipping.
    valid=np.nextafter(np.float32(2**25),np.float32(0))
    a=encode_source_articulation_v1(arr([[valid,0,0]]),i([-1]),i([123]),i([-1]))
    assert a.npz_arrays()['cell'].dtype==np.int32
    with pytest.raises(ValueError,match='SIGNED_CELL_RANGE'):
        encode_source_articulation_v1(arr([[float(2**25),0,0]]),i([-1]),i([123]),i([-1]))


def test_immutable_source_metadata_and_nonaliased_inputs():
    p,parent,ids,roles=fixture()
    a=encode_source_articulation_v1(p,parent,ids,roles)
    z=a.npz_arrays()
    before=a.articulation.coordinates.decode().copy()
    for v in z.values():
        with pytest.raises(ValueError):v.setflags(write=True)
    p[:]=0;parents=parent.copy();parent[:]=-1;ids[:]=0;roles[:]=0
    np.testing.assert_array_equal(a.articulation.coordinates.decode(),before)
    np.testing.assert_array_equal(a.articulation.parent,parents)


def test_precision_selection_requires_explicit_external_mechanical_court():
    args=fixture(); calls=[]
    def court(a):
        calls.append(a.bits)
        return a.bits==10
    selected=select_source_articulation_precision_v1(*args,qualify=court)
    assert selected.bits==10 and calls==[8,10]
    calls.clear()
    def pass8(a):calls.append(a.bits);return True
    assert select_source_articulation_precision_v1(*args,qualify=pass8).bits==8
    assert calls==[8]
    with pytest.raises(ValueError,match='MECHANICAL_COURT_HOLD'):
        select_source_articulation_precision_v1(*args,qualify=lambda a:False)
    with pytest.raises(ValueError,match='MECHANICAL_COURT_RESULT'):
        select_source_articulation_precision_v1(*args,qualify=lambda a:np.bool_(True))
    with pytest.raises(ValueError,match='MECHANICAL_COURT_REQUIRED'):
        select_source_articulation_precision_v1(*args,qualify=None)


@pytest.mark.parametrize("bad",[
    np.empty((0,3),np.float32), np.zeros((2,3),np.float64),
    np.zeros((2,3),np.float16), np.zeros((2,2),np.float32),
    arr([[np.nan,0,0]]),arr([[np.inf,0,0]]),arr([[np.finfo(np.float32).max,0,0]]),
])
def test_bad_pivots_rejected(bad):
    n=len(bad)
    with pytest.raises(ValueError,match='(PIVOT|SIGNED_CELL)'):
        encode_source_articulation_v1(bad,np.full(n,-1,np.int32),np.arange(n),np.full(n,-1,np.int8))


@pytest.mark.parametrize("bad",[
    i([-1,-2,0]),i([-1,3,0]),i([0,1,2]),i([-1,2,1]),i([-1,0,2]),
    np.array([-1.,0.,0.]), np.array([True,False,False]),
    np.array([0,0,2**64-1],np.uint64),i([-1,0]),
])
def test_bad_graphs_rejected(bad):
    with pytest.raises(ValueError,match='(PARENT|GRAPH)'):
        encode_source_articulation_v1(arr([[0,0,0],[.01,0,0],[.03,0,0]]),bad,i([0,1,2]),i([-1,-1,-1]))


@pytest.mark.parametrize("bad",[
    i([0,0,1]),i([-1,0,1]),np.array([0,1,2**63],np.uint64),
    np.array([0.,1.,2.]),np.array([True,False,True]),i([0,1]),
])
def test_bad_native_node_ids_rejected(bad):
    with pytest.raises(ValueError,match='SOURCE_NODE_ID_DOMAIN'):
        encode_source_articulation_v1(arr([[0,0,0],[.01,0,0],[.03,0,0]]),i([-1,0,0]),bad,i([-1,-1,-1]))


@pytest.mark.parametrize("bad",[
    i([-2,0,1]),i([0,19,1]),np.array([0,1,2**64-1],np.uint64),
    np.array([0.,1.,2.]),np.array([True,False,True]),i([0,1]),
])
def test_bad_role_candidates_rejected(bad):
    with pytest.raises(ValueError,match='ROLE_CANDIDATE_DOMAIN'):
        encode_source_articulation_v1(arr([[0,0,0],[.01,0,0],[.03,0,0]]),i([-1,0,0]),i([0,1,2]),bad)


@pytest.mark.parametrize("bits",[True,7,9,8.,np.int64(8)])
def test_bad_bits_rejected(bits):
    with pytest.raises(ValueError,match='OFFSET_BITS'):
        encode_source_articulation_v1(*fixture(),bits=bits)


@pytest.mark.parametrize("bits",[8,10])
def test_explicit_escape_preserves_default_and_whole_source_class(bits):
    x=arr([[.001,0,0],[.00100001,0,0],[.031237,0,0],[.031237,0,0],
           [-.75,0,.5],[.5,0,0]])
    p=i([-1,0,0,2,3,4]);ids=i([9,7,3,5,2,1]);role=i([-1,0,1,-1,-1,-1])
    default=encode_source_articulation_v1(x,p,ids,role,bits=bits)
    empty=encode_source_articulation_v1(x,p,ids,role,bits=bits,required_escape_rows=np.array([],np.uint64))
    assert default.diagnostics==empty.diagnostics
    for name,v in default.npz_arrays().items():
        assert v.dtype==empty.npz_arrays()[name].dtype
        assert v.tobytes()==empty.npz_arrays()[name].tobytes()
    assert set(default.npz_arrays()['escape_row'])=={0,1}
    extra=encode_source_articulation_v1(x,p,ids,role,bits=bits,required_escape_rows=i([5,3]))
    rev=encode_source_articulation_v1(x,p,ids,role,bits=bits,required_escape_rows=i([3,5]))
    assert extra.diagnostics==rev.diagnostics
    for name,v in extra.npz_arrays().items():
        assert v.tobytes()==rev.npz_arrays()[name].tobytes()
    for name in ('cell','offset','parent','role','source_node_ids','bits'):
        assert extra.npz_arrays()[name].tobytes()==default.npz_arrays()[name].tobytes()
    np.testing.assert_array_equal(extra.npz_arrays()['escape_row'],[0,1,2,3,5])
    np.testing.assert_array_equal(extra.npz_arrays()['escape_xyz'],x[[0,1,2,3,5]])
    assert extra.diagnostics.source_zero_length_edges==1
    assert extra.diagnostics.initial_false_coincident_pairs==default.diagnostics.initial_false_coincident_pairs
    assert extra.diagnostics.exterior_cell_nodes==2
    y=extra.articulation.coordinates.decode()
    np.testing.assert_array_equal((x[:,None]==x[None,:]).all(-1),(y[:,None]==y[None,:]).all(-1))


@pytest.mark.parametrize("bad",[
    1,[1],np.array(1),np.array([1.]),np.array([True]),np.array([1],object),
    i([-1]),i([5]),i([1,1]),np.array([2**64-1],np.uint64),i([[1]]),
    np.empty(0,np.float32),
])
def test_invalid_explicit_escape_rows(bad):
    with pytest.raises(ValueError,match="REQUIRED_ESCAPE_ROWS"):
        encode_source_articulation_v1(*fixture(),required_escape_rows=bad)


def test_explicit_selector_keeps_external_court_and_snapshots_request():
    args=fixture();request=i([4]);calls=[]
    def court(a):
        assert 4 in a.npz_arrays()['escape_row']
        calls.append(a.bits)
        request[0]=3  # callback must not change the second bit-depth request
        return a.bits==10
    a=select_source_articulation_precision_v1(*args,qualify=court,required_escape_rows=request)
    assert calls==[8,10] and 4 in a.npz_arrays()['escape_row'] and 3 not in a.npz_arrays()['escape_row']
    with pytest.raises(ValueError,match='MECHANICAL_COURT_HOLD'):
        select_source_articulation_precision_v1(*args,qualify=lambda a:False,required_escape_rows=i([4]))
