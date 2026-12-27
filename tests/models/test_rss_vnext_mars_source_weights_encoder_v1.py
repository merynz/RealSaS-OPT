"""Synthetic exact source W32 authority encoder tests; no private assets."""
import numpy as np
import pytest

from models.rss_vnext.mars_source_encoder_v1 import encode_material_occurrences_v1
from models.rss_vnext.mars_source_articulation_encoder_v1 import encode_source_articulation_v1
from models.rss_vnext.mars_source_weights_encoder_v1 import encode_source_weights_w32_v1


def i(x): return np.array(x,dtype=np.int64)
def w(x): return np.array(x,dtype=np.float32)


def scopes(N=3,J=6):
    M=encode_material_occurrences_v1(np.zeros((N,3),np.float32),
                                    np.empty((0,3),np.int64)).material
    A=encode_source_articulation_v1(np.zeros((J,3),np.float32),
            np.full(J,-1,np.int32),100+np.arange(J,dtype=np.int64),
            np.full(J,-1,np.int8)).articulation
    return M,A


def fixture():
    M,A=scopes()
    palette=i([103,100,105,101,104,102]) # distinct raw node IDs, not A row order
    ptr=i([0,5,6,8]);col=i([5,2,0,1,3,4,2,1])
    val=w([.1,.2,.3,.15,.25,1.,.75,.25])
    return ptr,col,val,dict(source_palette_node_ids=palette,material=M,
                            articulation=A,skin_supported=np.ones(3,dtype=bool))


def test_exact_node_palette_join_sorted_positive_support_no_k4():
    ptr,col,val,kw=fixture()
    q=encode_source_weights_w32_v1(ptr,col,val,**kw)
    z=q.npz_arrays()
    np.testing.assert_array_equal(z['count'],[5,1,2])
    np.testing.assert_array_equal(z['joint'],[0,1,2,3,5,4,0,5])
    expected=w([.15,.25,.1,.3,.2,1.,.25,.75])
    np.testing.assert_allclose(z['weight'],expected,atol=1e-8)
    assert z['count'].dtype==np.uint8 and z['joint'].dtype==np.uint16
    assert z['weight'].dtype==np.float32
    assert q.diagnostics.maximum_row_support==5
    np.testing.assert_array_equal(q.source_weights.raw_weight,z['weight'])
    np.testing.assert_allclose(q.source_weights.dense().sum(1),1.,atol=1e-15)
    np.testing.assert_array_equal(np.diff(q.source_weights.ptr),z['count'])


def test_coincident_material_occurrences_keep_distinct_source_weights():
    ptr,col,val,kw=fixture()
    q=encode_source_weights_w32_v1(ptr,col,val,**kw)
    assert np.array_equal(kw['material'].coordinates.decode()[0],
                          kw['material'].coordinates.decode()[1])
    assert not np.array_equal(q.source_weights.dense()[0],
                              q.source_weights.dense()[1])


def test_graph_permutation_remaps_raw_ids_not_material_rows():
    ptr,col,val,kw=fixture()
    a=encode_source_weights_w32_v1(ptr,col,val,**kw).source_weights.dense()
    nodes=kw['articulation'].source_node_ids
    perm=i([5,1,0,4,2,3])
    A=encode_source_articulation_v1(np.zeros((6,3),np.float32),
             np.full(6,-1,np.int32),nodes[perm],np.full(6,-1,np.int8)).articulation
    kw['articulation']=A
    b=encode_source_weights_w32_v1(ptr,col,val,**kw).source_weights.dense()
    np.testing.assert_array_equal(a,b[:,np.argsort(perm)])


def test_more_than_255_legitimate_positive_influences_use_u16_count():
    M,A=scopes(N=1,J=300)
    palette=A.source_node_ids[::-1]
    q=encode_source_weights_w32_v1(i([0,300]),np.arange(300,dtype=np.int64),
             np.full(300,1/300,np.float32),source_palette_node_ids=palette,
             material=M,articulation=A,skin_supported=np.ones(1,bool))
    assert q.count.dtype==np.uint16 and int(q.count[0])==300
    np.testing.assert_array_equal(q.joint,np.arange(300))
    assert np.all(q.weight>0.)
    np.testing.assert_allclose(q.source_weights.dense().sum(),1.,atol=1e-14)


def test_positive_subnormal_influence_preserved():
    M,A=scopes(N=1,J=2)
    q=encode_source_weights_w32_v1(i([0,2]),i([0,1]),
        w([np.nextafter(np.float32(0.),np.float32(1.)),1.]),
        source_palette_node_ids=A.source_node_ids,material=M,articulation=A,
        skin_supported=np.ones(1,bool))
    assert q.count[0]==2 and q.weight[0]>0


def test_immutable_wire_packet_no_mutable_source_alias():
    ptr,col,val,kw=fixture()
    q=encode_source_weights_w32_v1(ptr,col,val,**kw)
    expected=q.source_weights.dense().copy()
    for a in q.npz_arrays().values():
        with pytest.raises(ValueError):a.setflags(write=True)
    ptr[:]=0;col[:]=0;val[:]=0;kw['source_palette_node_ids'][:]=0
    np.testing.assert_array_equal(q.source_weights.dense(),expected)


def test_sort_block_size_does_not_change_output(monkeypatch):
    import models.rss_vnext.mars_source_weights_encoder_v1 as mod
    ptr,col,val,kw=fixture()
    a=encode_source_weights_w32_v1(ptr,col,val,**kw)
    monkeypatch.setattr(mod,'_MAX_SORT_BLOCK_NNZ',2) # a row itself is longer than target
    b=encode_source_weights_w32_v1(ptr,col,val,**kw)
    for k,v in a.npz_arrays().items():np.testing.assert_array_equal(v,b.npz_arrays()[k])
    assert a.diagnostics==b.diagnostics


def test_source_skin_absence_not_repaired_to_fake_simplex():
    ptr,col,val,kw=fixture()
    kw['skin_supported'][1]=False
    with pytest.raises(ValueError,match='UNSKINNED_SCOPE_HOLD'):
        encode_source_weights_w32_v1(ptr,col,val,**kw)
    kw['skin_supported'][:]=True
    with pytest.raises(ValueError,match='ZERO_SKIN_ROW_HOLD'):
        encode_source_weights_w32_v1(i([0,5,5,8]),col,val,**kw)


@pytest.mark.parametrize("mask",[np.array([1,1,1],np.uint8),
                                np.array([[True,True,True]]),
                                np.array([True,True])])
def test_typed_support_mask_required(mask):
    ptr,col,val,kw=fixture();kw['skin_supported']=mask
    with pytest.raises(ValueError,match='SKIN_SUPPORT_MASK'):
        encode_source_weights_w32_v1(ptr,col,val,**kw)


@pytest.mark.parametrize("bad",[
    i([1,5,6,8]),i([0,5,6,7]),i([0,7,5,8]),i([0,-1,6,8]),
    np.array([0,5,6,2**64-1],np.uint64),i([0,5,8]),np.array([0.,5.,6.,8.]),
])
def test_invalid_csr_pointers_fail_before_cast(bad):
    ptr,col,val,kw=fixture()
    with pytest.raises(ValueError,match='CSR_POINTER'):
        encode_source_weights_w32_v1(bad,col,val,**kw)


@pytest.mark.parametrize("bad",[
    i([5,2,0,1,8,4,2,1]),i([5,2,0,1,-1,4,2,1]),
    np.array([5,2,0,1,2**64-1,4,2,1],np.uint64),
    np.array([5,2,0,1,3,4,2,1],np.float32),i([5,2,0,1,3,4,2]),
])
def test_invalid_columns_fail_before_cast(bad):
    ptr,col,val,kw=fixture()
    with pytest.raises(ValueError,match='CSR_COLUMN'):
        encode_source_weights_w32_v1(ptr,bad,val,**kw)


def test_duplicate_source_authority_column_fails():
    ptr,col,val,kw=fixture(); col[1]=col[0]
    with pytest.raises(ValueError,match='DUPLICATE_SOURCE_COLUMN'):
        encode_source_weights_w32_v1(ptr,col,val,**kw)


@pytest.mark.parametrize("bad",[w([0,.2,.3,.15,.25,1,.75,.25]),
    w([-.1,.2,.3,.15,.25,1,.75,.25]),w([np.inf,.2,.3,.15,.25,1,.75,.25]),
    w([np.nan,.2,.3,.15,.25,1,.75,.25]),np.array([.1,.2,.3,.15,.25,1,.75,.25]),
    w([.1,.2,.3,.15,.25,1,.75,.30])])
def test_invalid_weights_fail_closed(bad):
    ptr,col,val,kw=fixture()
    with pytest.raises(ValueError,match='(CSR_WEIGHT|CSR_POSITIVE|SOURCE_SIMPLEX)'):
        encode_source_weights_w32_v1(ptr,col,bad,**kw)


@pytest.mark.parametrize("bad",[
    i([103,100,105,101,104,999]),i([103,100,105,101,104,104]),i([103,100,105,101,104,-1]),
    np.array([103,100,105,101,104,2**63],np.uint64),
    np.array([103.,100.,105.,101.,104.,102.]),
])
def test_unknown_or_duplicate_raw_palette_nodes_rejected(bad):
    ptr,col,val,kw=fixture();kw['source_palette_node_ids']=bad
    with pytest.raises(ValueError,match='(SOURCE_PALETTE|MISSING_PALETTE_NODE)'):
        encode_source_weights_w32_v1(ptr,col,val,**kw)


def test_require_existing_material_and_articulation_typed_packets():
    ptr,col,val,kw=fixture();kw['material']=None
    with pytest.raises(ValueError,match='MATERIAL_SCOPE'):
        encode_source_weights_w32_v1(ptr,col,val,**kw)
    _,_,_,kw=fixture();kw['articulation']=None
    with pytest.raises(ValueError,match='ARTICULATION_SCOPE'):
        encode_source_weights_w32_v1(ptr,col,val,**kw)


def test_resource_limit_separate_from_row_support(monkeypatch):
    import models.rss_vnext.mars_source_weights_encoder_v1 as mod
    ptr,col,val,kw=fixture();monkeypatch.setattr(mod,'MAX_W32_NNZ',7)
    with pytest.raises(ValueError,match='CSR_EXTENT'):
        encode_source_weights_w32_v1(ptr,col,val,**kw)


def test_forged_typed_input_packets_fail_closed():
    from dataclasses import replace
    ptr,col,val,kw=fixture()
    M=kw['material'];A=kw['articulation']
    kw['material']=replace(M,faces=i([[0,1,3]]))
    with pytest.raises(ValueError,match='MATERIAL_FACE_DOMAIN'):
        encode_source_weights_w32_v1(ptr,col,val,**kw)
    kw['material']=M
    kw['articulation']=replace(A,parent=i([-1,2,1,-1,-1,-1]))
    with pytest.raises(ValueError,match='GRAPH_PARENT_CYCLE'):
        encode_source_weights_w32_v1(ptr,col,val,**kw)
