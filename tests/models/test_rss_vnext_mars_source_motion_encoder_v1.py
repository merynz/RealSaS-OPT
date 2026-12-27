"""Synthetic MARS replay-gauge sampled affine motion writer tests."""
import numpy as np
import pytest

from models.rss_vnext.mars_source_core_v1 import decode_local_motion
from models.rss_vnext.mars_source_articulation_encoder_v1 import encode_source_articulation_v1
from models.rss_vnext.mars_source_motion_encoder_v1 import (
    SourceMotionInputKind, encode_source_local_deltas_v1,
    encode_source_replay_local_affines_v1, encode_source_skin_matrix_oracle_v1,
)


def fixture():
    # Non-topological forest, exact source pivots on cell edges.
    x=np.array([[.125,0,0],[0,.125,0],[0,0,.125],[-.75,0,.5]],np.float32)
    p=np.array([1,-1,1,-1],np.int32)
    ids=np.array([42,3,100,6],np.int64)
    A=encode_source_articulation_v1(x,p,ids,np.full(4,-1,np.int8)).articulation
    delta=np.broadcast_to(np.eye(4)[:3],(3,4,3,4)).copy()
    delta[0,1,0,1]=.3 # affine shear
    delta[0,1,0,0]=1.4 # affine scale
    delta[0,2,0,3]=.25
    delta[2,3,1,1]=.7
    kw=dict(articulation=A,source_node_ids=ids,source_parent=p,
            pose_ids=np.array(['first','reference','last']),
            reference_index=1,train_pose=np.array([1,2],np.int32),
            held_pose=np.array([0],np.int32))
    return delta,x,p,kw


def local_affines(delta,x,p):
    H=np.broadcast_to(np.eye(4),(len(x),4,4)).copy();H[:,:3,3]=x
    L0=np.stack([H[i] if j<0 else np.linalg.inv(H[j])@H[i] for i,j in enumerate(p)])
    D=np.broadcast_to(np.eye(4),(*delta.shape[:2],4,4)).copy();D[...,:3,:]=delta
    return (L0@D)[...,:3,:]


def test_direct_deltas_keep_order_shear_scale_and_explicit_reference():
    delta,x,p,kw=fixture()
    a=encode_source_local_deltas_v1(delta,**kw)
    assert a.diagnostics.input_kind==SourceMotionInputKind.REPLAY_GAUGE_LOCAL_DELTA
    z=a.npz_arrays()
    assert z['delta_local'].dtype==np.float32
    assert z['reference_index'].shape==() and int(z['reference_index'])==1
    np.testing.assert_array_equal(z['delta_local'],delta.astype(np.float32))
    np.testing.assert_array_equal(z['train_pose'],[1,2])
    np.testing.assert_array_equal(z['held_pose'],[0])
    decoded=decode_local_motion(z['delta_local'],x,p)
    np.testing.assert_array_equal(decoded[1],np.broadcast_to(np.eye(4)[:3],(4,3,4)))
    assert decoded[0,1,0,0]>1.3 and decoded[0,1,0,1]>.2
    assert a.diagnostics.source_oracle_fk_max_abs is None


def test_local_affine_and_oracle_match_direct_for_invertible_case():
    delta,x,p,kw=fixture()
    direct=encode_source_local_deltas_v1(delta,**kw)
    local=encode_source_replay_local_affines_v1(local_affines(delta,x,p),raw_source_pivots=x,**kw)
    assert local.diagnostics.input_kind==SourceMotionInputKind.REPLAY_GAUGE_LOCAL_AFFINE
    raw_T=decode_local_motion(delta,x,p)
    oracle=encode_source_skin_matrix_oracle_v1(raw_T,raw_source_pivots=x,**kw)
    assert oracle.diagnostics.input_kind==SourceMotionInputKind.SOURCE_SKIN_MATRICES_ORACLE
    for a in [local,oracle]:
        np.testing.assert_allclose(a.motion.delta_local,direct.motion.delta_local,atol=1e-15)
    assert oracle.diagnostics.source_oracle_fk_max_abs<1e-12


def test_singular_parent_valid_direct_local_but_oracle_fails_before_inverse(monkeypatch):
    delta,x,p,kw=fixture()
    delta[0,1,0,0]=0.;delta[0,1,0,1]=0.
    direct=encode_source_local_deltas_v1(delta,**kw)
    raw_T=decode_local_motion(delta,x,p)
    assert np.linalg.det(raw_T[0,1,:3,:3])==0
    local=encode_source_replay_local_affines_v1(local_affines(delta,x,p),raw_source_pivots=x,**kw)
    np.testing.assert_array_equal(local.motion.delta_local,direct.motion.delta_local)
    inv=np.linalg.inv
    def guarded(a):
        assert np.all(np.linalg.det(a)!=0), 'attempted a posed singular inverse'
        return inv(a)
    monkeypatch.setattr(np.linalg,'inv',guarded)
    with pytest.raises(ValueError,match='PARENT_SINGULAR_HOLD'):
        encode_source_skin_matrix_oracle_v1(raw_T,raw_source_pivots=x,**kw)


def test_near_singular_parent_fails_closed_not_pseudoinverse():
    delta,x,p,kw=fixture()
    delta[0,1,0,0]=1e-15;delta[0,1,0,1]=0.
    raw=decode_local_motion(delta,x,p)
    with pytest.raises(ValueError,match='PARENT_SINGULAR_HOLD'):
        encode_source_skin_matrix_oracle_v1(raw,raw_source_pivots=x,**kw)


def test_singular_leaf_without_inverse_is_valid():
    delta,x,p,kw=fixture()
    delta[0,2,0,0]=0.
    raw=decode_local_motion(delta,x,p)
    a=encode_source_skin_matrix_oracle_v1(raw,raw_source_pivots=x,**kw)
    assert a.motion.delta_local[0,2,0,0]==0
    np.testing.assert_allclose(decode_local_motion(a.motion.delta_local,x,p),raw,atol=1e-6)


def test_incorrect_raw_pivot_binding_rejected():
    delta,x,p,kw=fixture();raw=decode_local_motion(delta,x,p)
    y=x.copy();y[0,0]=.2
    with pytest.raises(ValueError,match='SOURCE_PIVOT_BINDING'):
        encode_source_skin_matrix_oracle_v1(raw,raw_source_pivots=y,**kw)
    with pytest.raises(ValueError,match='SOURCE_PIVOT_BINDING'):
        encode_source_replay_local_affines_v1(local_affines(delta,x,p),raw_source_pivots=y,**kw)


def test_graph_row_binding_not_ordinal_guess():
    delta,x,p,kw=fixture();kw['source_node_ids']=kw['source_node_ids'][::-1]
    with pytest.raises(ValueError,match='SOURCE_NODE_ROW_BINDING'):
        encode_source_local_deltas_v1(delta,**kw)
    _,_,_,kw=fixture();kw['source_parent']=np.full(4,-1,np.int32)
    with pytest.raises(ValueError,match='SOURCE_PARENT_BINDING'):
        encode_source_local_deltas_v1(delta,**kw)


def test_immutable_motion_wire_data_and_exact_unicode_width():
    delta,x,p,kw=fixture()
    a=encode_source_local_deltas_v1(delta,**kw);z=a.npz_arrays()
    assert z['pose_ids'].dtype==kw['pose_ids'].dtype
    want=z['delta_local'].copy()
    delta[:]=0;kw['pose_ids'][:]='x';kw['train_pose'][:]=0
    for v in z.values():
        with pytest.raises(ValueError):v.setflags(write=True)
    np.testing.assert_array_equal(z['delta_local'],want)
    np.testing.assert_array_equal(z['pose_ids'],['first','reference','last'])


def test_explicit_unassigned_source_states_remain_unassigned():
    delta,x,p,kw=fixture()
    kw['train_pose']=np.array([1],np.int32);kw['held_pose']=np.array([],np.int32)
    a=encode_source_local_deltas_v1(delta,**kw)
    assert a.diagnostics.unassigned_poses==2


@pytest.mark.parametrize('reference',[True,1.,-1,3,np.uint64(2**64-1)])
def test_invalid_reference_index_rejected(reference):
    delta,x,p,kw=fixture();kw['reference_index']=reference
    with pytest.raises(ValueError,match='REFERENCE_INDEX'):
        encode_source_local_deltas_v1(delta,**kw)


@pytest.mark.parametrize('ids',[np.array(['dup','dup','last']),
                               np.array(['','ref','last']),
                               np.array([1,2,3]),np.array(['a','b']),
                               np.array(['a','b','c'],object)])
def test_source_pose_ids_invalid_rejected(ids):
    delta,x,p,kw=fixture();kw['pose_ids']=ids
    with pytest.raises(ValueError,match='POSE_IDS'):
        encode_source_local_deltas_v1(delta,**kw)


@pytest.mark.parametrize('train',[np.array([0],np.int64),np.array([1,1]),
                                 np.array([-1]),np.array([3]),
                                 np.array([2**64-1],np.uint64),np.array([1.]),
                                 np.array([[1]])])
def test_invalid_or_overlapping_split_rejected(train):
    delta,x,p,kw=fixture();kw['train_pose']=train
    with pytest.raises(ValueError,match='POSE_SPLIT'):
        encode_source_local_deltas_v1(delta,**kw)


def test_reference_never_silently_selected_or_repaired():
    delta,x,p,kw=fixture()
    kw['reference_index']=0
    with pytest.raises(ValueError,match='SOURCE_REFERENCE_DELTA'):
        encode_source_local_deltas_v1(delta,**kw)
    with pytest.raises(ValueError,match='SOURCE_REFERENCE_SKIN'):
        encode_source_skin_matrix_oracle_v1(decode_local_motion(delta,x,p),raw_source_pivots=x,**kw)


@pytest.mark.parametrize('bad',[np.zeros((3,4,4,4),np.float64),np.zeros((3,4,3,4),np.float16),
                                np.zeros((3,4,3,4),np.int64),
                                np.full((3,4,3,4),np.nan),np.full((3,4,3,4),np.inf),
                                np.zeros((0,4,3,4),np.float32)])
def test_invalid_sample_affines_rejected(bad):
    _,_,_,kw=fixture()
    with pytest.raises(ValueError,match='SAMPLED_AFFINE_DOMAIN'):
        encode_source_local_deltas_v1(bad,**kw)


def test_fp32_storage_overflow_rejected():
    delta,x,p,kw=fixture()
    delta[0,3,0,0]=1e40
    with pytest.raises(ValueError,match='FP32_STORAGE_RANGE'):
        encode_source_local_deltas_v1(delta,**kw)


def test_resource_budget_fail_closed(monkeypatch):
    import models.rss_vnext.mars_source_motion_encoder_v1 as mod
    delta,x,p,kw=fixture();monkeypatch.setattr(mod,'MAX_MOTION_JOINT_STATES',10)
    with pytest.raises(ValueError,match='SAMPLED_AFFINE_DOMAIN'):
        encode_source_local_deltas_v1(delta,**kw)
