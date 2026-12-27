"""Synthetic public tests; no fitted real parameters or private asset data."""
import numpy as np
import pytest
from models.rss_vnext import mars_relation_chart_v1 as m

def fit_data():
    rng=np.random.default_rng(1)
    return dict(edge_mean=np.zeros(203),edge_std=np.ones(203),
      edge_rff_O=rng.normal(size=(203,240))*.3,edge_rff_b=rng.normal(size=240),
      h_mean=np.array(1.5),h_scale=np.array(.6),
      AMP_CCA63_L1_projection=rng.normal(size=(240,63)),
      AMP_CCA63_L1_center=rng.normal(size=63)*.05)

def graph():
    # Includes distinct coincident graph nodes, exterior pivot, reordered forest
    p=np.array([2,2,-1,0,-1],dtype=np.int32)
    j=np.array([[.1,0,0],[.1,0,0],[0,0,0],[.2,0,0],[-.7,0,0]],dtype=float)
    return j,p

def test_role_free_feature_permutation_and_extent():
    j,p=graph();f=m.RelationFitV1.from_mapping(fit_data())
    E=m.graph_relation_features_v1(j,p);B=m.build_relation_atoms_v1(j,p,f)
    assert E.shape==(5,203) and B.shape==(5,63)
    order=np.array([4,2,1,3,0]);inv=np.argsort(order);q=np.where(p[order]>=0,inv[np.maximum(p[order],0)],-1)
    np.testing.assert_allclose(m.graph_relation_features_v1(j[order],q), E[order],atol=1e-14)
    np.testing.assert_allclose(m.build_relation_atoms_v1(j[order],q,f), B[order],atol=1e-12)
    assert E[0].shape==E[1].shape # both occurrences retained
    assert not f.edge_mean.flags.writeable
    with pytest.raises(ValueError):f.edge_mean.flags.writeable=True

def test_exact_channel_formula_and_simplex_decode():
    j,p=graph();f=m.RelationFitV1.from_mapping(fit_data());B=m.build_relation_atoms_v1(j,p,f)
    W=np.array([[.2,.1,.3,.15,.25],[0.,0.,1.,0.,0.]])
    Z=m.encode_relation_chart_v1(W,B,f);u=np.sqrt(W)
    np.testing.assert_allclose(Z[:,:63],u@B-f.center,atol=0)
    np.testing.assert_allclose(Z[:,-1],(u.sum(1)-f.h_mean)/f.h_scale,atol=0)
    got,receipt=m.decode_relation_chart_v1(Z,B,f)
    np.testing.assert_allclose(got,W,atol=1e-9)
    assert np.all(got>=0) and receipt["exact_weight_authority"] is False
    Z[:,63]=-100
    got,r=m.decode_relation_chart_v1(Z,B,f)
    assert r['h_clipped_rows']==2 and np.allclose(got.sum(1),1)
    with pytest.raises(ValueError):m.encode_relation_chart_v1(W-0.1,B,f)
    with pytest.raises(ValueError):m.decode_relation_chart_v1(np.full((1,64),np.nan),B,f)

def test_explicit_graph_transport_permutation_and_perturb():
    j,p=graph();f=m.RelationFitV1.from_mapping(fit_data());B=m.build_relation_atoms_v1(j,p,f)
    W=np.array([[.2,.1,.3,.15,.25]])
    Z=m.encode_relation_chart_v1(W,B,f)
    order=np.array([4,2,1,3,0]);inv=np.argsort(order);q=np.where(p[order]>=0,inv[np.maximum(p[order],0)],-1)
    out=m.transport_relation_chart_v1(Z,j,p,j[order]+.0001,q,f,destination_to_source=order)
    np.testing.assert_allclose(out['current_weights'],W[:,order],atol=1e-9)
    np.testing.assert_allclose(out['weights'],W[:,order],atol=1e-9)
    assert not out['exact_weight_authority']
    with pytest.raises(ValueError):m.transport_relation_chart_v1(Z,j,p,j[order],q,f)
    with pytest.raises(ValueError):m.transport_relation_chart_v1(Z,j,p,j[order],q,f,destination_to_source=[0,0,1,2,3])

def test_bad_graph_and_fit():
    j,p=graph();f=fit_data()
    f["edge_std"][0]=0
    with pytest.raises(ValueError):m.RelationFitV1.from_mapping(f)
    f=fit_data();f["h_mean"]=np.array(np.inf)
    with pytest.raises(ValueError):m.RelationFitV1.from_mapping(f)
    with pytest.raises(ValueError):m.graph_relation_features_v1(j,np.array([1,0,-1,0,-1]))
    with pytest.raises(ValueError):m.graph_relation_features_v1(j,np.array([100,0,-1,0,-1]))

def storage():
    h="a"*64
    base=dict(mean=np.zeros((2,64),np.float16),residual=np.ones((3,64),np.int8),
     labels=np.array([1,0,1],np.int32),scale=np.ones(64,np.float32)*.25,
     exception_index=np.array([65],np.int32),exception_residual=np.array([.875],np.float16))
    base['mean'][1]=.5
    patch=dict(index=np.array([2],np.int32),code=np.ones((1,64),np.float16)*.625,
               base_code_sha=np.array(h))
    return base,patch,h

def test_storage_overrides_exact():
    b,p,h=storage();z=m.unpack_relation_storage_v1(b,p,base_sha256=h,rows=3)
    assert z.dtype==np.float16 and z.shape==(3,64)
    assert np.all(z[0]==.75) and z[1,1]==.875 and np.all(z[2]==.625)

@pytest.mark.parametrize("mutation",["wrongpin","duplicate","offrange","badscale","hugeoffset","nonfinite","baddtype"])
def test_storage_failclosed(mutation):
    b,p,h=storage()
    if mutation=="wrongpin":p["base_code_sha"]=np.array("b"*64)
    if mutation=="duplicate":b["exception_index"]=np.array([65,65],np.int32);b["exception_residual"]=np.array([.5,.7],np.float16)
    if mutation=="offrange":p["index"]=np.array([3],np.int32)
    if mutation=="badscale":b["scale"][0]=0
    if mutation=="hugeoffset":b["exception_index"]=np.array([192],np.int32)
    if mutation=="nonfinite":p["code"][0,0]=np.inf
    if mutation=="baddtype":b["residual"]=b["residual"].astype(np.uint8)
    with pytest.raises(ValueError):m.unpack_relation_storage_v1(b,p,base_sha256=h,rows=3)

def test_dense_chart_not_globally_injective():
    # Explicit amplitude-chart collision from nullspace with equal L2
    # norm, positive U, and same coordinate chart. No asset data.
    rng=np.random.default_rng(7);J=68;B=rng.normal(size=(J,63))
    f=m.RelationFitV1.from_mapping(fit_data())
    A=np.c_[B,np.ones(J)]
    _,_,vh=np.linalg.svd(A.T,full_matrices=True);d=vh[-1]
    u0=np.ones(J)/np.sqrt(J)
    t=.25*np.min(u0[np.abs(d)>1e-12]/np.abs(d[np.abs(d)>1e-12]))
    up,um=u0+t*d,u0-t*d;up/=np.linalg.norm(up);um/=np.linalg.norm(um)
    Wp,Wm=up**2,um**2
    z=m.encode_relation_chart_v1(np.stack([Wp,Wm]),B,f)
    assert np.max(abs(z[0]-z[1]))<1e-12
    assert .5*abs(Wp-Wm).sum()>.01
