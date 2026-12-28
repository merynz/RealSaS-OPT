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


def equal_sibling_graph():
    return np.array([[0.,0.,0.],[.1,.2,0.],[.1,.2,0.]]),np.array([-1,0,0],dtype=np.int32)


def test_exact_sibling_swap_witness_transport_holds_not_silently_readdresses():
    j,p=equal_sibling_graph(); f=m.RelationFitV1.from_mapping(fit_data())
    B=m.build_relation_atoms_v1(j,p,f)
    # The exact mathematical collision is the preprojection descriptor,
    # not bitwise parity of two rows from arbitrary vectorized BLAS kernels.
    E=m.graph_relation_features_v1(j,p)
    assert np.array_equal(E[1],E[2])
    assert m._exact_effective_descriptor_classes(j,p,f)==[[1,2]]
    W=np.array([[0.,1.,0.],[0.,0.,1.]])
    # Explicit exact shared atom for this synthetic code witness only.
    # The transport below uses the unchanged real atom builder.
    shared=B.copy()
    shared[2]=shared[1]
    Z=m.encode_relation_chart_v1(W,shared,f)
    assert np.array_equal(Z[0],Z[1])
    # Same chart, different valid source support and different synthetic
    # physical response; equal atom rows are NOT interchangeable mechanics.
    shifts=np.array([[0.,0.,0.],[.2,0.,0.],[-.3,0.,0.]])
    assert np.linalg.norm((W@shifts)[0]-(W@shifts)[1])==.5
    new_j=j.copy();new_j[2,1]+=.1
    assert not np.array_equal(m.build_relation_atoms_v1(new_j,p,f)[1],
                              m.build_relation_atoms_v1(new_j,p,f)[2])
    # Old approximate transport remains non-authoritative. Identical input
    # code cannot identify which true source support was used. Compare its
    # decoded current W, not bitwise identity of batched BLAS output rows.
    old=m.transport_relation_chart_v1(Z,j,p,new_j,p,f)
    assert np.array_equal(old["current_weights"][0],old["current_weights"][1])
    assert old["code"].shape==Z.shape and not old["exact_weight_authority"]
    assert "ambiguity_diagnostics" not in old
    with pytest.raises(m.RelationTransportAmbiguityHold) as e:
        m.transport_relation_chart_v1(Z,j,p,new_j,p,f,strict_ambiguity=True)
    assert e.value.stage=="SOURCE_DECODED"
    d=e.value.diagnostics
    assert d["classes"][0]["atom_rows"]==[1,2]
    assert d["classes"][0]["exact_effective_descriptor_groups"]==[[1,2]]
    assert d["active_collision_weight_rows"]==2
    assert d["total_collision_mass"]==pytest.approx(2.)
    assert not d["global_injectivity_certificate"]


def test_destination_collapse_is_guarded_before_reencoding():
    j,p=equal_sibling_graph();f=m.RelationFitV1.from_mapping(fit_data())
    src=j.copy();src[2,1]+=.1
    B=m.build_relation_atoms_v1(src,p,f)
    W=np.array([[0.,0.,1.]])
    Z=m.encode_relation_chart_v1(W,B,f)
    with pytest.raises(m.RelationTransportAmbiguityHold) as e:
        m.transport_relation_chart_v1(Z,src,p,j,p,f,strict_ambiguity=True)
    assert e.value.stage=="DESTINATION_REINDEXED"
    assert e.value.diagnostics["active_collision_weight_rows"]==1


def test_strict_unchanged_noncollision_and_permutation():
    j,p=graph();f=m.RelationFitV1.from_mapping(fit_data());B=m.build_relation_atoms_v1(j,p,f)
    W=np.array([[.2,.1,.3,.15,.25]])
    Z=m.encode_relation_chart_v1(W,B,f)
    order=np.array([4,2,1,3,0]);inv=np.argsort(order)
    q=np.where(p[order]>=0,inv[np.maximum(p[order],0)],-1)
    a=m.transport_relation_chart_v1(Z,j,p,j[order],q,f,destination_to_source=order)
    b=m.transport_relation_chart_v1(Z,j,p,j[order],q,f,destination_to_source=order,strict_ambiguity=True)
    assert set(b)-set(a)=={"ambiguity_diagnostics"}
    for k in ("code","weights","current_weights"):
        np.testing.assert_array_equal(a[k],b[k])
    for k in ("source_decoded","destination_reindexed","destination_decoded"):
        assert b["ambiguity_diagnostics"][k]["collision_class_count"]==0
    assert b["ambiguity_diagnostics"]["exact_duplicate_active_check_passed"]
    assert not b["ambiguity_diagnostics"]["global_injectivity_certificate"]
    with pytest.raises(ValueError,match="STRICT_AMBIGUITY_TYPE"):
        m.transport_relation_chart_v1(Z,j,p,j[order],q,f,destination_to_source=order,strict_ambiguity=1)


def test_exact_classes_signed_zero_and_no_hidden_positive_cutoff():
    B=np.zeros((5,63),dtype=np.float64)
    B[1,0]=-0.
    B[2,0]=np.nextafter(0.,1.)  # distinct, not merged
    B[3:,0]=1. 
    tiny=np.nextafter(0.,1.)
    W=np.array([[0.,tiny,1.,0.,0.],[0.,0.,0.,.5,.5]])
    d=m.relation_atom_collision_diagnostics_v1(B,W)
    assert [x["atom_rows"] for x in d["classes"]]==[[0,1],[3,4]]
    assert d["classes"][0]["total_collision_mass"]==tiny
    assert d["active_collision_class_count"]==2
    assert d["active_collision_weight_rows"]==2
    assert d["colliding_atom_count"]==4
    inactive=m.relation_atom_collision_diagnostics_v1(B,np.array([[0.,0.,1.,0.,0.]]))
    assert inactive["collision_class_count"]==2
    assert inactive["active_collision_weight_rows"]==0
    assert inactive["total_collision_mass"]==0.
    with pytest.raises(ValueError):m.relation_atom_collision_diagnostics_v1(B,np.array([[0.,0.,1.,-1.,1.]]))


def test_strict_guards_destination_readout_leakage(monkeypatch):
    j,p=equal_sibling_graph();f=m.RelationFitV1.from_mapping(fit_data())
    src=j.copy();src[2,1]+=.1
    B=m.build_relation_atoms_v1(src,p,f)
    W=np.array([[1.,0.,0.]])
    Z=m.encode_relation_chart_v1(W,B,f)
    # Inject tiny positive destination readout leakage to test the guard
    # independent of platform NNLS roundoff. Actual entry point is used.
    calls=[]
    tiny=np.nextafter(0.,1.)
    def simulated_readout(z,b,fit):
        calls.append(1)
        return (W.copy() if len(calls)==1 else np.array([[1.,tiny,0.]])),{}
    monkeypatch.setattr(m,"decode_relation_chart_v1",simulated_readout)
    with pytest.raises(m.RelationTransportAmbiguityHold) as e:
        m.transport_relation_chart_v1(Z,src,p,j,p,f,strict_ambiguity=True)
    assert len(calls)==2
    assert e.value.stage=="DESTINATION_DECODED"
    assert e.value.diagnostics["total_collision_mass"]==tiny


def _forced_one_ulp_equal_descriptor_atoms(monkeypatch):
    original=m.build_relation_atoms_v1
    def build(j,p,fit):
        B=original(j,p,fit).copy()
        for ids in m._exact_effective_descriptor_classes(j,p,fit):
            B[ids[-1]]=B[ids[0]]
            B[ids[-1],0]=np.nextafter(B[ids[0],0],np.inf)
            assert not np.array_equal(B[ids[-1]],B[ids[0]])
        return B
    monkeypatch.setattr(m,"build_relation_atoms_v1",build)


@pytest.mark.parametrize("failure_stage",["SOURCE_DECODED","DESTINATION_REINDEXED","DESTINATION_DECODED"])
def test_strict_exact_descriptor_survives_projected_one_ulp_rounding(monkeypatch,failure_stage):
    j,p=equal_sibling_graph();f=m.RelationFitV1.from_mapping(fit_data());src=j.copy();src[2,1]+=.1
    _forced_one_ulp_equal_descriptor_atoms(monkeypatch)
    assert not np.array_equal(m.build_relation_atoms_v1(j,p,f)[1],m.build_relation_atoms_v1(j,p,f)[2])
    # Independent platform-fixed readout isolates all three guard stages and
    # proves no tiny positive W leakage threshold is introduced.
    tiny=np.nextafter(0.,1.);calls=[]
    if failure_stage=="SOURCE_DECODED":
        a,b=j,src;first=np.array([[1.,tiny,0.]]);second=first
    elif failure_stage=="DESTINATION_REINDEXED":
        a,b=src,j;first=np.array([[1.,0.,tiny]]);second=first
    else:
        a,b=src,j;first=np.array([[1.,0.,0.]]);second=np.array([[1.,tiny,0.]])
    Z=np.zeros((1,64))
    def decode(z,B,fit):
        calls.append(1);return (first.copy() if len(calls)==1 else second.copy()),{}
    monkeypatch.setattr(m,"decode_relation_chart_v1",decode)
    with pytest.raises(m.RelationTransportAmbiguityHold) as ex:
        m.transport_relation_chart_v1(Z,a,p,b,p,f,strict_ambiguity=True)
    assert ex.value.stage==failure_stage
    assert ex.value.diagnostics["exact_effective_descriptor_class_count"]==1
    assert ex.value.diagnostics["exact_projected_atom_class_count"]==0
    assert ex.value.diagnostics["classes"][0]["exact_effective_descriptor_groups"]==[[1,2]]
    assert ex.value.diagnostics["classes"][0]["exact_projected_atom_groups"]==[]
    assert ex.value.diagnostics["total_collision_mass"]==tiny
    assert len(calls)==(2 if failure_stage=="DESTINATION_DECODED" else 1)


def test_strict_exact_projected_collision_with_distinct_descriptors_and_no_ulp_tolerance(monkeypatch):
    src,p=equal_sibling_graph();src[2,1]+=.1;f=m.RelationFitV1.from_mapping(fit_data())
    assert m._exact_effective_descriptor_classes(src,p,f)==[]
    B=np.zeros((3,63));B[0,0]=2.;B[1:,0]=1.
    W=np.array([[0.,1.,0.]])
    monkeypatch.setattr(m,"decode_relation_chart_v1",lambda z,b,fit:(W.copy(),{}))
    monkeypatch.setattr(m,"build_relation_atoms_v1",lambda j,p,fit:B.copy())
    with pytest.raises(m.RelationTransportAmbiguityHold) as ex:
        m.transport_relation_chart_v1(np.zeros((1,64)),src,p,src,p,f,strict_ambiguity=True)
    assert ex.value.diagnostics["exact_projected_atom_class_count"]==1
    assert ex.value.diagnostics["exact_effective_descriptor_class_count"]==0
    B[2,0]=np.nextafter(B[1,0],np.inf)
    out=m.transport_relation_chart_v1(np.zeros((1,64)),src,p,src,p,f,strict_ambiguity=True)
    assert out["ambiguity_diagnostics"]["source_decoded"]["collision_class_count"]==0


def test_strict_clipped_descriptor_alias_without_raw_descriptor_equality(monkeypatch):
    j,p=equal_sibling_graph();j[2,1]+=.1
    fit=fit_data();fit["edge_mean"].fill(-1000.);f=m.RelationFitV1.from_mapping(fit)
    E=m.graph_relation_features_v1(j,p)
    assert not np.array_equal(E[1],E[2])
    assert m._exact_effective_descriptor_classes(j,p,f)==[[0,1,2]]
    B=np.zeros((3,63));B[:,0]=[0.,1.,2.]
    W=np.array([[1.,0.,0.]])
    monkeypatch.setattr(m,"build_relation_atoms_v1",lambda j,p,fit:B.copy())
    monkeypatch.setattr(m,"decode_relation_chart_v1",lambda z,b,fit:(W.copy(),{}))
    with pytest.raises(m.RelationTransportAmbiguityHold) as ex:
        m.transport_relation_chart_v1(np.zeros((1,64)),j,p,j,p,f,strict_ambiguity=True)
    assert ex.value.diagnostics["classes"][0]["exact_effective_descriptor_groups"]==[[0,1,2]]
    assert ex.value.diagnostics["exact_projected_atom_class_count"]==0


def test_strict_exact_relations_transitive_union_reports_reasons(monkeypatch):
    j,p=equal_sibling_graph();f=m.RelationFitV1.from_mapping(fit_data())
    assert m._exact_effective_descriptor_classes(j,p,f)==[[1,2]]
    B=np.zeros((3,63));B[:,0]=[1.,np.nextafter(1.,np.inf),1.]
    W=np.array([[.25,.25,.5]])
    monkeypatch.setattr(m,"build_relation_atoms_v1",lambda j,p,fit:B.copy())
    monkeypatch.setattr(m,"decode_relation_chart_v1",lambda z,b,fit:(W.copy(),{}))
    with pytest.raises(m.RelationTransportAmbiguityHold) as ex:
        m.transport_relation_chart_v1(np.zeros((1,64)),j,p,j,p,f,strict_ambiguity=True)
    d=ex.value.diagnostics;cl=d["classes"][0]
    assert d["collision_class_count"]==1 and cl["atom_rows"]==[0,1,2]
    assert cl["exact_effective_descriptor_groups"]==[[1,2]]
    assert cl["exact_projected_atom_groups"]==[[0,2]]
    assert d["total_collision_mass"]==1.


def test_strict_does_not_rewrite_projected_atoms_or_default_output(monkeypatch):
    j,p=graph();f=m.RelationFitV1.from_mapping(fit_data())
    original=m.build_relation_atoms_v1
    captured=[]
    def observed_build(j,p,fit):
        b=original(j,p,fit)
        captured.append((b,b.tobytes(order="C")))
        return b
    monkeypatch.setattr(m,"build_relation_atoms_v1",observed_build)
    B=original(j,p,f)
    W=np.array([[.2,.1,.3,.15,.25]])
    Z=m.encode_relation_chart_v1(W,B,f)
    default=m.transport_relation_chart_v1(Z,j,p,j+.0001,p,f)
    strict=m.transport_relation_chart_v1(Z,j,p,j+.0001,p,f,strict_ambiguity=True)
    assert len(captured)==4
    for x,wire in captured:
        assert x.tobytes(order="C")==wire
    assert captured[0][1]==captured[2][1] and captured[1][1]==captured[3][1]
    for k in ("code","weights","current_weights"):
        np.testing.assert_array_equal(default[k],strict[k])


@pytest.mark.parametrize("mutation",["bad_B_shape","nan_B","bad_W_shape","nonfinite_W","negative_W","nonsimplex_W"])
def test_collision_diagnostics_malformed_fail_closed(mutation):
    B=np.zeros((3,63));W=np.array([[1.,0.,0.]])
    if mutation=="bad_B_shape":B=B[:,:62]
    if mutation=="nan_B":B[0,0]=np.nan
    if mutation=="bad_W_shape":W=W[:,:2]
    if mutation=="nonfinite_W":W[0,0]=np.inf
    if mutation=="negative_W":W[0]=[1.,-.1,.1]
    if mutation=="nonsimplex_W":W[0,0]=.25
    with pytest.raises(ValueError):
        m.relation_atom_collision_diagnostics_v1(B,W)
