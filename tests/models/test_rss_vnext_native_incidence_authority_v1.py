import pytest
import torch
from dataclasses import replace
from models.rss_vnext.native_face_layer_truth_v1 import (
    NativeFaceLayerSamplesV1, qualified_incidence_faces_v1, validate_native_face_samples_v1,
)
from models.rss_vnext.native_layer_open_boundary_v1 import (
    NativeLayerOpenBoundaryV1, exact_open_boundary_edges_v1, SCHEMA, DERIVATION,
    validate_native_open_boundary_v1,
)

def split_tetra():
    v=torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.],[0.,0.,.5]])
    f=torch.tensor([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
    split=v[f].reshape(-1,3)
    raw=torch.arange(12).reshape(-1,3)
    reps=torch.tensor([0,2,1,5])[f.flatten()]
    return NativeFaceLayerSamplesV1(split,raw,torch.zeros(4,dtype=torch.long),
        torch.zeros(4,dtype=torch.long),torch.arange(4),torch.full((4,3),1/3),
        "a"*64,"b"*64,reps,"c"*64)

def test_split_tetrahedron_restores_incidence_without_rewriting_geometry():
    w=split_tetra()
    assert len(exact_open_boundary_edges_v1(w.faces))==12
    assert len(exact_open_boundary_edges_v1(w.incidence_faces()))==0
    assert torch.equal(w.vertices[w.incidence_faces()],w.vertices[w.faces])
    assert torch.equal(w.faces,torch.arange(12).reshape(-1,3))
    raw=replace(w,incidence_vertex_representatives=None,incidence_evidence_sha256="")
    assert torch.equal(raw.replay()[0],w.replay()[0])
    assert raw.receipt_sha256()!=w.receipt_sha256()

def test_coincident_components_never_weld():
    v=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]).repeat(2,1)
    f=torch.arange(6).reshape(2,3)
    c=torch.tensor([4,9])
    with pytest.raises(ValueError,match='CROSS_COMPONENT'):
        qualified_incidence_faces_v1(v,f,c,torch.tensor([0,1,2,0,1,2]))
    assert len(exact_open_boundary_edges_v1(qualified_incidence_faces_v1(v,f,c,torch.arange(6))))==6

@pytest.mark.parametrize('reps',[[1,1,2],[0,1,4],[1,0,2]])
def test_invalid_representatives(reps):
    v=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    with pytest.raises(ValueError,match='REPRESENTATIVE_DOMAIN'):
        qualified_incidence_faces_v1(v,torch.tensor([[0,1,2]]),torch.tensor([0]),torch.tensor(reps))

def test_degenerate_mapping_rejected():
    v=torch.tensor([[0.,0.,0.],[0.,0.,0.],[0.,1.,0.]])
    with pytest.raises(ValueError,match='DEGENERATE_FACE'):
        qualified_incidence_faces_v1(v,torch.tensor([[0,1,2]]),torch.tensor([0]),torch.tensor([0,0,2]))

def test_boundary_replays_only_geometric_edges_and_pins_independent_evidence():
    v=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    w=NativeFaceLayerSamplesV1(v,torch.arange(6).reshape(2,3),torch.tensor([7,7]),
        torch.tensor([0,0]),torch.arange(2),torch.full((2,3),1/3),"a"*64,"b"*64,
        torch.tensor([0,1,2,1,4,2]),"c"*64)
    e=exact_open_boundary_edges_v1(w.incidence_faces())
    ids=e.unique(sorted=True)
    h=NativeLayerOpenBoundaryV1(e,ids,torch.tensor([7]),"a"*64,"b"*64)
    xyz,role=h.replay(w)
    assert e.shape==(4,2) and role.tolist()==[7]*4
    row=dict(source_native_open_boundary_schema=SCHEMA,
        source_native_open_boundary_sha256=h.receipt_sha256(),
        source_native_open_boundary_derivation=DERIVATION)
    args=dict(witness=h,native_faces=w,source_boundary_xyz=xyz,
        source_boundary_mask=torch.ones(len(xyz),dtype=torch.bool),
        source_asset_sha256="a"*64,layer_namespace_sha256="b"*64)
    with pytest.raises(ValueError,match="RECEIPT_DRIFT"):
        validate_native_open_boundary_v1(**args,receipt=row)
    validate_native_open_boundary_v1(**args,receipt={**row,**w.incidence_receipt_fields()})
    with pytest.raises(ValueError,match="ROLE_AMBIGUOUS"):
        h.replay(replace(w,face_layer_ids=torch.tensor([7,8])))

def test_face_court_requires_explicit_independent_incidence_approval():
    from models.rss_vnext.native_face_layer_truth_v1 import SCHEMA as FACE_SCHEMA
    w=split_tetra()
    xyz,l,c=w.replay()
    row=dict(source_native_face_witness_schema=FACE_SCHEMA,
        source_native_face_witness_sha256=w.receipt_sha256(),
        source_native_face_witness_derivation="SOURCE_NATIVE_INDEXED_TRIANGLE_BARYCENTRIC_NOT_STUDENT")
    args=dict(witness=w,source_xyz=xyz,source_layer_ids=l,source_component_ids=c,
        source_asset_sha256="a"*64,layer_namespace_sha256="b"*64)
    with pytest.raises(ValueError,match="RECEIPT_DRIFT"):
        validate_native_face_samples_v1(**args,receipt=row)
    validate_native_face_samples_v1(**args,receipt={**row,**w.incidence_receipt_fields()})

def test_foundry_closed_field_on_split_tetrahedron():
    pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    from models.rss_vnext.foundry_component_field_bridge_v1 import INVENTORY_SCHEMA,measure_foundry_component_field_v1
    from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
    w=split_tetra()
    r=dict(schema=INVENTORY_SCHEMA,
        admission_status="QUALIFIED_COMPLETE_NATIVE_INDEXED_COMPONENT_INVENTORY",
        source_asset_sha256=w.source_asset_sha256,native_face_witness_sha256=w.receipt_sha256(),
        native_component_ids_sha256=tensor_sha256_v1(w.face_component_ids.unique(sorted=True)),
        independently_complete_inventory=True,source_rights_independently_verified=True,
        canonical_frame="RSS_CANONICAL_NORMALIZED_MINUS_ONE_TO_ONE",
        source_geometry_independently_verified=True)
    with pytest.raises(ValueError,match="INDEPENDENT_INVENTORY_REQUIRED"):
        measure_foundry_component_field_v1(w,trusted_complete_inventory_receipt=r,source_qualification_key="fixture")
    a=measure_foundry_component_field_v1(w,trusted_complete_inventory_receipt={**r,**w.incidence_receipt_fields()},
        source_qualification_key="fixture",seed=11)
    t=a.teacher
    assert t.source_component_open_kind.tolist()==[0]
    signed=t.source_component_sdf[t.source_component_sdf_mask]
    assert (signed<0).any() and (signed>0).any()


def test_native_edge_events_preserve_near_and_coincident_mechanical_sheets():
    from models.rss_vnext.native_face_layer_truth_v1 import (
        measure_native_edge_events_v1,replay_native_edge_attribute_v1)
    # Three distinct indexed sheets; two have EXACTLY the same XYZ.
    tri=torch.tensor([[-.4,-.4,0.],[.4,-.4,0.],[0.,.4,0.]],dtype=torch.float64)
    v=torch.cat((tri,tri,tri+torch.tensor([0.,0.,.0001],dtype=tri.dtype)))
    f=torch.arange(9).reshape(3,3)
    w=NativeFaceLayerSamplesV1(v,f,torch.tensor([1,1,2]),
        torch.tensor([4,9,12]),torch.arange(3),torch.full((3,3),1/3,dtype=v.dtype),
        "a"*64,"b"*64)
    grid=torch.tensor([[0.,0.,-1.],[0.,0.,1.]],dtype=v.dtype)
    edge=torch.tensor([[0,1]])
    ev=measure_native_edge_events_v1(w,lattice_xyz=grid,edges=edge)
    assert ev.component_ids.tolist()==[4,9,12]
    assert ev.edge_vertices.tolist()==[[0,1]]*3
    assert ev.source_witness_sha256==w.receipt_sha256()
    with pytest.raises(ValueError,match="SOURCE_ADDRESS_DRIFT"):
        replay_native_edge_attribute_v1(replace(w,source_asset_sha256="c"*64),ev,v)
    assert ev.face_ids.tolist()==[0,1,2]
    assert not bool(ev.ambiguous_edges.any())
    assert ev.t[0]==ev.t[1] and ev.t[2]>ev.t[1]
    torch.testing.assert_close(ev.xyz,replay_native_edge_attribute_v1(w,ev,v))
    weights=torch.eye(3,dtype=v.dtype).repeat_interleave(3,0)
    torch.testing.assert_close(replay_native_edge_attribute_v1(w,ev,weights),torch.eye(3,dtype=v.dtype))
    # A coordinate-only deterministic decoder must return one distribution
    # at the identical points. Correct independent targets are incompatible.
    assert torch.equal(ev.xyz[0],ev.xyz[1])
    assert not torch.equal(weights[0],weights[3])
    with pytest.raises(ValueError,match="ADDRESS_OR_BUDGET"):
        measure_native_edge_events_v1(w,lattice_xyz=grid,edges=edge,max_pairs=2)


def test_native_edge_event_coplanar_boundary_endpoint_and_empty_are_not_conflated():
    from models.rss_vnext.native_face_layer_truth_v1 import measure_native_edge_events_v1
    v=torch.tensor([[-.4,-.4,0.],[.4,-.4,0.],[0.,.4,0.]],dtype=torch.float64)
    w=NativeFaceLayerSamplesV1(v,torch.tensor([[0,1,2]]),torch.tensor([1]),
        torch.tensor([0]),torch.tensor([0]),torch.full((1,3),1/3,dtype=v.dtype),
        "a"*64,"b"*64)
    grid=torch.tensor([[-.1,0.,0.],[.1,0.,0.],
        [0.,-.4,-1.],[0.,-.4,1.],[0.,0.,0.],[0.,0.,1.],
        [.8,.8,-1.],[.8,.8,1.]],dtype=v.dtype)
    ev=measure_native_edge_events_v1(w,lattice_xyz=grid,
        edges=torch.tensor([[0,1],[2,3],[4,5],[6,7]]))
    assert ev.ambiguous_edges.tolist()==[True,True,True,False]
    assert not len(ev.t)


def test_native_tet_patch_oracle_finds_interior_and_face_only_surfaces_without_edge_events():
    from models.rss_vnext.native_face_layer_truth_v1 import (
        measure_native_tet_patches_v1,measure_native_edge_events_v1)
    # An entirely interior patch and a patch crossing a tet FACE but
    # no tet EDGE. Both are invisible to the edge-only event list.
    v=torch.tensor([[.1,.1,.1],[.2,.1,.1],[.1,.2,.1],
                    [.2,.2,-.1],[.4,.2,.1],[.2,.4,.1]],dtype=torch.float64)
    w=NativeFaceLayerSamplesV1(v,torch.arange(6).reshape(2,3),
        torch.tensor([1,2]),torch.tensor([4,9]),torch.arange(2),
        torch.full((2,3),1/3,dtype=v.dtype),"a"*64,"b"*64)
    grid=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],dtype=v.dtype)
    e=torch.tensor([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
    ev=measure_native_edge_events_v1(w,lattice_xyz=grid,edges=e)
    assert len(ev.t)==0 and not bool(ev.ambiguous_edges.any())
    p=measure_native_tet_patches_v1(w,lattice_xyz=grid,tets=torch.tensor([[0,1,2,3]]))
    assert p.face_ids.tolist()==[0,1]
    assert p.component_ids.tolist()==[4,9]
    assert p.offsets.tolist()==[0,3,7]
    assert p.strict_edge_vertices.tolist()==[0,0]
    assert not bool(p.ambiguous_tets.any())
    torch.testing.assert_close(p.area[0],torch.tensor(.005,dtype=v.dtype))
    for i in range(2):
        sl=slice(int(p.offsets[i]),int(p.offsets[i+1]))
        torch.testing.assert_close(p.xyz[sl],p.barycentric[sl]@v[w.faces[i]])
        torch.testing.assert_close(p.xyz[sl],p.tet_barycentric[sl]@grid)
    # Cell orientation / vertex order is not geometric information.
    rev=measure_native_tet_patches_v1(w,lattice_xyz=grid,tets=torch.tensor([[3,1,0,2]]))
    torch.testing.assert_close(p.area,rev.area)
    assert rev.component_ids.tolist()==p.component_ids.tolist()


def test_native_tet_patch_coplanar_and_ill_conditioned_cells_hold():
    from models.rss_vnext.native_face_layer_truth_v1 import measure_native_tet_patches_v1
    v=torch.tensor([[.1,.1,0.],[.2,.1,0.],[.1,.2,0.]],dtype=torch.float64)
    w=NativeFaceLayerSamplesV1(v,torch.tensor([[0,1,2]]),torch.tensor([1]),
        torch.tensor([0]),torch.tensor([0]),torch.full((1,3),1/3,dtype=v.dtype),"a"*64,"b"*64)
    grid=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],dtype=v.dtype)
    tet=torch.tensor([[0,1,2,3]])
    p=measure_native_tet_patches_v1(w,lattice_xyz=grid,tets=tet)
    assert p.ambiguous_tets.tolist()==[True] and len(p.area)==1
    bad=grid.clone();bad[3]=torch.tensor([.2,.2,0.])
    with pytest.raises(ValueError,match="ILL_CONDITIONED_CELL"):
        measure_native_tet_patches_v1(w,lattice_xyz=bad,tets=tet)
    with pytest.raises(ValueError,match="DUPLICATE_CELL"):
        measure_native_tet_patches_v1(w,lattice_xyz=grid,tets=tet.repeat(2,1))


def test_native_subdivision_skin_moments_prove_noncommutation_and_exact_replay():
    from models.rss_vnext.native_face_layer_truth_v1 import audit_native_subdivision_skin_v1
    d=torch.float64
    x=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]],dtype=d)
    w=torch.tensor([[[1.,0.],[0.,1.],[1.,0.]]],dtype=d,requires_grad=True)
    b=torch.tensor([[.25,.5,.25]],dtype=d)
    t=torch.eye(4,dtype=d).repeat(2,2,1,1)
    t[1,1,:3,:3]=torch.diag(torch.tensor([-1.,-1.,1.],dtype=d))
    a=audit_native_subdivision_skin_v1(corner_xyz=x,corner_weights=w,barycentric=b,transforms=t)
    torch.testing.assert_close(a.weights,torch.tensor([[.5,.5]],dtype=d))
    torch.testing.assert_close(a.exact_posed_xyz[1,0],torch.tensor([-.5,.25,0.],dtype=d))
    torch.testing.assert_close(a.conventional_posed_xyz[1,0],torch.zeros(3,dtype=d))
    h=torch.cat((x,torch.ones_like(x[...,:1])),dim=-1)
    posed=torch.einsum("qij,pjlk,qik->pqil",w,t[...,:3,:],h)
    torch.testing.assert_close(a.exact_posed_xyz,torch.einsum("qi,pqil->pql",b,posed))
    torch.testing.assert_close(a.exact_posed_xyz[0],a.conventional_posed_xyz[0])
    torch.testing.assert_close(a.moment_residual.sum(1),torch.zeros(1,4,dtype=d))
    a.exact_posed_xyz.square().sum().backward()
    assert w.grad.abs().sum()>0
    rigid=w.detach()[:,:1].expand_as(w)
    same=audit_native_subdivision_skin_v1(corner_xyz=x,corner_weights=rigid,barycentric=b,transforms=t)
    torch.testing.assert_close(same.exact_posed_xyz,same.conventional_posed_xyz)
    torch.testing.assert_close(same.moment_residual,torch.zeros_like(same.moment_residual))


def test_native_tet_patch_groups_join_only_qualified_shared_edge_inside_cell():
    from models.rss_vnext.native_face_layer_truth_v1 import measure_native_tet_patches_v1
    d=torch.float64
    # Split render vertices along a native geometric seam. Existing
    # independently qualified incidence may join their clipped fragments.
    v=torch.tensor([[.1,.1,.1],[.3,.1,.1],[.1,.3,.1],
                    [.3,.1,.1],[.1,.1,.1],[.1,.1,.3]],dtype=d)
    f=torch.arange(6).reshape(2,3)
    raw=NativeFaceLayerSamplesV1(v,f,torch.tensor([1,1]),torch.tensor([4,4]),
        torch.arange(2),torch.full((2,3),1/3,dtype=d),"a"*64,"b"*64)
    grid=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],dtype=d)
    tets=torch.tensor([[0,1,2,3]])
    p=measure_native_tet_patches_v1(raw,lattice_xyz=grid,tets=tets)
    assert p.patch_group_ids.tolist()==[0,1] and not len(p.patch_adjacency)
    qualified=replace(raw,incidence_vertex_representatives=torch.tensor([0,1,2,1,0,5]),
                      incidence_evidence_sha256="c"*64)
    p=measure_native_tet_patches_v1(qualified,lattice_xyz=grid,tets=tets)
    assert p.patch_group_ids.tolist()==[0,0] and p.patch_adjacency.tolist()==[[0,1]]
    assert not bool(p.ambiguous_tets.any())
    # The raw face and corner domain remains intact.
    assert p.face_ids.tolist()==[0,1]
    torch.testing.assert_close(p.xyz,v)
    # Geometric incidence cannot override the per-layer assembly boundary.
    p=measure_native_tet_patches_v1(replace(qualified,face_layer_ids=torch.tensor([1,2])),
                                    lattice_xyz=grid,tets=tets)
    assert p.patch_group_ids.tolist()==[0,1] and not len(p.patch_adjacency)


def test_same_global_component_can_have_disconnected_local_tet_patches():
    from models.rss_vnext.native_face_layer_truth_v1 import measure_native_tet_patches_v1
    d=torch.float64
    # Two triangles share an indexed edge, so are one connected component,
    # but that edge lies entirely outside the tetrahedron. Their local
    # positive-area intersections are disconnected.
    v=torch.tensor([[1.,.1,.1],[1.,.8,.1],[.1,.1,.1],[.1,.1,.3]],dtype=d)
    f=torch.tensor([[0,1,2],[1,0,3]])
    w=NativeFaceLayerSamplesV1(v,f,torch.tensor([1,1]),torch.tensor([4,4]),
        torch.arange(2),torch.full((2,3),1/3,dtype=d),"a"*64,"b"*64)
    grid=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],dtype=d)
    p=measure_native_tet_patches_v1(w,lattice_xyz=grid,tets=torch.tensor([[0,1,2,3]]))
    assert p.component_ids.tolist()==[4,4]
    assert bool((p.area>0).all())
    assert p.patch_group_ids.tolist()==[0,1] and not len(p.patch_adjacency)
    assert not bool(p.ambiguous_tets.any())


def test_nonmanifold_clipped_edge_group_abstains_instead_of_connecting_all_sheets():
    from models.rss_vnext.native_face_layer_truth_v1 import measure_native_tet_patches_v1
    d=torch.float64
    v=torch.tensor([[.1,.1,.1],[.3,.1,.1],[.1,.3,.1],[.1,.1,.3],[.1,.2,.2]],dtype=d)
    f=torch.tensor([[0,1,2],[1,0,3],[0,1,4]])
    w=NativeFaceLayerSamplesV1(v,f,torch.ones(3,dtype=torch.long),torch.full((3,),4,dtype=torch.long),
        torch.arange(3),torch.full((3,3),1/3,dtype=d),"a"*64,"b"*64)
    grid=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],dtype=d)
    p=measure_native_tet_patches_v1(w,lattice_xyz=grid,tets=torch.tensor([[0,1,2,3]]))
    assert p.ambiguous_tets.tolist()==[True]
    assert p.patch_group_ids.tolist()==[0,1,2] and not len(p.patch_adjacency)


def test_explicit_topology_targets_preserve_raw_identity_and_geometric_incidence():
    w=split_tetra()
    a=w.explicit_topology_targets_v1()
    assert a["vertex_count"]==12
    assert len(a["raw_edges"])==12 and len(a["incidence_edges"])==6
    assert torch.equal(a["oriented_faces"],w.faces)
    assert torch.equal(w.vertices[a["incidence_faces"]],w.vertices[w.faces])
    assert a["source_witness_sha256"]==w.receipt_sha256()


def test_sparse_explicit_edge_loss_equals_dense_when_complement_enumerated():
    from models.rss_vnext.surface_topology_context_v1 import (
        sample_explicit_non_edges_v1,balanced_sampled_explicit_edge_loss_v1,
        explicit_edge_pair_logits_v1)
    w=split_tetra()
    pos=w.explicit_topology_targets_v1()["raw_edges"]
    torch.manual_seed(3)
    e=torch.randn(12,8,dtype=torch.float64,requires_grad=True)
    a=balanced_sampled_explicit_edge_loss_v1(e,pos,negative_budget=1000,seed=0,chunk=7)
    pairs=torch.triu_indices(12,12,1).T
    truth=torch.isin(pairs[:,0]*12+pairs[:,1],pos[:,0]*12+pos[:,1])
    logits=explicit_edge_pair_logits_v1(e,pairs)
    b=.5*(torch.nn.functional.softplus(-logits[truth]).mean()+
          torch.nn.functional.softplus(logits[~truth]).mean())
    torch.testing.assert_close(a["loss"],b)
    ga=torch.autograd.grad(a["loss"],e,retain_graph=True)[0]
    gb=torch.autograd.grad(b,e)[0]
    torch.testing.assert_close(ga,gb,atol=1.e-12,rtol=0.)
    q=sample_explicit_non_edges_v1(vertex_count=12,positive_edges=pos,negative_budget=17,seed=3)
    assert len(q)==17 and bool((q[:,0]<q[:,1]).all())
    assert not bool(torch.isin(q[:,0]*12+q[:,1],pos[:,0]*12+pos[:,1]).any())
    assert torch.equal(q,sample_explicit_non_edges_v1(
        vertex_count=12,positive_edges=pos,negative_budget=17,seed=3))


def test_bounded_explicit_edge_retrieval_equals_exhaustive_and_holds_dense_domain():
    from models.rss_vnext.surface_topology_context_v1 import (
        bounded_explicit_edge_inference_v1,explicit_edge_pair_logits_v1)
    torch.manual_seed(19)
    e=torch.cat((torch.rand(64,3,dtype=torch.float64),.2*torch.rand(64,3,dtype=torch.float64)),dim=-1)
    p=torch.triu_indices(64,64,1).T
    expected=p[explicit_edge_pair_logits_v1(e,p)>0]
    got=bounded_explicit_edge_inference_v1(e,max_candidates=4096)
    assert torch.equal(expected,got)
    with pytest.raises(ValueError,match="BUDGET_HOLD"):
        bounded_explicit_edge_inference_v1(torch.zeros_like(e),max_candidates=64)
