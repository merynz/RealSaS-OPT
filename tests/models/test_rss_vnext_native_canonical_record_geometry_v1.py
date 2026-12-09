import pytest
import torch
from models.rss_vnext.material_canonical_frame_v1 import CanonicalProfileV1, SCALE_EDGES, calibrate_anatomical_frame_v1
from models.rss_vnext.native_canonical_record_geometry_v1 import NativeCanonicalRecordGeometryV1
from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
from models.rss_vnext.material_domain_v1 import MaterialDomainV1
from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1
from models.rss_vnext.surface_conditioning_measure_v1 import native_bone_surface_pool_v1


def fixture():
    p=CanonicalProfileV1.provisional_a()
    frame=calibrate_anatomical_frame_v1(p,p.xyz,torch.ones(19,dtype=torch.bool),
                                      torch.ones(len(SCALE_EDGES),dtype=torch.bool))
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=torch.tensor([[0,1,2]])
    w=NativeFaceLayerSamplesV1(x,f,torch.tensor([0]),torch.tensor([0]),torch.tensor([0]),
                              torch.tensor([[.25,.25,.5]]),"a"*64,"b"*64)
    skin=torch.ones(3,1)
    posed=torch.eye(4)[None]
    posed[0,0,3]=2.
    g=NativeCanonicalRecordGeometryV1(frame,posed,torch.eye(4)[None],
                                      x+torch.tensor([2.,0.,0.]),"c"*64)
    fields=g.receipt_fields(w,skin,manifest="d"*64,source_key="fixture")
    auth=dict(manifest="d"*64,source_key="fixture",registry={"fixture:native_canonical_geometry":fields})
    return w,skin,g,auth


def test_canonical_pose_partition_preserves_bind_and_faces():
    w,s,g,a=fixture()
    y,j,fr=g.admit(w,s,**a)
    torch.testing.assert_close(y,w.vertices.double()+torch.tensor([2.,0.,0.]))
    torch.testing.assert_close(j,torch.tensor([[2.,0.,0.]],dtype=torch.double))
    assert torch.equal(fr,torch.tensor([[1.,0.,0.,0.,1.,0.]],dtype=torch.double))
    p=MaterialRecordPolicyV1((0.,0.,0.),.5,4,"ANATOMICAL_REFERENCE_V1")
    t=MaterialDomainV1.native_record_targets_v1(w,policy=p,canonical_xyz=y)
    assert int(t.record_cells[:,0].min())==4
    assert torch.equal(t.restore_faces(),w.faces)
    assert float(w.vertices[:,0].min())==0.
    with pytest.raises(ValueError,match="COORDINATE_AUTHORITY"):
        MaterialDomainV1.native_record_targets_v1(w,policy=p)
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        g.admit(w,s,**dict(a,registry={}))


def test_bind_area_canonical_centroid_and_drift():
    from dataclasses import replace
    w,s,g,a=fixture()
    y,_,_=g.admit(w,s,**a)
    pool=native_bone_surface_pool_v1(witness=w,vertex_features=torch.ones(3,2),
                                    vertex_weights=s,centroid_xyz=y)
    torch.testing.assert_close(pool["total_area"],torch.tensor(.5,dtype=torch.double))
    torch.testing.assert_close(pool["centroid"],y.mean(0)[None])
    wrong=replace(g,observed_reference_xyz=g.observed_reference_xyz+1.)
    with pytest.raises(ValueError,match="INDEPENDENT_REPLAY"):
        wrong.evaluate(w,s)


def test_public_behavior_objective_does_not_suppress_grad(monkeypatch):
    from models.rss_vnext import native_material_training_v1 as training
    from models.rss_vnext.unified_character_model import RSSvNextUnifiedCharacterModel
    x=torch.tensor(2.,requires_grad=True)
    monkeypatch.setattr(training,"record_behavior_edit_objective_v1",
                        lambda *args,**kwargs: x.square())
    result=RSSvNextUnifiedCharacterModel.record_behavior_edit_objective_v1(None,None,None,None,None)
    result.backward()
    assert x.grad.item()==4.


@pytest.mark.parametrize("native_only_graph",[False,True])
def test_actual_record_encoder_and_objective_use_canonical_coordinates(native_only_graph):
    w,s,g,a=fixture()
    policy=MaterialRecordPolicyV1((0.,0.,0.),.5,4,"ANATOMICAL_REFERENCE_V1")
    domain=MaterialDomainV1(width=16,latent_width=8,heads=2,pool_tokens=2,layers=1,
        axis_width=16,axis_surface_tokens=2,role_count=19,vertex_cap=32,joint_cap=8,
        plane_channels=4,record_policy=policy,record_code_width=8,
        native_only_graph=native_only_graph)
    kwargs=dict(witness=w,skin=s,joint_xyz=torch.zeros(1,3),
        parents=torch.tensor([-1]),role_ids=torch.tensor([0]),
        frames=torch.tensor([[1.,0.,0.,0.,1.,0.]]),dof=torch.zeros(1,9))
    z,targets=domain.encode_native_records_v1(canonical=g,canonical_authority=a,**kwargs)
    torch.testing.assert_close(z.articulation[0,:,:3],torch.tensor([[2.,0.,0.]]))
    assert int(targets.record_cells[:,0].min())==4
    out,terms=domain.native_record_objective_v1(z,targets,w,negative_budget=32,seed=0,
                                               canonical=g,canonical_authority=a,skin=s)
    assert out.xyz.shape==(1,3,3)
    assert bool(torch.isfinite(terms["position"]))
    expected=((out.xyz[0]-(w.vertices+torch.tensor([2.,0.,0.])))**2).mean()
    torch.testing.assert_close(terms["position"],expected)
    terms["position"].backward()
    assert domain.record_codec.xyz_head.weight.grad is not None
    assert bool(torch.isfinite(domain.record_codec.xyz_head.weight.grad).all())
    with pytest.raises(ValueError,match="COORDINATE_AUTHORITY"):
        domain.encode_native_records_v1(**kwargs)


def test_factory_reference_candidate_binds_program_but_cannot_admit_itself():
    from tools.truth_foundry.native_reference_geometry_candidate_v1 import (
        build_native_reference_geometry_candidate_v1,
    )
    w,skin,g,auth=fixture()
    local=g.posed_global.double().numpy()
    inputs=dict(node_ids=[23],parent_ids=[-1],source_local=local,
        independent_default_world=local.copy(),palette_node_ids=[23],edits=[],
        source_asset_sha256=w.source_asset_sha256,
        profile_sha256=g.frame.profile_sha256,frame_sha256=g.frame.sha256())
    kw=dict(scene_program_inputs=inputs,frame=g.frame,witness=w,native_skin=skin,
        inverse_bind=g.inverse_bind,native_skin_node_ids=[23],
        native_joint_order_sha256=g.native_joint_order_sha256,
        independent_reference_world=g.posed_global,
        independent_reference_xyz=g.observed_reference_xyz)
    candidate,report=build_native_reference_geometry_candidate_v1(**kw)
    assert report["teacher_admission"] is False
    assert report["program_sha256"]==candidate.reference_program_sha256
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        candidate.admit(w,skin,**auth)  # old receipt lacks reference program
    with pytest.raises(ValueError,match="PALETTE_ORDER_HOLD"):
        build_native_reference_geometry_candidate_v1(**{**kw,"native_skin_node_ids":[24]})
    with pytest.raises(ValueError,match="INDEPENDENT_REPLAY"):
        build_native_reference_geometry_candidate_v1(**{**kw,
            "independent_reference_xyz":g.observed_reference_xyz+1})


def test_reference_distortion_same_native_faces_and_review_limits():
    from tools.truth_foundry.native_reference_surface_distortion_v1 import (
        measure_reference_surface_distortion_v1,verify_reference_surface_review_v1)
    w,s,g,a=fixture()
    def measure(x):return measure_reference_surface_distortion_v1(w,x,reference_program_sha256="b"*64)
    r=measure(g.observed_reference_xyz)
    assert r["actor"]["source_area_coverage"]==1.
    assert r["actor"]["min_stretch_q01"]==1.
    assert r["actor"]["max_stretch_q99"]==1.
    assert r["actor"]["area_below_half_stretch"]==0.
    assert not r["teacher_admission"]
    y=w.vertices.double()*torch.tensor([3.,.25,1.],dtype=torch.double)
    t=measure(y)
    assert t["actor"]["min_stretch_q01"]==.25
    assert t["actor"]["max_stretch_q99"]==3.
    assert t["actor"]["area_ratio_q01"]==.75
    assert t["actor"]["area_below_half_stretch"]==1.
    assert t["actor"]["area_above_double_stretch"]==1.
    rotated=y[:,[1,2,0]]+5.
    z=measure(rotated)
    assert t["actor"]==z["actor"]
    collapsed=measure(w.vertices.double()*torch.tensor([1.,0.,1.]))
    assert collapsed["actor"]["area_near_rank_loss"]==1.
    limits=dict(min_source_area_coverage=1.,max_area_below_half_stretch=.01,
        max_area_above_double_stretch=.01,max_area_near_rank_loss=0.)
    review=dict(schema="BUSTED.ReferenceSurfaceQualityReview.v1",
        metric_identity_sha256=r["identity_sha256"],independently_reviewed=True,
        policy_sha256="c"*64,evidence_sha256="d"*64,
        actor_limits=limits,component_limits={"0":limits})
    assert verify_reference_surface_review_v1(r,review)
    with pytest.raises(ValueError,match="REVIEW_HOLD"):
        verify_reference_surface_review_v1(t,review)
    with pytest.raises(ValueError,match="LIMIT_HOLD"):
        verify_reference_surface_review_v1(t,dict(review,metric_identity_sha256=t["identity_sha256"]))
    with pytest.raises(ValueError,match="REVIEW_HOLD"):
        verify_reference_surface_review_v1(r,dict(review,component_limits={}))


def test_v8_native_record_forest_and_joint_permutation_preserve_actor_addresses():
    from dataclasses import replace
    from models.rss_vnext.material_record_pose_v1 import (
        predicted_canonical_skin_matrices_v1,bind_to_canonical_v1)
    torch.manual_seed(109)
    w,_,g,auth=fixture()
    policy=MaterialRecordPolicyV1((0.,0.,0.),.5,4,"ANATOMICAL_REFERENCE_V1")
    domain=MaterialDomainV1(width=16,latent_width=8,heads=2,pool_tokens=2,layers=1,
        axis_width=16,axis_surface_tokens=2,role_count=19,vertex_cap=32,joint_cap=8,
        plane_channels=4,record_policy=policy,record_code_width=8).eval()
    # Two disjoint two-joint trees. First root has no direct skin mass
    # but its descendant carries mass; second tree influences another corner.
    parents=torch.tensor([-1,0,-1,2])
    pivots=torch.tensor([[0.,0.,0.],[0.,.5,0.],[1.,0.,0.],[1.,.5,0.]])
    skin=torch.tensor([[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,.25,0.,.75]])
    basis=torch.tensor([[1.,0.,0.,0.,1.,0.]]).repeat(4,1)
    bind=torch.eye(4).repeat(4,1,1);bind[:,:3,3]=pivots
    delta=torch.tensor([[.25,0.,0.],[0.,0.,0.],[-.25,0.,0.],[0.,0.,0.]])
    matrices=predicted_canonical_skin_matrices_v1(pivots,tuple(parents.tolist()),basis,delta)
    ref=bind_to_canonical_v1(w.vertices,skin,matrices)
    g=replace(g,posed_global=matrices@bind,inverse_bind=torch.linalg.inv(bind),observed_reference_xyz=ref)
    roles=torch.tensor([0,1,-1,-1]);dof=torch.zeros(4,9)
    def encode(g,skin,parents,roles,perm):
        fields=g.receipt_fields(w,skin,manifest=auth["manifest"],source_key=auth["source_key"])
        authority=dict(auth,registry={"fixture:native_canonical_geometry":fields})
        return domain.encode_native_records_v1(witness=w,skin=skin,joint_xyz=pivots[perm],
            parents=parents,role_ids=roles,frames=basis[perm],dof=dof[perm],
            canonical=g,canonical_authority=authority)
    z,targets=encode(g,skin,parents,roles,torch.arange(4))
    assert z.articulation.shape[1]==4
    assert torch.equal(targets.restore_faces(),w.faces)
    torch.testing.assert_close(z.articulation[0,:,:3],g.frame.to_anatomical(g.posed_global[:,:3,3]).float())
    torch.testing.assert_close(ref,w.vertices+skin@delta[torch.tensor([0,0,2,2])])
    # Deliberately put children before parents: the native encoder is a set
    # encoder, not a causal sequence parser. AXIS separately validates its
    # topologically ordered event addresses.
    p=torch.tensor([3,1,0,2]);ip=p.argsort()
    pp=parents[p];pp=torch.where(pp<0,pp,ip[pp.clamp_min(0)])
    gp=replace(g,posed_global=g.posed_global[p],inverse_bind=g.inverse_bind[p],
               native_joint_order_sha256="f"*64)
    zp,tp=encode(gp,skin[:,p],pp,roles[p],p)
    assert torch.equal(zp.surface.cells,z.surface.cells)
    torch.testing.assert_close(zp.surface.codes,z.surface.codes,rtol=2e-4,atol=3e-5)
    torch.testing.assert_close(zp.articulation,z.articulation[:,p],rtol=2e-4,atol=3e-5)
    assert torch.equal(tp.restore_faces(),targets.restore_faces())
    z.articulation.square().mean().backward()
    assert domain.joint_graph.weight.grad is not None
    assert torch.isfinite(domain.joint_graph.weight.grad).all()
    # A root plus a disconnected two-cycle is not a forest.
    with pytest.raises(ValueError,match="PARENT_CYCLE"):
        encode(g,skin,torch.tensor([-1,2,1,-1]),roles,torch.arange(4))


def test_legacy_native_encoder_still_requires_single_root_and_rejects_cycles():
    w,_,_,_=fixture()
    domain=MaterialDomainV1(width=16,latent_width=8,heads=2,pool_tokens=2,layers=1,
        axis_width=16,axis_surface_tokens=2,role_count=19,vertex_cap=32,joint_cap=8,plane_channels=4)
    kwargs=dict(witness=w,skin=torch.full((3,4),.25),joint_xyz=torch.zeros(4,3),
        role_ids=torch.full((4,),-1,dtype=torch.long),
        frames=torch.tensor([[1.,0.,0.,0.,1.,0.]]).repeat(4,1),dof=torch.zeros(4,9))
    with pytest.raises(ValueError,match="MATERIAL_NATIVE_ENCODER_DOMAIN"):
        domain.encode_native(parents=torch.tensor([-1,0,-1,2]),**kwargs)
    with pytest.raises(ValueError,match="PARENT_CYCLE"):
        domain.encode_native(parents=torch.tensor([-1,2,1,0]),**kwargs)
    z=domain.encode_native(parents=torch.tensor([-1,0,0,2]),**kwargs)
    assert z.articulation.shape[1]==4
