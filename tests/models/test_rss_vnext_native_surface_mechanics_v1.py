"""Focused CPU operator and integration tests. Small profiles are not a
production training qualification. No downloaded/private data required.
"""
import math
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from models.axis.rig_program_model_v6 import (
    AXISRigProgramModelV6, AXISRigProgramConfigV6, AXISSequenceV6,
    RigProgramEventV6, RigTokenKindV6,
)
from models.rss_vnext.humanoid_body_template_alignment_v1 import (
    HumanoidBodyTemplateV1, HumanoidBodyTemplateAlignerV1, template_identity_v1,
)
from models.rss_vnext.humanoid_semantic_auxiliary_v1 import (
    HumanoidAuxiliarySemanticFieldV1, humanoid_taxonomy_sha256_v1,
)
from models.rss_vnext.humanoid_label_aware_grounding_v1 import HumanoidLabelAwareAuxiliaryGrounderV1
from models.rss_vnext.reference_slrm_field_v1 import ReferenceMeshFieldV1
from models.rss_vnext.native_surface_autoencoder_v1 import (
    NativeSurfaceConfig, NativeSurfaceAutoencoder, SurfaceDecode,
    mesh_edges, fan_targets, assemble_surface, balanced_edge_loss, edge_logits,
    vae_loss, log_sinkhorn, sample_native_surface,
)
from models.rss_vnext.native_surface_flow_v1 import (
    FlowConfig, SurfaceLatentFlow, OccupancyVoxelVAE, ScaffoldFlow,
    exact_slot_targets, grid_xyz, scalar_embed,
)
from models.rss_vnext.native_fan_partition_v1 import partition_native_fans
from models.rss_vnext.native_skin_query_v1 import (
    SkinQueryConfig, NativePointBoneSkin, native_surface_queries, linear_blend_deform, native_geodesic_context, indexed_triangle_pose_replay,
)
from models.rss_vnext.native_surface_mechanics_v1 import (
    NativeSurfaceMechanics, NativeAxisBridge, SurfaceFrame,
)


def config(**kw):
    args=dict(width=32,heads=4,latent=32,edge_dim=4,face_dim=24,
              graph_pairs=1,trunk_blocks=1,branch_blocks=1,
              voxel_resolution=8,surface_samples=32,edge_chunk=2,
              fourier_bands=3)
    args.update(kw)
    return NativeSurfaceConfig(**args)


def two_sheets():
    xyz=torch.tensor([[-.5,-.5,0.],[.5,-.5,0.],[0.,.5,0.]]).repeat(2,1)
    # Intentionally coincident geometry but two distinct indexed triangles.
    faces=torch.tensor([[0,1,2],[3,4,5]])
    samples=torch.cat((xyz,torch.tensor([[0.,0.,1.]]).repeat(len(xyz),1)),1)
    return xyz,faces,samples


def test_reference_defaults():
    c=NativeSurfaceConfig()
    assert (c.width,c.heads,c.latent,c.edge_dim,c.face_dim)==(1024,16,32,16,16)
    assert (c.graph_pairs,c.trunk_blocks,c.branch_blocks,c.voxel_resolution,c.surface_samples,c.sinkhorn_steps)==(6,12,4,256,204800,10)


def test_analytic_open_coincident_sheets_not_welded():
    xyz,faces,_=two_sheets()
    m=NativeSurfaceAutoencoder(config())
    # Two disjoint K3 graphs via the signed difference of squared distances.
    theta=torch.arange(3)*2*math.pi/3
    temporal=torch.stack((theta.cos(),theta.sin(),torch.zeros(3),torch.zeros(3)),1).repeat(2,1)
    spatial=torch.zeros(6,4)
    spatial[3:,0]=10
    edge=torch.cat((spatial,temporal),1)
    face=torch.zeros(6,3,m.cfg.face_dim)
    null=torch.zeros_like(m.null_face)
    k=0
    for roots,nb,tgt in fan_targets(faces,len(xyz)).groups.values():
        for i,neighbors,targets in zip(roots.tolist(),nb.tolist(),tgt.tolist()):
            for p,q in zip(neighbors,[neighbors[a] for a in targets]):
                face[i,0,k]=3.
                if p==len(xyz):null[1,k]=3.
                else:face[p,1,k]=3.
                if q==len(xyz):null[2,k]=3.
                else:face[q,2,k]=3.
                k+=1
    with torch.no_grad():m.null_face.copy_(null)
    out=assemble_surface(m,SurfaceDecode(xyz,edge,face,torch.zeros(6,32)))
    assert torch.equal(out["vertices"],xyz)
    assert torch.equal(out["faces"],faces)
    assert torch.equal(out["realized_edges"],mesh_edges(faces))
    assert len(out["predicted_edges"])==6


def test_closed_and_multifan_contract():
    f=torch.tensor([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
    t=fan_targets(f,4)
    assert list(t.groups)==[4]
    assert bool((t.groups[4][2][:,-1]==3).all())
    with pytest.raises(ValueError,match="NONMANIFOLD"):
        fan_targets(torch.tensor([[0,1,2],[0,3,4]]),5)


def test_block_edge_loss_matches_dense_and_gradients():
    torch.manual_seed(4)
    e=torch.randn(6,8,requires_grad=True)
    _,f,_=two_sheets()
    pos=mesh_edges(f)
    a=edge_logits(e,e)
    upper=torch.triu(torch.ones_like(a,dtype=torch.bool),diagonal=1)
    truth=torch.zeros_like(upper)
    truth[pos[:,0],pos[:,1]]=True
    dense=(F.softplus(-a[truth]).mean()+F.softplus(a[upper&~truth]).mean())/2
    block=balanced_edge_loss(e,pos,2)
    torch.testing.assert_close(dense,block)
    gd=torch.autograd.grad(dense,e,retain_graph=True)[0]
    gb=torch.autograd.grad(block,e)[0]
    torch.testing.assert_close(gd,gb,atol=1.e-6,rtol=1.e-5)


def test_autoencoder_actual_backward_and_set_permutation():
    torch.manual_seed(5)
    xyz,faces,samples=two_sheets()
    model=NativeSurfaceAutoencoder(config(),rig_dim=16)
    rig=torch.randn(3,16,requires_grad=True)
    z,out=model(xyz,faces,samples,rig)
    losses=vae_loss(model,out,xyz,faces)
    losses["loss"].backward()
    assert model.graph[0].qkv.weight.grad.abs().sum()>0
    assert model.edge_head[-1].weight.grad.abs().sum()>0
    assert model.face_head[-1].weight.grad.abs().sum()>0
    assert rig.grad.abs().sum()>0
    p=torch.tensor([3,1,5,0,2,4])
    other=model.decode(z.detach()[p],rig.detach())
    torch.testing.assert_close(other.xyz,out.xyz.detach()[p],atol=1.e-5,rtol=1.e-5)
    torch.testing.assert_close(other.edge,out.edge.detach()[p],atol=1.e-5,rtol=1.e-5)
    torch.testing.assert_close(other.face,out.face.detach()[p],atol=1.e-5,rtol=1.e-5)


def test_voxel_vae_and_both_flows():
    vae=OccupancyVoxelVAE((4,8,8),resolution=8)
    occ=torch.zeros(1,1,8,8,8)
    occ[:,:,2:6,2:6,3]=1
    v=vae.loss(occ)
    assert v["logits"].shape==occ.shape
    v["loss"].backward()
    assert vae.posterior.weight.grad is not None
    mean,_=vae.encode(occ)
    assert mean.shape==(1,8,2,2,2)
    stage1=ScaffoldFlow(12,width=32,layers=1,heads=4,time_dim=16)
    m=mean[0].permute(1,2,3,0).reshape(-1,8)
    img=torch.randn(4,12)
    y=stage1(m,grid_xyz(2,m.device,m.dtype),torch.tensor(.5),img)
    assert y.shape==m.shape
    fc=FlowConfig(width=32,heads=4,layers=2,max_slots=16,padding_ratio=.5,time_dim=16)
    flow=SurfaceLatentFlow(fc,12,249)
    x,_,_=two_sheets()
    z=torch.randn(6,32)
    target=exact_slot_targets(z,x,8,max_cost_elements=128)
    assert len(torch.unique(target.vertex_to_slot))==6
    assert (target.clean[:,-1]>0).sum()==6
    torch.testing.assert_close(target.clean[target.vertex_to_slot,:-1],z)
    vox=torch.randn(8,249)
    vpos=grid_xyz(2,vox.device,vox.dtype)
    ipos=torch.randn(4,3)
    loss=flow.loss(target,image=img,image_xyz=ipos,voxel=vox,voxel_xyz=vpos,
                   generator=torch.Generator().manual_seed(3))
    loss.backward()
    assert flow.out[-1].weight.grad.abs().sum()>0
    generated=flow.generate(8,image=img,image_xyz=ipos,voxel=vox,voxel_xyz=vpos,
                             steps=2,guidance=2,generator=torch.Generator().manual_seed(8))
    assert generated["existence"].shape==(8,)
    assert generated["latent"].shape[1]==32


def make_graph(*,generated_surface_readout=False):
    names=("root","spine")
    parents=(-1,0)
    joints=((0.,0.,0.),(0.,0.,.6))
    template=HumanoidBodyTemplateV1(names,parents,joints,template_identity_v1(names,parents,joints))
    align=HumanoidBodyTemplateAlignerV1(template=template,vertex_width=32,
                                        hidden_width=32,heads=4,layers=1)
    labels=("body","cape");kinds=("BODY","AUXILIARY")
    semantic=HumanoidAuxiliarySemanticFieldV1(vertex_width=32,hidden_width=32,
                 labels=labels,kinds=kinds,taxonomy_sha256=humanoid_taxonomy_sha256_v1(labels,kinds))
    ground=HumanoidLabelAwareAuxiliaryGrounderV1(hidden_width=32,heads=4)
    axis=AXISRigProgramModelV6(AXISRigProgramConfigV6(scene_dim=32,hidden_dim=32,
                 layers=1,heads=4,max_sequence_length=64,max_pointer_entities=16))
    from models.rss_vnext.latent_domain_readout_v1 import LatentDomainReadout
    readout=LatentDomainReadout(query_dim=32,surface_dim=32,
                     articulation_dim=16,width=32,heads=4) if generated_surface_readout else None
    bridge=NativeAxisBridge(axis=axis,body_aligner=align,semantic_aux=semantic,
                      grounder=ground,body_xyz_projection=nn.Linear(3,32,bias=False),
                      rig_dim=16,tokens_per_joint=1,generated_surface_readout=readout)
    model=NativeSurfaceMechanics(field=ReferenceMeshFieldV1(),axis_bridge=bridge,
             surface_cfg=config(),skin_cfg=SkinQueryConfig(width=32,context_width=24,
                 heads=4,layers=1,point_embed_dim=24,rig_dim=16),
             flow_cfg=FlowConfig(width=32,heads=4,layers=1,max_slots=16,
                 padding_ratio=.5,time_dim=16),image_dim=12,voxel_widths=(4,8,8),
                 voxel_resolution=8)
    # This is a wiring fixture only, not a learned occupancy result.
    with torch.no_grad():
        model.iris.support[-1].weight.zero_()
        model.iris.support[-1].bias.fill_(2.)
    seq=AXISSequenceV6.from_events([
        RigProgramEventV6(RigTokenKindV6.BOS),
        RigProgramEventV6(RigTokenKindV6.JOINT,coord_indices=(128,128,128),pointer_a=-1),
        RigProgramEventV6(RigTokenKindV6.JOINT,coord_indices=(128,128,204),pointer_a=0),
        RigProgramEventV6(RigTokenKindV6.EOS)],device=torch.device("cpu"))
    return model,seq


def test_h240_axis_native_query_graph_without_mesh_decoder(monkeypatch):
    torch.manual_seed(11)
    model,seq=make_graph()
    planes=torch.randn(1,3,80,4,4,requires_grad=True)
    ctx,ac=model.condition(planes,SurfaceFrame(),requested_auxiliary_labels=("cape",))
    assert ctx.voxel_tokens.shape==(8,249)
    rig=model.axis.teacher_forced(ac,seq)
    assert rig.bone_endpoints.shape==(2,2,3)
    xyz,faces,samples=two_sheets()
    z=model.tessa.encode(xyz,faces,samples)
    weights=torch.tensor([[1.,0.]]*3+[[0.,1.]]*3)
    query_faces=torch.tensor([0,1])
    bary=torch.tensor([[.2,.3,.5],[.2,.3,.5]])
    native=native_surface_queries(vertices=xyz,faces=faces,latent=z,vertex_weights=weights,
                                  face_indices=query_faces,barycentric=bary)
    torch.testing.assert_close(native.xyz[0],native.xyz[1])
    assert not torch.equal(native.weights[0],native.weights[1])
    bone=torch.tensor([[[0.,0.,0.],[0.,0.,.1]],[[0.,0.,0.],[0.,0.,.6]]])
    groups=torch.tensor([0,1])
    transforms=torch.eye(4).repeat(1,2,1,1)
    transforms[0,1,0,3]=.25
    posed=linear_blend_deform(native.xyz,native.weights,transforms[0])[None]
    def forbidden(*a,**kw):raise AssertionError("STUDENT_MESH_DECODER_USED")
    monkeypatch.setattr(model.tessa,"decode",forbidden)
    result=model.native_skin_objective(ctx,rig,xyz=xyz,faces=faces,z=z,weights=weights,
            query_faces=query_faces,barycentric=bary,native_bone_endpoints=bone,
            native_group_ids=groups,deformation_transforms=transforms,posed_queries=posed)
    torch.testing.assert_close(result["weights"].sum(-1),torch.ones(2))
    (result["skin"]+result["deformation"]).backward()
    assert model.tessa.to_latent[-1].weight.grad.abs().sum()>0
    assert model.mira.point.proj.weight.grad.abs().sum()>0
    assert planes.grad.abs().sum()>0
    assert model.tessa.xyz_head[-1].weight.grad is None
    assert model.tessa.edge_head[-1].weight.grad is None
    assert model.tessa.face_head[-1].weight.grad is None


def test_native_ae_and_flow_are_different_stages():
    model,seq=make_graph()
    planes=torch.randn(1,3,80,4,4)
    ctx,ac=model.condition(planes,SurfaceFrame())
    rig=model.axis.teacher_forced(ac,seq)
    xyz,faces,samples=two_sheets()
    target=torch.tensor([[1.,0.]]*3+[[0.,1.]]*3)
    report=model.native_autoencoder(ctx,rig,xyz=xyz,faces=faces,samples=samples,
            weights=target,query_faces=torch.tensor([0,1]),barycentric=torch.full((2,3),1/3),
            native_bone_endpoints=rig.bone_endpoints.detach(),native_group_ids=torch.tensor([0,1]))
    assert torch.isfinite(report["topology"]["loss"])
    assert torch.isfinite(report["skin"]["skin"])
    assert torch.isfinite(report["skin"]["vertex_skin"])
    assert report["skin"]["vertex_weights"].shape==target.shape
    img=torch.randn(4,12);ip=torch.randn(4,3)
    args=dict(z=report["latent"],xyz=report["vertices"],slot_count=8,image=img,image_xyz=ip,max_cost_elements=100)
    with pytest.raises(ValueError,match="FROZEN"):
        model.flow_objective(ctx,**args)
    groups=model.configure_flow_training(base_lr=1.e-4)
    assert [g["lr"] for g in groups]==[1.e-4,2.5e-5]
    assert not model.axis.training and not model.tessa.training and model.flow.training
    f=model.native_flow_training_objective(planes,SurfaceFrame(),teacher_sequence=seq,
             xyz=xyz,faces=faces,samples=samples,weights=target,slot_count=8,
             image=img,image_xyz=ip,max_cost_elements=100,generator=torch.Generator().manual_seed(8))
    f["loss"].backward()
    assert model.flow.out[-1].weight.grad.abs().sum()>0
    assert model.flow.rig.weight.grad is not None
    assert model.iris.voxel_vae.posterior.weight.grad is not None
    assert model.tessa.to_latent[-1].weight.grad is None
    assert not f["latent"].requires_grad


def test_surface_sampler_and_finite_default_time_embedding():
    xyz,faces,_=two_sheets()
    samples=sample_native_surface(xyz,faces,count=128,edge_fraction=.25,
                                  generator=torch.Generator().manual_seed(15))
    assert samples.shape==(128,6)
    torch.testing.assert_close(samples[:,3:],torch.tensor([[0.,0.,1.]]).expand(128,3))
    assert torch.isfinite(scalar_embed(torch.tensor(.5),256)).all()


def test_reciprocal_native_queries_and_components():
    xyz,faces,_=two_sheets()
    joints=torch.tensor([[0.,0.,0.],[0.,0.,.6]])
    ctx=native_geodesic_context(xyz,faces,joints,(-1,0),
                 query_faces=torch.tensor([0,1]),barycentric=torch.full((2,3),1/3))
    assert ctx["bone_geodesic"].shape==(2,2)
    assert len(torch.unique(ctx["component_ids"]))==2
    model=NativePointBoneSkin(SkinQueryConfig(width=32,context_width=24,heads=4,
          layers=1,point_embed_dim=24,rig_dim=16),reciprocal=True)
    q=torch.randn(2,32,requires_grad=True)
    result=model(xyz=xyz[::3],normals=torch.tensor([[0.,0.,1.]]).repeat(2,1),
        identity=q,carrier=torch.randn(2,240),surface_latent=torch.randn(6,32),
        surface_pos=xyz,rig_latent=torch.randn(2,16),rig_pos=joints,
        bone_endpoints=torch.stack((joints[[0,0]],joints),1),
        bone_group_ids=torch.tensor([0,1]),**ctx)
    assert len(model.reciprocal.coarse)==4 and len(model.reciprocal.fine)==8
    torch.testing.assert_close(result.weights.sum(-1),torch.ones(2))
    (-result.weights.diag().log().mean()).backward()
    assert q.grad is not None and q.grad.abs().sum()>0


def test_native_fan_split_preserves_face_corner_authority():
    f=torch.tensor([[0,1,2],[0,3,4]])
    result=partition_native_fans(f.numpy(),5)
    nf=torch.as_tensor(result["faces"])
    source=torch.as_tensor(result["source_vertex"])
    assert result["split_count"]==1
    assert len(source)==6
    assert torch.equal(source[nf],f)
    fan_targets(nf,len(source))
    xyz=torch.randn(5,3)
    w=torch.softmax(torch.randn(5,3),-1)
    pose=torch.randn(7,5,3)
    torch.testing.assert_close(xyz[source][nf],xyz[f],rtol=0,atol=0)
    torch.testing.assert_close(w[source][nf],w[f],rtol=0,atol=0)
    torch.testing.assert_close(pose[:,source][:,nf],pose[:,f],rtol=0,atol=0)


def test_indexed_pose_replay_not_point_lbs():
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    weights=torch.tensor([[1.,0.],[0.,1.],[1.,0.]],requires_grad=True)
    f=torch.tensor([[0,1,2]])
    bary=torch.full((1,3),1/3)
    t=torch.eye(4).repeat(1,2,1,1)
    t[0,1,:2,:2]=torch.tensor([[0.,-1.],[1.,0.]])
    expected=(linear_blend_deform(x,weights,t[0])[f]*bary[...,None]).sum(1)
    out=indexed_triangle_pose_replay(x,weights,t,f,bary)
    torch.testing.assert_close(out[0],expected)
    point=x[f].mean(1)
    naive=linear_blend_deform(point,weights[f].mean(1),t[0])
    assert (naive-expected).abs().max()>.1
    out.square().sum().backward()
    assert weights.grad is not None and weights.grad.abs().sum()>0


def test_native_mechanics_breaks_geometric_encoder_symmetry():
    torch.manual_seed(42)
    model,seq=make_graph()
    ctx,ac=model.condition(torch.randn(1,3,80,4,4),SurfaceFrame())
    rig=model.axis.teacher_forced(ac,seq)
    xyz,faces,samples=two_sheets()
    base=model.tessa.encode(xyz,faces,samples)
    torch.testing.assert_close(base[:3],base[3:],atol=1.e-5,rtol=1.e-5)
    weights=torch.tensor([[1.,0.]]*3+[[0.,1.]]*3)
    z=model.encode_mechanical_native(rig,xyz=xyz,faces=faces,samples=samples,weights=weights)
    assert (z[:3]-z[3:]).abs().max()>1.e-4
    z.square().mean().backward()
    assert model.tessa.native_mechanics_proj.weight.grad.abs().sum()>0


def test_native_autoencoder_integrates_fan_partition_and_preserves_corner_addresses():
    model,seq=make_graph()
    ctx,ac=model.condition(torch.randn(1,3,80,4,4),SurfaceFrame())
    rig=model.axis.teacher_forced(ac,seq)
    xyz=torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.],[-.5,0.,0.],[0.,-.5,0.]])
    faces=torch.tensor([[0,1,2],[0,3,4]])
    samples=sample_native_surface(xyz,faces,count=32,edge_fraction=.25)
    weights=torch.tensor([[1.,0.],[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
    report=model.native_autoencoder(ctx,rig,xyz=xyz,faces=faces,samples=samples,
            weights=weights,query_faces=torch.tensor([0,1]),barycentric=torch.full((2,3),1/3),
            native_bone_endpoints=rig.bone_endpoints.detach(),native_group_ids=torch.tensor([0,1]))
    assert report["split_count"]==1
    assert report["latent"].shape==(6,32)
    assert torch.equal(report["source_vertex"][report["faces"]],faces)
    torch.testing.assert_close(report["vertices"][report["faces"]],xyz[faces],rtol=0,atol=0)
    assert report["mechanical_attachment_admission"] is False
    (report["topology"]["loss"]+report["skin"]["skin"]).backward()
    assert model.tessa.native_mechanics_proj.weight.grad.abs().sum()>0


def test_ot_mechanical_tie_invariance_and_reference_voxel_statistics():
    from models.rss_vnext.native_surface_stage_policy_v1 import VoxelLatentStats
    torch.manual_seed(42)
    xyz,faces,_=two_sheets()
    z=torch.randn(6,32)
    r=exact_slot_targets(z,xyz,8,max_cost_elements=100)
    for i in range(5):
        p=torch.randperm(len(z))
        result=exact_slot_targets(z[p],xyz[p],8,max_cost_elements=100)
        torch.testing.assert_close(result.clean,r.clean,atol=0,rtol=0)
    x=torch.randn(4,8,2,2,2)
    stats=VoxelLatentStats.fit([x[:1],x[1:]])
    flat=x.movedim(1,-1).reshape(-1,8)
    torch.testing.assert_close(stats.restore(stats.standardize(flat)),flat)
    torch.testing.assert_close(stats.standardize(flat).std(0,unbiased=False),torch.ones(8))
    stage1=ScaffoldFlow(12,width=32,layers=1,heads=4,time_dim=16)
    p=grid_xyz(2,x.device,x.dtype)
    img=torch.randn(4,12)
    loss=stage1.loss(flat[:8],p,img,stats=stats,generator=torch.Generator().manual_seed(4))
    loss.backward()
    assert stage1.out[-1].weight.grad.abs().sum()>0
    assert stage1.generate(p,img,stats=stats,steps=2,guidance=2).shape==(8,8)


def test_stage2_rig_condition_is_used_and_required():
    fc=FlowConfig(width=32,heads=4,layers=2,max_slots=16,padding_ratio=.5,time_dim=16)
    flow=SurfaceLatentFlow(fc,12,249,rig_dim=16)
    x=torch.randn(8,33);p=torch.rand(8,3)*2-1
    rig=torch.randn(3,16)
    rp=torch.randn(3,3)
    # AdaLN gates are zero initialized by design. Set a nonzero gate only
    # for this operator fixture to measure conditioning sensitivity.
    with torch.no_grad():
        for block in flow.blocks:
            block.mod[-1].bias.fill_(.1)
    y=flow(x,p,torch.tensor(.5),rig=rig,rig_xyz=rp)
    u=flow(x,p,torch.tensor(.5),count=False)
    assert (y-u).abs().max()>1.e-5
    y.square().mean().backward()
    assert flow.rig.weight.grad.abs().sum()>0
    with pytest.raises(ValueError,match="RIG_CONTEXT_REQUIRED"):
        flow.generate(8,image=None,image_xyz=None,voxel=None,voxel_xyz=None,steps=2,guidance=1)


def test_native_maximal_bone_chain_domain_and_coarse_supervision():
    from models.rss_vnext.native_bone_chain_domain_v1 import bone_chain_ids,chain_distribution,chain_kl
    parents=(-1,0,1,1,2,3)
    groups=bone_chain_ids(parents)
    assert groups[0]!=groups[1]
    assert groups[1]!=groups[2] and groups[2]!=groups[3]
    assert groups[2]==groups[4] and groups[3]==groups[5]
    # A branch joint contributes its incoming edge to only one chain.
    w=torch.tensor([[0.,.1,.2,.3,.1,.3]])
    p=chain_distribution(w,groups)
    torch.testing.assert_close(p.sum(-1),torch.ones(1))
    torch.testing.assert_close(p[0,groups[2]],torch.tensor(.3))
    torch.testing.assert_close(p[0,groups[3]],torch.tensor(.6))
    logits=torch.randn(1,6,requires_grad=True)
    loss=chain_kl(logits.softmax(-1),w,groups)
    loss.backward()
    assert logits.grad.abs().sum()>0
    with pytest.raises(ValueError,match="DISCONNECTED"):
        bone_chain_ids((-1,2,1))

def test_native_axis_joint_memory_matches_existing_causal_address():
    torch.manual_seed(29)
    model,seq=make_graph()
    model.eval()
    planes=torch.randn(1,3,80,4,4)
    _,prior=model.condition(planes,SurfaceFrame())
    rig=model.axis.teacher_forced(prior,seq)
    ids=torch.where(rig.sequence.attention_mask[0].bool()&
                    (rig.sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)))[0]
    expected=model.axis.joint_projection(rig.logits["hidden"][0,ids-1])
    torch.testing.assert_close(rig.rig_latent[-len(ids):],expected)
    # Verify the exact causal rows, independently of a coincidental equality
    # in the model output: use a known row-coded hidden tensor.
    hidden=torch.arange(rig.logits["hidden"].numel(),dtype=planes.dtype).reshape_as(rig.logits["hidden"])
    actual=model.axis._complete(prior,rig.sequence,{"hidden":hidden})
    torch.testing.assert_close(actual.rig_latent[-len(ids):],
                               model.axis.joint_projection(hidden[0,ids-1]))
    assert not torch.allclose(actual.rig_latent[-len(ids):],
                              model.axis.joint_projection(hidden[0,ids]))


def test_generated_surface_conditioning_reuses_existing_graph(monkeypatch):
    torch.manual_seed(29)
    model,_=make_graph(generated_surface_readout=True)
    model.eval()
    # Fixture existence policy only; this is not a qualified generator.
    with torch.no_grad():
        model.flow.out[-1].weight[-1].zero_()
        model.flow.out[-1].bias[-1].fill_(-4.)
    planes=torch.randn(1,3,80,4,4,requires_grad=True)
    image=torch.randn(4,12); image_xyz=torch.randn(4,3)
    def forbidden(*a,**kw):raise AssertionError("FINAL_DECODER_OR_TEACHER_USED")
    monkeypatch.setattr(model.axis,"teacher_forced",forbidden)
    monkeypatch.setattr(model.axis,"generate",forbidden)
    monkeypatch.setattr(model.tessa,"decode",forbidden)
    calls=[]
    hook=model.axis.body.register_forward_hook(lambda *a:calls.append(1))
    try:
        ctx,refined,g=model.prepare_generated_axis(planes,SurfaceFrame(),image=image,image_xyz=image_xyz,
              slot_count=8,flow_steps=2,guidance=1.,generator=torch.Generator().manual_seed(5))
    finally:hook.remove()
    assert calls==[1,1] # same existing body aligner, not two encoder instances
    assert len(g["latent"])>=3 and refined.rig_latent.shape[-1]==16
    loss=refined.alignment.aligned_joint_xyz.square().mean()+refined.scene_memory.square().mean()
    grads=torch.autograd.grad(loss,(model.flow.out[-1].weight,
                                  model.axis.generated_surface_readout.surface.weight,planes))
    assert all(torch.isfinite(x).all() and x.norm()>0 for x in grads)
    # The baseline prepare() remains independent of the readout.
    with torch.no_grad():
        before=model.axis.prepare(ctx)
        monkeypatch.setattr(model.axis.generated_surface_readout,"forward",forbidden)
        after=model.axis.prepare(ctx)
        torch.testing.assert_close(before.scene_memory,after.scene_memory,atol=0,rtol=0)


def test_generated_surface_conditioning_requires_opt_in():
    model,_=make_graph()
    assert model.axis.generated_surface_readout is None
    assert not any("generated_surface_readout" in k for k in model.state_dict())
    with pytest.raises(ValueError,match="READOUT_DISABLED"):
        model.prepare_generated_axis(torch.randn(1,3,80,4,4),SurfaceFrame(),image=None,
                image_xyz=None,slot_count=8,flow_steps=2,guidance=1.)

@pytest.mark.parametrize("policy",["VERTEX_EDGE_V1","TRIANGLE_STEINER_V2"])
def test_native_geodesic_policy_matches_existing_main_operator(policy):
    from models.rss_vnext.humanoid_reciprocal_skin_v1 import surface_bone_geodesic_for_policy_v1
    xyz,faces,_=two_sheets()
    joints=torch.tensor([[0.,0.,0.],[0.,0.,.6]])
    parents=(-1,0)
    distances,components=surface_bone_geodesic_for_policy_v1(
        policy=policy,vertex_xyz=xyz,faces=faces,joint_xyz=joints,
        joint_parents=parents,return_component_ids=True)
    actual=native_geodesic_context(xyz,faces,joints,parents,policy=policy)
    torch.testing.assert_close(actual["bone_geodesic"],distances,atol=0,rtol=0)
    assert torch.equal(actual["component_ids"],components)
    q=native_geodesic_context(xyz,faces,joints,parents,policy=policy,
                             query_faces=torch.tensor([0,1]),
                             barycentric=torch.full((2,3),1/3))
    torch.testing.assert_close(q["bone_geodesic"],distances[faces].mean(1))
    assert len(torch.unique(q["component_ids"]))==2
    with pytest.raises(ValueError,match="POLICY_INVALID"):
        native_geodesic_context(xyz,faces,joints,parents,policy="UNKNOWN")
