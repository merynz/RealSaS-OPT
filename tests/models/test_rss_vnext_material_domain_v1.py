from __future__ import annotations

from dataclasses import replace
import pytest
import torch
from models.axis.rig_program_model_v6 import AXISSequenceV6,RigProgramEventV6,RigTokenKindV6
from models.rss_vnext.material_domain_v1 import (
    MaterialLatentsV1,directed_face_logits_v1,oriented_triangle_targets_v1,
    augment_oriented_triangle_targets_v1,directed_face_loss_v1,
)
from models.rss_vnext.native_material_training_v1 import (
    NATIVE_STAGE,TOKEN_STAGE,FLOW_STAGE,NativeMaterialTrainerV1,
    configure_material_stage_v1,material_teacher_fields_v1,material_flow_fields_v1,
    material_stationary_fields_v1,
)
from models.rss_vnext.training_engine import axis_teacher_sequence_sha256_v6
from tools.truth_foundry.material_native_payload_v1 import (
    native_material_source_fields_v1,prepare_native_material_payload_v1,
)
from tests.models.test_rss_vnext_native_r3_skin_field_v1 import _source
from tests.models.test_rss_vnext_unified_character_model import model,sample
from models.rss_vnext import RSSvNextConfig


def _case(*,auxiliary=False,body=False,parts=False,reciprocal=False,part_start=0):
    torch.manual_seed(47)
    torch.set_num_threads(1)
    cfg=replace(RSSvNextConfig.tiny_for_test(),skin_decoder_mode="POINT_QUERY_CROSS_ATTENTION")
    if reciprocal:
        cfg=replace(cfg,skin_group_mixture_policy="HUMANOID_RECIPROCAL_GEODESIC_V1")
    if auxiliary:
        from models.rss_vnext.humanoid_semantic_auxiliary_v1 import humanoid_taxonomy_sha256_v1
        labels=("body","wing"); kinds=("BODY","AUXILIARY")
        cfg=replace(cfg,humanoid_auxiliary_class_labels=labels,
            humanoid_auxiliary_class_kinds=kinds,
            humanoid_auxiliary_taxonomy_sha256=humanoid_taxonomy_sha256_v1(labels,kinds))
    if body:
        from models.rss_vnext.humanoid_body_template_alignment_v1 import template_identity_v1
        names=("pelvis",); parents=(-1,); xyz=((0.,-.17,0.),)
        cfg=replace(cfg,humanoid_body_template_joint_names=names,
            humanoid_body_template_parents=parents,humanoid_body_template_reference_xyz=xyz,
            humanoid_body_template_sha256=template_identity_v1(names,parents,xyz))
    if parts:
        assert auxiliary and body
        cfg=replace(cfg,axis_mechanical_part_policy="EMIT_SOURCE_QUALIFIED_PART_GRAPH_V1")
    net=model(cfg)
    K=RigTokenKindV6
    ev=[RigProgramEventV6(K.BOS),
        RigProgramEventV6(K.JOINT,coord_indices=(128,128,128),pointer_b=0 if body else -1),
        RigProgramEventV6(K.JOINT,coord_indices=(128,180,128),pointer_a=0),
        RigProgramEventV6(K.FRAMES_START)]
    ev.extend(RigProgramEventV6(K.FRAME,pointer_a=j,
        dof_mask=(0.,0.,0.,1.,1.,1.,0.,0.,0.),frame_6d=(1.,0.,0.,0.,1.,0.)) for j in range(2))
    ev.extend(RigProgramEventV6(k) for k in (K.CONTROLS_START,K.CHAINS_START))
    if parts:
        ev.append(RigProgramEventV6(K.CHAIN,pointer_a=part_start,pointer_b=1,pointer_c=0))
    ev.extend(RigProgramEventV6(k) for k in (K.CONSTRAINTS_START,K.ANCHORS_START,K.SKIN_START))
    ev.extend(RigProgramEventV6(K.SKIN_CODE,skin_code_id=0) for _ in range(8))
    ev.append(RigProgramEventV6(K.EOS))
    seq=AXISSequenceV6.from_events(ev,device=torch.device("cpu"))
    teacher,registry=_source(overlap=True)
    digest=axis_teacher_sequence_sha256_v6(seq)
    teacher=replace(teacher,axis_teacher_sequence_sha256=digest)
    registry["qualified"].update(axis_teacher_sequence_sha256=digest,
        teacher_receipt_sha256=teacher.receipt_sha256())
    registry["qualified:native_material_source"]=native_material_source_fields_v1(
        teacher.source_face_witness,manifest="e"*64,source_key="qualified")
    registry["qualified:material_codec"]={**material_teacher_fields_v1(net,teacher,seq,"e"*64),
        "frame_dof_qualified":True}
    if body:
        registry["qualified:material_codec"]["body_roles_qualified"]=True
    if parts:
        registry["qualified:material_codec"].update(structural_chains_qualified=True,
            mechanical_part_graph_qualified=True)
    return net,teacher,seq,registry


def test_factory_material_payload_preserves_overlapping_raw_addresses_and_requires_source_receipt():
    net,teacher,seq,registry=_case()
    w=teacher.source_face_witness
    p=prepare_native_material_payload_v1(w,manifest="e"*64,source_key="qualified",registry=registry)
    assert torch.equal(p["tensors"]["vertices"][:3],p["tensors"]["vertices"][3:])
    assert len(p["tensors"]["corner_ids"].unique())==6
    assert len(p["tensors"]["raw_edges"])==6
    assert not p["qualified_incidence_present"]
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        prepare_native_material_payload_v1(w,manifest="e"*64,source_key="qualified",registry={})


def test_vertex_and_joint_sets_are_independently_permutation_equivariant():
    net,teacher,seq,registry=_case()
    d=net.tessa.material_domain
    w=teacher.source_face_witness
    # Encoder primitive uses graph-addressed parents, not ordinal embedding.
    x=torch.tensor([[0.,0.,0.],[0.,.5,0.]])
    parents=torch.tensor([-1,0])
    frames=torch.tensor([[1.,0.,0.,0.,1.,0.]]).repeat(2,1)
    roles=torch.full((2,),-1,dtype=torch.long)
    dof=torch.zeros(2,9)
    p=torch.tensor([4,0,5,1,3,2]);ip=p.argsort()
    q=torch.tensor([1,0]);iq=q.argsort()
    a=d.encode_native(witness=w,skin=teacher.native_skin,joint_xyz=x,
        parents=parents,role_ids=roles,frames=frames,dof=dof)
    wp=replace(w,vertices=w.vertices[p],faces=ip[w.faces])
    par=parents[q]
    par=torch.where(par<0,par,iq[par.clamp_min(0)])
    b=d.encode_native(witness=wp,skin=teacher.native_skin[p][:,q],
        joint_xyz=x[q],parents=par,role_ids=roles[q],frames=frames[q],dof=dof[q])
    torch.testing.assert_close(a.surface[:,p],b.surface,atol=3e-5,rtol=2e-4)
    torch.testing.assert_close(a.articulation[:,q],b.articulation,atol=3e-5,rtol=2e-4)
    assert not torch.allclose(a.surface[:,:3,3:],a.surface[:,3:,3:])
    da,db=d.decode(a),d.decode(b)
    torch.testing.assert_close(da.xyz[:,p],db.xyz)
    torch.testing.assert_close(da.surface_h[:,p],db.surface_h,atol=3e-5,rtol=2e-4)
    torch.testing.assert_close(da.surface_memory,db.surface_memory,atol=3e-5,rtol=2e-4)
    h=torch.randn(1,7,net.cfg.iris.local_feature_dim)
    query_xyz=torch.rand(1,7,3)*2-1
    planes=torch.randn(1,3,net.cfg.iris.plane_channels,4,4)
    va=d.flow.velocity(a,torch.tensor(.3),h,query_xyz=query_xyz,scene_triplanes=planes)
    vb=d.flow.velocity(b,torch.tensor(.3),h,query_xyz=query_xyz,scene_triplanes=planes)
    torch.testing.assert_close(va.surface[:,p],vb.surface,atol=3e-5,rtol=2e-4)
    torch.testing.assert_close(va.articulation[:,q],vb.articulation,atol=3e-5,rtol=2e-4)
    f=torch.tensor([[0,1,2]])
    logits=directed_face_logits_v1(da.face_embedding,f)
    torch.testing.assert_close(logits,directed_face_logits_v1(da.face_embedding,f[:,[1,2,0]]))
    torch.testing.assert_close(logits[:,[0,2,1]],directed_face_logits_v1(da.face_embedding,f[:,[0,2,1]]))


def test_real_unified_native_step_then_frozen_image_conditioned_flow():
    net,teacher,seq,registry=_case()
    configure_material_stage_v1(net,NATIVE_STAGE)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=1e-3)
    trainer=NativeMaterialTrainerV1(net,opt,NATIVE_STAGE)
    kw=dict(teacher=teacher,sequence=seq,manifest="e"*64,registry=registry)
    with pytest.raises(ValueError,match="NATIVE_CODEC_NOT_ADMITTED"):
        net.native_material_objective_v1(**{**kw,"registry":{
            k:v for k,v in registry.items() if not k.endswith(":material_codec")}})
    a=trainer.train_step(**kw,negative_budget=64,seed=1)
    assert a["skin"].shape==(1,6,2)
    assert set(a["terms"])=={"position","edge","face","axis","skin","influence","chain","deformation","quantization"}
    assert net.axis.coord_head.weight.grad is not None
    assert net.tessa.material_domain.face_head.weight.grad is not None
    assert net.mira.spatial_decoder is not None
    assert any(p.grad is not None for p in net.mira.spatial_decoder.parameters())
    assert net.mira.codec.latent_head.weight.grad is not None
    assert net.axis.skin_code_head.weight.grad is None
    configure_material_stage_v1(net,TOKEN_STAGE)
    registry["qualified:material_stationary_fsq"]={**material_stationary_fields_v1(
        net,teacher,seq,"e"*64),"max_admitted_source_codec_weight_mae":1.}
    token_opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=1e-3)
    token_trainer=NativeMaterialTrainerV1(net,token_opt,TOKEN_STAGE)
    token_result=token_trainer.train_step(**kw)
    assert token_result["token_ids"].shape==(8,)
    assert net.axis.skin_code_head.weight.grad is not None
    assert all(p.grad is None for p in net.mira.codec.parameters())
    configure_material_stage_v1(net,FLOW_STAGE)
    image,camera=sample()
    with torch.no_grad():
        state,_,_=net.encode_observations(image,camera)
    registry["qualified:material_flow"]=material_flow_fields_v1(net,teacher,state,"e"*64)
    # Same original pixels, checkpoint and actor identity are not sufficient
    # when the actual derived H or its spatial basis has been altered.
    for field in ("local_features","query_xyz","scene_triplanes"):
        changed=replace(state,**{field:getattr(state,field)+.125})
        with pytest.raises(ValueError,match="MATERIAL_FLOW_SOURCE_BINDING"):
            net.material_flow_objective_v1(state=changed,**kw)
    opt2=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=1e-3)
    trainer2=NativeMaterialTrainerV1(net,opt2,FLOW_STAGE)
    before=net.tessa.material_domain.surface_code[-1].weight.detach().clone()
    b=trainer2.train_step(state=state,**kw,generator=torch.Generator().manual_seed(1))
    assert torch.isfinite(b["loss"])
    assert torch.equal(before,net.tessa.material_domain.surface_code[-1].weight)
    assert net.tessa.material_domain.flow.s_out.weight.grad is not None
    assert net.tessa.material_domain.flow.a_out.weight.grad is not None
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in net.tessa.material_domain.flow.condition_address.parameters())
    assert all(p.grad is None for p in net.axis.parameters())
    net.eval()
    z=net.tessa.material_domain.flow.generate(state.local_features,query_xyz=state.query_xyz,
        scene_triplanes=state.scene_triplanes,steps=2,
        vertex_count=6,joint_count=2,generator=torch.Generator().manual_seed(1))
    assert z.surface.shape==(1,6,net.tessa.material_domain.latent)
    assert z.articulation.shape==(1,2,net.tessa.material_domain.latent)


def test_face_training_rejects_cross_sheet_triangles_outside_native_cliques():
    # Two disconnected coincident sheets: the old native-clique objective
    # had only positive examples and never saw false inter-sheet faces.
    _,teacher,_,_=_case()
    w=teacher.source_face_witness
    edges=w.explicit_topology_targets_v1()["raw_edges"]
    tri,target=oriented_triangle_targets_v1(w.faces,edges,len(w.vertices),max_wedges=64)
    assert len(tri)==2 and bool((target>0).all())
    t,y=augment_oriented_triangle_targets_v1(tri,target,edges,6,negative_budget=64,seed=3)
    assert len(t)==20 and len(t.unique(dim=0))==20
    assert torch.equal(t[:2],tri) and torch.equal(y[:2],target)
    assert int((y==0).sum())==18
    assert bool(((t[y==0].min(-1).values<3)&(t[y==0].max(-1).values>=3)).all())
    embedding=torch.randn(1,6,3,16,requires_grad=True)
    loss=directed_face_loss_v1(embedding,t,y)
    loss.backward()
    assert bool(torch.isfinite(embedding.grad).all()) and embedding.grad.norm()>0


def test_face_negative_sampling_is_bounded_and_does_not_overwrite_native_labels():
    n=64
    faces=torch.arange(63).reshape(-1,3)
    edges=torch.cat((faces[:,[0,1]],faces[:,[0,2]],faces[:,[1,2]]))
    tri,target=oriented_triangle_targets_v1(faces,edges,n,max_wedges=256)
    a,b=augment_oriented_triangle_targets_v1(tri,target,edges,n,negative_budget=24,seed=42)
    c,d=augment_oriented_triangle_targets_v1(tri,target,edges,n,negative_budget=24,seed=42)
    assert torch.equal(a,c) and torch.equal(b,d)
    assert len(tri)<len(a)<=len(tri)+24
    assert len(a.unique(dim=0))==len(a)
    assert torch.equal(a[:len(tri)],tri) and torch.equal(b[:len(tri)],target)
    assert bool((b[len(tri):]==0).all())


def test_material_pose_replay_penalizes_decoded_geometry_and_joint_pivots():
    from models.rss_vnext.native_indexed_chain_deformation_v1 import native_indexed_chain_deformation_v1
    xyz=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
    faces=torch.tensor([[0,1,2]])
    native_skin=torch.tensor([[0.,1.],[0.,1.],[0.,1.]])
    pivots=torch.tensor([[0.,0.,0.],[0.,.5,0.]])
    kw=dict(xyz=xyz,faces=faces,tri=faces,bary=torch.full((1,3),1/3),
        mass=torch.ones(1),dense=native_skin[None],skin=native_skin[None],
        native_skin=native_skin,pivots=pivots,parents=(-1,0),seed=9)
    _,exact=native_indexed_chain_deformation_v1(**kw,
        student_xyz=xyz,student_pivots=pivots)
    assert exact<1.e-6
    sx=(xyz+torch.tensor([.1,0.,0.])).requires_grad_()
    sp=(pivots+torch.tensor([[0.,0.,0.],[.3,0.,0.]])).requires_grad_()
    _,bad=native_indexed_chain_deformation_v1(**kw,student_xyz=sx,student_pivots=sp)
    assert bad>1.e-3
    gx,gp=torch.autograd.grad(bad,(sx,sp))
    assert bool(torch.isfinite(gx).all() and torch.isfinite(gp).all())
    assert gx.norm()>0 and gp[1].norm()>0
    _,pivot_only=native_indexed_chain_deformation_v1(**kw,student_xyz=xyz,student_pivots=sp)
    assert pivot_only>1.e-4


def test_material_native_pose_loss_reaches_existing_axis_and_tessa_geometry_owners():
    net,teacher,seq,registry=_case()
    configure_material_stage_v1(net,NATIVE_STAGE)
    a=net.native_material_objective_v1(teacher=teacher,sequence=seq,
        manifest="e"*64,registry=registry,negative_budget=64,seed=9)
    g=torch.autograd.grad(a["terms"]["deformation"],
        (net.axis.coord_head.weight,net.tessa.material_domain.xyz_delta.weight))
    assert all(bool(torch.isfinite(v).all()) and v.norm()>0 for v in g)


def test_material_auxiliary_semantics_accept_coincident_distinct_sheet_labels_and_condition_axis():
    from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
    from models.rss_vnext.native_indexed_semantic_part_v1 import (
        SEMANTIC_SCHEMA,SEMANTIC_ADMISSION,native_indexed_semantic_loss_v1,
    )
    from models.rss_vnext.native_material_training_v1 import _memory
    net,teacher,seq,registry=_case(auxiliary=True)
    w=teacher.source_face_witness
    labels=torch.tensor([0,0,0,1,1,1])
    mask=torch.ones(6,dtype=torch.bool)
    teacher=replace(teacher,native_humanoid_labels=labels,native_humanoid_mask=mask)
    head=net.humanoid_semantic_auxiliary
    registry["qualified:native_semantic"]=dict(schema=SEMANTIC_SCHEMA,
        admission_status=SEMANTIC_ADMISSION,dataset_manifest_sha256="e"*64,
        source_qualification_key="qualified",source_asset_sha256=w.source_asset_sha256,
        source_face_witness_sha256=w.receipt_sha256(),taxonomy_sha256=head.taxonomy_sha256,
        native_vertex_labels_sha256=tensor_sha256_v1(labels),
        native_vertex_mask_sha256=tensor_sha256_v1(mask),source_teacher_is_loss_only=True)
    configure_material_stage_v1(net,NATIVE_STAGE)
    result=net.native_material_objective_v1(teacher=teacher,sequence=seq,
        manifest="e"*64,registry=registry,negative_budget=64)
    assert "native_semantic" in result["terms"]
    out=result["decoded"]
    mem=_memory(net,out,w.faces)
    assert mem.shape[1]==out.surface_memory.shape[1]+2+2+2
    g=torch.autograd.grad(result["terms"]["native_semantic"],
        (head.classifier[-1].weight,net.tessa.material_domain.surface_decode.weight),
        retain_graph=True)
    assert all(bool(torch.isfinite(v).all()) and v.norm()>0 for v in g)
    g=torch.autograd.grad(result["terms"]["axis"],head.classifier[-1].weight)[0]
    assert bool(torch.isfinite(g).all()) and g.norm()>0
    with pytest.raises(ValueError,match="ALIAS_CONFLICT"):
        native_indexed_semantic_loss_v1(head=head,h=out.surface_h,witness=w,labels=labels,
            mask=mask,receipt=registry["qualified:native_semantic"],manifest="e"*64,source_key="qualified")


def test_material_template_is_reference_not_fixed_deform_skeleton_and_has_gradient():
    from models.rss_vnext.native_material_training_v1 import _material_body_alignment,_memory
    net,teacher,seq,registry=_case(body=True)
    configure_material_stage_v1(net,NATIVE_STAGE)
    aligner=net.humanoid_body_aligner
    with torch.no_grad():
        aligner.xyz_head[-1].weight.zero_()
        aligner.xyz_head[-1].bias.zero_()
    a=net.native_material_objective_v1(teacher=teacher,sequence=seq,manifest="e"*64,
        registry=registry,negative_budget=64)
    out=a["decoded"]
    faces=teacher.source_face_witness.faces
    aligned=_material_body_alignment(net,out,faces)
    torch.testing.assert_close(aligned.aligned_joint_xyz,aligner.template_xyz[None])
    assert aligned.aligned_joint_xyz.shape[1]==1 and out.articulation_h.shape[1]==2
    assert _memory(net,out,faces).shape[1]==out.surface_memory.shape[1]+3
    g=torch.autograd.grad(a["terms"]["body_alignment"],aligner.xyz_head[-1].bias,
        retain_graph=True)[0]
    assert bool(torch.isfinite(g).all()) and g.norm()>0
    g=torch.autograd.grad(a["terms"]["axis"],aligner.template_proj[0].weight)[0]
    assert bool(torch.isfinite(g).all()) and g.norm()>0
    with torch.no_grad():
        aligner.xyz_head[-1].bias.fill_(8.)
        upper=_material_body_alignment(net,out,faces).aligned_joint_xyz
        aligner.xyz_head[-1].bias.fill_(-8.)
        lower=_material_body_alignment(net,out,faces).aligned_joint_xyz
        assert bool((upper>.999).all() and (upper<=1.).all())
        assert bool((lower<-.999).all() and (lower>=-1.).all())


def test_material_local_nonedge_supervision_keeps_coincident_sheets_distinct():
    from models.rss_vnext.surface_topology_context_v1 import (
        sample_local_explicit_non_edges_v1,balanced_sampled_explicit_edge_loss_v1,
    )
    _,teacher,_,_=_case()
    w=teacher.source_face_witness
    e=w.explicit_topology_targets_v1()["raw_edges"]
    a=sample_local_explicit_non_edges_v1(xyz=w.vertices,positive_edges=e,
        negative_budget=64,seed=8)
    assert len(a)==9 and bool(((a[:,0]<3)&(a[:,1]>=3)).all())
    b=sample_local_explicit_non_edges_v1(xyz=w.vertices,positive_edges=e,
        negative_budget=64,seed=8)
    assert torch.equal(a,b)
    z=torch.randn(6,32,requires_grad=True)
    result=balanced_sampled_explicit_edge_loss_v1(z,e,negative_budget=64,seed=8,
        native_xyz=w.vertices)
    assert result["local_negative_count"]==9
    g=torch.autograd.grad(result["local_negative"],z,retain_graph=True)[0]
    assert bool(torch.isfinite(g).all()) and g.norm()>0
    legacy=balanced_sampled_explicit_edge_loss_v1(z,e,negative_budget=64,seed=8)
    assert legacy["local_negative_count"]==0
    # All negatives are enumerated by both distributions on this tiny graph.
    torch.testing.assert_close(result["loss"],legacy["loss"])
    with pytest.raises(ValueError,match="ADDRESS_DRIFT"):
        balanced_sampled_explicit_edge_loss_v1(z,e,negative_budget=64,seed=8,
            native_xyz=w.vertices[:3])


def test_material_regional_retrieval_exact_parity_and_budget():
    from models.rss_vnext.surface_topology_context_v1 import (
        bounded_explicit_edge_inference_v1,explicit_edge_pair_logits_v1,
    )
    rng=torch.Generator().manual_seed(92)
    for n in (3,17,41,256):
        for mode in range(3):
            z=torch.randn(n,32,generator=rng,dtype=torch.float64)
            z[:,16:]*=.25
            if mode==1:
                z[:n//2,:16]=0
            if mode==2:
                z[:,2:16]=0; z[:,18:]=0
            pairs=torch.triu_indices(n,n,offset=1).T.contiguous()
            expected=pairs[explicit_edge_pair_logits_v1(z,pairs)>0]
            got=bounded_explicit_edge_inference_v1(z,regional_fallback=True)
            assert torch.equal(got,expected)
    z=torch.cat((torch.zeros(1024,2),torch.randn(1024,2,generator=rng)),dim=-1)
    with pytest.raises(ValueError,match="RETRIEVAL_BUDGET_HOLD"):
        bounded_explicit_edge_inference_v1(z,max_candidates=1000,regional_fallback=True)


def test_material_regional_retrieval_at_native_vertex_capacity():
    from models.rss_vnext.surface_topology_context_v1 import bounded_explicit_edge_inference_v1
    n=131072
    idx=torch.arange(n); group=idx//1024; local=idx%1024
    z=torch.zeros(n,4,dtype=torch.float64)
    z[:,0]=group*5000+local*1.5
    z[:,2]=group*1000+(local%2)*2.
    a=idx[local!=1023]
    expected=torch.stack((a,a+1),dim=-1)
    got=bounded_explicit_edge_inference_v1(z,regional_fallback=True)
    assert torch.equal(got,expected)


def test_material_oriented_surface_fan_court_keeps_open_and_closed_domains_distinct():
    from models.rss_vnext.surface_topology_context_v1 import validate_material_surface_fans_v1
    for faces,n,boundary in (
        ([[0,1,2],[2,1,3]],4,4),
        ([[0,2,1],[0,1,3],[1,2,3],[2,0,3]],4,0),
        ([[0,1,2],[3,4,5]],6,6),
    ):
        f=torch.tensor(faces)
        r=validate_material_surface_fans_v1(f,n)
        assert r["boundary_edge_count"]==boundary and r["vertex_fan_count"]==n
        perm=torch.randperm(n,generator=torch.Generator().manual_seed(42))
        assert validate_material_surface_fans_v1(perm[f.flip(0)[:,[1,2,0]]],n)==r
    for faces,n,error in (
        ([[0,1,2],[0,1,3]],4,"WINDING_CONFLICT"),
        ([[0,1,2],[1,0,3],[0,1,4]],5,"NONMANIFOLD_EDGE"),
        ([[0,1,2],[0,3,4]],5,"DISCONNECTED_VERTEX_FAN"),
        ([[0,1,2],[2,1,0]],3,"DUPLICATE_FACE"),
    ):
        with pytest.raises(ValueError,match=error):
            validate_material_surface_fans_v1(torch.tensor(faces),n)


def test_material_hard_assembly_rejects_vertex_fan_conflict_without_welding():
    from models.rss_vnext.material_domain_v1 import MaterialDecodeV1
    net,_,_,_=_case()
    codec=net.tessa.material_domain
    # Exact edge score produces two triangles sharing ONLY vertex zero.
    # One oriented face score per clique; XYZ stays in normalized domain.
    xyz=torch.tensor([[[0.,0.,0.],[-1.,0.,0.],[-.5,1.,0.],
                       [1.,0.,0.],[.5,-1.,0.]]])
    edge=torch.tensor([[0.,3.],[-2.,0.],[-2.,.5],[2.,0.],[2.,.5]])
    face=torch.zeros(1,5,3,16)
    for v,k in ((0,0),(1,1),(2,2),(3,1),(4,2)):
        face[0,v,k,0]=4.
    decoded=MaterialDecodeV1(xyz,torch.zeros(1,5,codec.width),
        torch.zeros(1,2,codec.width),edge,face,torch.zeros(1,1,codec.width))
    with pytest.raises(ValueError,match="DISCONNECTED_VERTEX_FAN"):
        codec.assemble(decoded,max_candidates=64,max_wedges=64)


def test_material_native_auxiliary_owner_and_part_objectives_share_actual_axis_and_codec():
    from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
    from models.rss_vnext.native_indexed_semantic_part_v1 import SEMANTIC_SCHEMA,SEMANTIC_ADMISSION
    from models.rss_vnext.training_engine import source_surface_tensor_sha256
    net,teacher,seq,registry=_case(auxiliary=True,body=True,parts=True)
    w=teacher.source_face_witness
    labels=torch.tensor([0,0,0,1,1,1]); mask=torch.ones(6,dtype=torch.bool)
    teacher=replace(teacher,native_humanoid_labels=labels,native_humanoid_mask=mask)
    taxonomy=net.cfg.humanoid_auxiliary_taxonomy_sha256
    registry["qualified:native_semantic"]=dict(schema=SEMANTIC_SCHEMA,
        admission_status=SEMANTIC_ADMISSION,dataset_manifest_sha256="e"*64,
        source_qualification_key="qualified",source_asset_sha256=w.source_asset_sha256,
        source_face_witness_sha256=w.receipt_sha256(),taxonomy_sha256=taxonomy,
        native_vertex_labels_sha256=tensor_sha256_v1(labels),
        native_vertex_mask_sha256=tensor_sha256_v1(mask),source_teacher_is_loss_only=True)
    jl=torch.tensor([[-1,1]]); jm=torch.tensor([[False,True]])
    key="qualified:auxiliary_joint_owner"
    registry[key]=dict(admission_status="QUALIFIED_SOURCE_NATIVE_AUX_JOINT_ADDRESS",
        dataset_manifest_sha256="e"*64,source_qualification_key="qualified",
        source_asset_sha256=w.source_asset_sha256,source_face_witness_sha256=w.receipt_sha256(),
        taxonomy_sha256=taxonomy,axis_teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(seq),
        native_joint_labels_sha256=source_surface_tensor_sha256(jl),
        native_joint_mask_sha256=source_surface_tensor_sha256(jm),
        source_teacher_is_loss_only=True,semantic_label_authority="REVIEWED_NATIVE_AUXILIARY_JOINT",
        mechanical_part_graph_qualified=True)
    configure_material_stage_v1(net,NATIVE_STAGE)
    kw=dict(teacher=teacher,sequence=seq,manifest="e"*64,registry=registry,
        negative_budget=64,auxiliary_joint_owner_fields=(jl,jm,key))
    a=net.native_material_objective_v1(**kw)
    assert a["component_part_status"]=="NATIVE_INFLUENCE_CONDITIONAL_ATTENTION_NOT_OWNERSHIP"
    assert a["part_surface_support_count"]==1
    # This fixture's single PART contains every joint, so both support
    # fields are the unit simplex sum. Nonzero gradient is not expected.
    assert a["terms"]["part_surface_support"].item()<1.e-10
    grounding=a["terms"]["component_part_attention"]
    g_ground=torch.autograd.grad(grounding,(net.axis.scene_cross_attention.in_proj_weight,
        net.tessa.material_domain.surface_decode.weight),retain_graph=True)
    assert all(bool(torch.isfinite(g).all()) and g.norm()>0 for g in g_ground)
    loss=a["terms"]["aux_joint_owner"]+a["terms"]["aux_part_category"]
    g=torch.autograd.grad(loss,(net.humanoid_auxiliary_joint_owner.joint_query[-1].weight,
        net.humanoid_semantic_auxiliary.classifier[-1].weight,
        net.tessa.material_domain.articulation_decode.weight))
    assert all(bool(torch.isfinite(v).all()) and v.norm()>0 for v in g)
    with pytest.raises(ValueError,match="AUXILIARY_SOURCE_RECEIPT_DRIFT"):
        net.native_material_objective_v1(**{**kw,"registry":{
            k:v for k,v in registry.items() if k!=key}})
    bad_mask=torch.tensor([[True,True]]); bad_labels=torch.tensor([[1,1]])
    bad_registry={**registry,key:{**registry[key],
        "native_joint_labels_sha256":source_surface_tensor_sha256(bad_labels),
        "native_joint_mask_sha256":source_surface_tensor_sha256(bad_mask)}}
    with pytest.raises(ValueError,match="AUXILIARY_BODY_PATH_CONFLICT"):
        net.native_material_objective_v1(**{**kw,"registry":bad_registry,
            "auxiliary_joint_owner_fields":(bad_labels,bad_mask,key)})


def test_explicit_material_shape_compiler_replays_same_surface_and_rejects_forgery():
    import io
    import numpy as np
    from models.rss_vnext.material_domain_v1 import MaterialDecodeV1
    from models.rss_vnext.native_material_training_v1 import _surface_context,build_material_mesh_candidate_v1
    from compiler.rss_vnext.workers.rss_vnext_shape_executor_v4 import _tessa_candidate_tensors_v1,_tensor_archive
    from compiler.rss_vnext.workers.rss_vnext_mesh_executor_v3 import _validate_candidate,_replay_material_topology
    from compiler.rss_vnext.workers.rss_vnext_raw_mesh_admission_v1 import _replay_tessa
    net,_,_,_=_case()
    net.eval()
    img,cam=sample()
    with torch.no_grad():
        state,_,_=net.encode_observations(img,cam)
        codec=net.tessa.material_domain
        xyz=torch.tensor([[[0.,0.,0.],[.5,0.,0.],[0.,.5,0.]]])
        edge=torch.zeros(3,32);edge[:,16]=torch.arange(3.)
        face=torch.zeros(1,3,3,16)
        for v in range(3):
            face[0,v,v,0]=4.
        decoded=MaterialDecodeV1(xyz,torch.randn(1,3,codec.width),
            torch.randn(1,2,codec.width),edge,face,torch.zeros(1,1,codec.width))
        faces=codec.assemble(decoded,max_candidates=64,max_wedges=64)
        context,normals,ids=_surface_context(net,decoded,faces)
        mesh=build_material_mesh_candidate_v1(net,state,decoded,faces,
            mechanics_context=context,normals=normals,components=ids)
        proposal=dict(mesh_candidate=mesh,mesh_status="UNQUALIFIED_MESH_CANDIDATE",
            topology_candidate_abi="EXPLICIT_MATERIAL_MESH_V1",
            structural_token_proposal=torch.empty(1,0,dtype=torch.long),
            material_topology_evidence=dict(edge_embedding=edge,face_embedding=face,
                max_candidates=64,max_wedges=64,raw_rest_xyz=xyz,
                incidence_embedding=2.*torch.eye(3,16),
                incidence_representatives=torch.arange(3)))
        arrays,receipt=_tessa_candidate_tensors_v1(proposal)
    receipt["mesh_status"]="UNQUALIFIED_MESH_CANDIDATE"
    with np.load(io.BytesIO(_tensor_archive(**arrays)),allow_pickle=False) as z:
        a={k:z[k] for k in z.files}
    result=_validate_candidate(a,receipt)
    from compiler.rss_vnext.workers.rss_vnext_raw_mesh_admission_v1 import _candidate_from_tessa
    from compiler.realsas_compiler_core.canonical_material_incidence_v1 import REPRESENTATIVE_KEY
    candidate,*_=_candidate_from_tessa(xyz=a["tessa_candidate_rest_vertices"][0],
        faces=a["tessa_candidate_faces"],component_ids=a["tessa_candidate_vertex_components"],
        receipt={**receipt,"source_binding_sha256":"a"*64,"checkpoint_sha256":"b"*64},
        scene_digest="c"*64,incidence_representatives=a["tessa_material_incidence_representatives"])
    assert all(v.metadata[REPRESENTATIVE_KEY]==v.candidate_vertex_id for v in candidate.vertices)
    assert result["topology_candidate_abi"]=="EXPLICIT_MATERIAL_MESH_V1"
    assert result["candidate_vertices"]==3 and result["candidate_faces"]==1
    assert result["topology_token_count"]==0
    _replay_tessa(a,receipt)
    assert result["material_incidence_replay"]["quotient_vertex_count"]==3
    for key in ("tessa_material_raw_rest_xyz","tessa_material_incidence_embedding",
                "tessa_material_incidence_representatives"):
        missing={k:v for k,v in a.items() if k!=key}
        with pytest.raises(RuntimeError,match="PROOF_DOMAIN"):
            _replay_material_topology(missing,receipt)
    with pytest.raises(RuntimeError,match="INCIDENCE_RECEIPT_DRIFT"):
        _replay_material_topology(a,{**receipt,"tessa_material_incidence_replay":{}})
    changed={**a,"tessa_material_incidence_representatives":np.array([0,0,2],dtype=np.int64)}
    with pytest.raises(RuntimeError,match="REPRESENTATIVE_REPLAY_DRIFT"):
        _replay_material_topology(changed,receipt)
    changed={**a,"tessa_candidate_faces":a["tessa_candidate_faces"][:,[0,2,1]].copy()}
    with pytest.raises(RuntimeError,match="RAW_FACE_REPLAY_DRIFT"):
        _replay_material_topology(changed,receipt)
    changed={**a,"tessa_material_face_embedding":np.zeros_like(a["tessa_material_face_embedding"])}
    with pytest.raises(RuntimeError,match="HARD_TOPOLOGY_REPLAY_FAILED"):
        _replay_material_topology(changed,receipt)
    with pytest.raises(RuntimeError,match="PROOF_DOMAIN"):
        _replay_material_topology({**a,"tessa_seed_original_faces":a["tessa_candidate_faces"]},receipt)


def test_material_flow_conditions_on_canonical_feature_address_pairs():
    # Native/generated row permutations must remain legal, while swapping
    # H values between FIXED physical addresses must be observable.
    net,_,_,_=_case()
    flow=net.tessa.material_domain.flow.eval()
    torch.manual_seed(941)
    h=torch.randn(1,8,net.cfg.iris.local_feature_dim)
    xyz=torch.rand(1,8,3)*2-1
    p=torch.tensor([3,0,5,1,7,6,2,4])
    z=MaterialLatentsV1(torch.randn(1,6,flow.latent),torch.randn(1,2,flow.latent))
    t=torch.tensor(.3)
    planes=torch.randn(1,3,net.cfg.iris.plane_channels,4,4)
    a=flow.velocity(z,t,h,query_xyz=xyz,scene_triplanes=planes)
    b=flow.velocity(z,t,h[:,p],query_xyz=xyz[:,p],scene_triplanes=planes)
    c=flow.velocity(z,t,h[:,p],query_xyz=xyz,scene_triplanes=planes)
    for x,y in ((a.surface,b.surface),(a.articulation,b.articulation)):
        torch.testing.assert_close(x,y,atol=3e-6,rtol=2e-5)
    assert not torch.allclose(a.surface,c.surface,atol=1e-6,rtol=1e-5)
    assert not torch.allclose(a.articulation,c.articulation,atol=1e-6,rtol=1e-5)
    counts=lambda H,X:flow.count(flow._condition_memory(H,X,planes).mean(1))
    torch.testing.assert_close(counts(h,xyz),counts(h[:,p],xyz[:,p]),atol=3e-6,rtol=2e-5)
    assert not torch.allclose(counts(h,xyz),counts(h[:,p],xyz),atol=1e-6,rtol=1e-5)
    gen=lambda H,X:flow.generate(H,query_xyz=X,scene_triplanes=planes,steps=2,vertex_count=6,joint_count=2,
                                generator=torch.Generator().manual_seed(17))
    g1,g2,g3=gen(h,xyz),gen(h[:,p],xyz[:,p]),gen(h[:,p],xyz)
    torch.testing.assert_close(g1.surface,g2.surface,atol=3e-6,rtol=2e-5)
    torch.testing.assert_close(g1.articulation,g2.articulation,atol=3e-6,rtol=2e-5)
    assert not torch.allclose(g1.surface,g3.surface,atol=1e-6,rtol=1e-5)
    for invalid in (xyz[:,:-1],xyz.half(),xyz+3,xyz*float("nan")):
        with pytest.raises(ValueError,match="MATERIAL_FLOW_CONDITION_ADDRESS_DOMAIN"):
            flow.velocity(z,t,h,query_xyz=invalid,scene_triplanes=planes)
    with pytest.raises(TypeError):
        flow.generate(h,steps=2,vertex_count=6,joint_count=2)


def test_material_flow_each_objective_reaches_address_readout_not_native_endpoints():
    net,_,_,_=_case()
    flow=net.tessa.material_domain.flow.train()
    torch.manual_seed(941)
    h=torch.randn(1,8,net.cfg.iris.local_feature_dim)
    xyz=(torch.rand(1,8,3)*2-1).requires_grad_()
    z=MaterialLatentsV1(torch.randn(1,6,flow.latent,requires_grad=True),
                        torch.randn(1,2,flow.latent,requires_grad=True))
    planes=torch.randn(1,3,net.cfg.iris.plane_channels,4,4)
    losses=flow.loss(z,h,query_xyz=xyz,scene_triplanes=planes,generator=torch.Generator().manual_seed(17))
    params=tuple(flow.condition_address.parameters())+tuple(flow.condition_plane.parameters())+(flow.condition_bank_type,)
    for key in ("surface_flow","articulation_flow","count"):
        grads=torch.autograd.grad(losses[key],params,retain_graph=True)
        assert all(torch.isfinite(g).all() for g in grads)
        assert sum(g.square().sum() for g in grads)>0
    losses["loss"].backward()
    assert z.surface.grad is None and z.articulation.grad is None and xyz.grad is None



def test_material_predicted_pivot_exact_emitted_decode_and_prejoint_gradient():
    from models.rss_vnext.native_material_training_v1 import material_predicted_pivots_v1
    from models.rss_vnext.humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1
    net,_,seq,_=_case()
    cfg=net.axis.config
    pos=torch.where(seq.kind_ids[0]==int(RigTokenKindV6.JOINT))[0]
    ids=torch.tensor([[0,77,255],[177,31,128]])
    logits=torch.zeros(*seq.kind_ids.shape,3,cfg.coord_bins)
    logits[0,pos-1]=torch.zeros(2,3,cfg.coord_bins).scatter_(-1,ids[...,None],9.)
    logits.requires_grad_()
    predicted,parents=material_predicted_pivots_v1(seq,cfg,logits)
    actual_ids=seq.coord_indices.clone()
    actual_ids[0,pos]=ids
    actual,_=axis_joint_rest_from_sequence_v1(replace(seq,coord_indices=actual_ids),cfg)
    assert torch.equal(predicted,actual) and parents==(-1,0)
    predicted.square().sum().backward()
    active=torch.zeros(seq.kind_ids.shape,dtype=torch.bool)
    active[0,pos-1]=True
    assert bool((logits.grad[active].abs().sum((-1,-2))>0).all())
    assert not bool(logits.grad[~active].any())


def test_material_reciprocal_native_and_stationary_use_predicted_geodesic_pivots(monkeypatch):
    from models.rss_vnext.humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1
    net,teacher,seq,registry=_case(reciprocal=True)
    source,_=axis_joint_rest_from_sequence_v1(seq,net.axis.config)
    # Constant non-source hard bins, no dependence on random network output.
    with torch.no_grad():
        net.axis.coord_head.weight.zero_()
        net.axis.coord_head.bias.zero_()
    captured=[]
    original=net.mira._skin_group_weights_v1
    def record(**kw):
        captured.append(kw["joint_xyz"].detach().clone())
        return original(**kw)
    monkeypatch.setattr(net.mira,"_skin_group_weights_v1",record)
    configure_material_stage_v1(net,NATIVE_STAGE)
    kw=dict(teacher=teacher,sequence=seq,manifest="e"*64,registry=registry)
    a=net.native_material_objective_v1(**kw,negative_budget=64)
    expected=a["predicted_pivots"].detach()
    assert len(captured)==1 and torch.equal(captured[0],expected)
    assert not torch.equal(expected,source)
    configure_material_stage_v1(net,TOKEN_STAGE)
    registry["qualified:material_stationary_fsq"]={**material_stationary_fields_v1(
        net,teacher,seq,"e"*64),"max_admitted_source_codec_weight_mae":1.}
    captured.clear()
    b=net.material_token_objective_v1(**kw)
    assert len(captured)==2
    assert all(torch.equal(x,expected) for x in captured)
    assert torch.isfinite(b["loss"])



def test_stationary_material_token_targets_survive_real_optimizer_and_payload_mutation():
    from models.rss_vnext.native_material_training_v1 import _encode,_memory,material_predicted_pivots_v1
    net,teacher,seq,registry=_case(reciprocal=True)
    configure_material_stage_v1(net,TOKEN_STAGE)
    kw=dict(teacher=teacher,sequence=seq,manifest="e"*64,registry=registry)
    registry["qualified:material_stationary_fsq"]={**material_stationary_fields_v1(
        net,teacher,seq,"e"*64),"max_admitted_source_codec_weight_mae":1.}
    receipt=material_stationary_fields_v1(net,teacher,seq,"e"*64)
    z,_,_,_=_encode(net,teacher,seq,"e"*64,registry)
    out=net.tessa.material_domain.decode(z)
    memory=_memory(net,out,teacher.source_face_witness.faces)
    first=int(torch.where(seq.kind_ids[0]==int(RigTokenKindV6.SKIN_CODE))[0].min())
    with torch.no_grad():
        before=net.axis(memory,seq,material_joint_order=(0,1))
        pivots,_=material_predicted_pivots_v1(seq,net.axis.config,before["coord_logits"])
    optimizer=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.03,weight_decay=.2)
    trainer=NativeMaterialTrainerV1(net,optimizer,TOKEN_STAGE)
    baseline=net.material_token_objective_v1(**kw)
    old=net.axis.skin_embedding.weight.detach().clone()
    for _ in range(3):
        result=trainer.train_step(**kw)
        assert torch.equal(result["token_ids"],baseline["token_ids"])
    assert not torch.equal(old[1:],net.axis.skin_embedding.weight[1:])
    # Explicitly change the excluded null row as well as trained code rows.
    with torch.no_grad():
        net.axis.skin_embedding.weight[0].add_(torch.arange(old.shape[-1]))
        after=net.axis(memory,seq,material_joint_order=(0,1))
        next_pivots,_=material_predicted_pivots_v1(seq,net.axis.config,after["coord_logits"])
    assert material_stationary_fields_v1(net,teacher,seq,"e"*64)==receipt
    assert torch.equal(before["hidden"][:,:first],after["hidden"][:,:first])
    assert torch.equal(before["coord_logits"][:,:first],after["coord_logits"][:,:first])
    assert torch.equal(pivots,next_pivots)
    final=net.material_token_objective_v1(**kw)
    assert torch.equal(final["token_ids"],baseline["token_ids"])
    assert torch.equal(final["source_codec_weight_mae"],baseline["source_codec_weight_mae"])


def test_material_skin_payload_only_serialization_and_exact_kv_prefix():
    from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6
    from models.rss_vnext.axis_causal_kv_cache_v1 import AXISV6CausalKVCacheV1
    net,teacher,seq,registry=_case()
    cfg=net.axis.config
    assert cfg.skin_payload_only
    assert AXISRigProgramConfigV6.from_dict(cfg.to_dict())==cfg
    legacy=replace(cfg,skin_payload_only=False)
    assert "skin_payload_only" not in legacy.to_dict()
    assert AXISRigProgramConfigV6.from_dict(legacy.to_dict())==legacy
    # KV and full-prefix share the existing _embed owner; make the null row
    # large to ensure it cannot affect the structural prefix in either path.
    from models.rss_vnext.native_material_training_v1 import _encode,_memory
    net.eval()
    with torch.no_grad():
        z,_,_,_=_encode(net,teacher,seq,"e"*64,registry)
        out=net.tessa.material_domain.decode(z)
        memory=_memory(net,out,teacher.source_face_witness.faces)
        full=net.axis(memory,seq)
        net.axis.skin_embedding.weight[0].add_(100.)
        changed=net.axis(memory,seq)
        torch.testing.assert_close(full["hidden"],changed["hidden"],atol=0.,rtol=0.)
        cache=AXISV6CausalKVCacheV1(net.axis,memory)
        ev=RigProgramEventV6(RigTokenKindV6.BOS)
        kv=cache.consume(ev)
        torch.testing.assert_close(kv["hidden"],changed["hidden"][:,:1],atol=1.e-5,rtol=1.e-5)


def test_material_joint_content_readout_equivariance_and_exact_consumption():
    net,_,seq,_=_case()
    axis=net.axis
    axis.eval()
    h=axis.config.hidden_dim
    gen=torch.Generator().manual_seed(12)
    query=torch.randn(3,h,generator=gen)
    rows=torch.randn(3,h,generator=gen,requires_grad=True)
    available=torch.tensor([[True,True,True],[False,True,True],[False,False,True]])
    fused,logits,ids=axis.read_material_joint_v1(query,rows,available)
    perm=torch.tensor([2,0,1])
    b,lb,ib=axis.read_material_joint_v1(query,rows[perm],available[:,perm])
    torch.testing.assert_close(fused,b,atol=2e-6,rtol=2e-5)
    torch.testing.assert_close(logits[:,perm],lb)
    assert torch.equal(perm[ib],ids)
    loss=torch.nn.functional.cross_entropy(logits,torch.arange(3))+fused.square().mean()
    g=torch.autograd.grad(loss,(rows,axis.material_joint_query.weight,axis.material_joint_value.weight))
    assert all(bool(torch.isfinite(v).all()) and v.norm()>0 for v in g)
    with pytest.raises(ValueError,match="ADDRESS_TIE_HOLD"):
        axis.read_material_joint_v1(query[:1],rows[:1].expand(2,-1),torch.ones(1,2,dtype=torch.bool),reject_ties=True)
    with pytest.raises(ValueError,match="ADDRESS_TIE_HOLD"):
        axis.read_material_joint_v1(query[:1],rows[:1].expand(2,-1).contiguous(),
                                    torch.ones(1,2,dtype=torch.bool),reject_ties=True)
    with pytest.raises(ValueError,match="ADDRESS_UNAVAILABLE"):
        axis.read_material_joint_v1(query,rows,available,selected=torch.zeros(3,dtype=torch.long))


def test_material_joint_readout_real_native_objective_and_permuted_prefix():
    from models.rss_vnext.native_material_training_v1 import _encode,_memory
    net,teacher,seq,registry=_case()
    configure_material_stage_v1(net,NATIVE_STAGE)
    kw=dict(teacher=teacher,sequence=seq,manifest="e"*64,registry=registry)
    result=net.native_material_objective_v1(**kw,negative_budget=64)
    g=torch.autograd.grad(result["terms"]["axis"],
        (net.axis.material_joint_query.weight,net.axis.material_joint_key.weight,
         net.axis.material_joint_value.weight,net.tessa.material_domain.articulation_decode.weight))
    assert all(bool(torch.isfinite(v).all()) and v.norm()>0 for v in g)
    net.eval()
    with torch.no_grad():
        z,_,_,_=_encode(net,teacher,seq,"e"*64,registry)
        out=net.tessa.material_domain.decode(z)
        mem=_memory(net,out,teacher.source_face_witness.faces)
        start=net.axis.config.surface_bank_tokens
        perm=torch.arange(mem.shape[1]);perm[start:start+2]=torch.tensor([start+1,start])
        a=net.axis(mem,seq,material_joint_order=(0,1),material_joint_replay=True)
        b=net.axis(mem[:,perm],seq,material_joint_order=(1,0),material_joint_replay=True)
        assert torch.equal(a["kind_logits"],net.axis(mem,seq)["kind_logits"])
        torch.testing.assert_close(a["coord_logits"],b["coord_logits"],atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(a["hidden"],b["hidden"],atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(a["material_joint_address_logits"][:,[1,0]],b["material_joint_address_logits"])
        # Control section transitions, never learned row/coordinate selection.
        net.axis.kind_head.weight.zero_()
        net.axis.kind_head.bias.zero_()
        for k in (RigTokenKindV6.FRAMES_START,RigTokenKindV6.CONTROLS_START,
                  RigTokenKindV6.CHAINS_START,RigTokenKindV6.CONSTRAINTS_START,
                  RigTokenKindV6.ANCHORS_START,RigTokenKindV6.SKIN_START,RigTokenKindV6.EOS):
            net.axis.kind_head.bias[int(k)]=10.
        events,order=net.axis.generate_events(mem,tokens_per_joint=net.cfg.skin_tokens_per_joint,
            required_joint_count=2,material_joint_addressing=True)
        generated=AXISSequenceV6.from_events(events,device=mem.device)
        assert sorted(order)==[0,1]
        assert int((generated.kind_ids==int(RigTokenKindV6.JOINT)).sum())==2
        replay=net.axis(mem,generated,material_joint_order=order,material_joint_replay=True)
        pos=torch.where(generated.kind_ids[0]==int(RigTokenKindV6.JOINT))[0]
        assert torch.equal(replay["coord_logits"][0,pos-1].argmax(-1),generated.coord_indices[0,pos])


def test_material_part_mass_distinguishes_coincident_sheets_and_preserves_shared_root():
    from types import SimpleNamespace
    from models.rss_vnext.axis_mechanical_part_graph_v1 import AXISMechanicalPartGraphV1
    from models.rss_vnext.native_material_training_v1 import material_component_part_mass_v1
    xyz=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]).repeat(2,1)
    faces=torch.tensor([[0,1,2],[3,4,5]])
    witness=SimpleNamespace(vertices=xyz,faces=faces)
    graph=AXISMechanicalPartGraphV1((0,1),((0,1),(0,2)),torch.tensor([-1,0,1]),2,1)
    skin=torch.tensor([[.2,.8,0.]]*3+[[.4,0.,.6]]*3,requires_grad=True)
    ids,mass=material_component_part_mass_v1(witness,skin,graph)
    assert ids.tolist()==[0,1]
    torch.testing.assert_close(mass,torch.tensor([[.4,0.,.1],[0.,.3,.2]]))
    assert not mass.requires_grad
    shared=SimpleNamespace(vertices=xyz[:3],faces=faces[:1])
    _,mixed=material_component_part_mass_v1(shared,
        torch.tensor([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]]),graph)
    torch.testing.assert_close(mixed,torch.full((1,3),1/3))


def test_material_component_part_unqualified_graph_does_not_mint_loss():
    net,teacher,seq,registry=_case(auxiliary=True)
    configure_material_stage_v1(net,NATIVE_STAGE)
    a=net.native_material_objective_v1(teacher=teacher,sequence=seq,manifest="e"*64,
        registry=registry,negative_budget=64)
    assert "component_part_attention" not in a["terms"]
    assert "part_surface_support" not in a["terms"]
    assert a["part_surface_support_count"]==0
    assert a["component_part_status"]=="NO_QUALIFIED_PART_OR_COMPONENT_BANK"


def test_exact_part_support_penalizes_swaps_inside_one_connected_surface():
    from types import SimpleNamespace
    from models.rss_vnext.axis_mechanical_part_graph_v1 import AXISMechanicalPartGraphV1
    from models.rss_vnext.native_indexed_semantic_part_v1 import native_material_part_support_loss_v1
    from models.rss_vnext.native_material_training_v1 import material_component_part_mass_v1
    graph=AXISMechanicalPartGraphV1((0,1),((0,1),(0,2)),torch.tensor([-1,0,1]),2,1)
    xyz=torch.tensor([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    faces=torch.tensor([[0,1,2],[0,2,3]])
    witness=SimpleNamespace(vertices=xyz,faces=faces)
    # One raw connected square; part 0 is left, part 1 right.
    truth=torch.tensor([[0.,1.,0.],[0.,0.,1.],[0.,0.,1.],[0.,1.,0.]],requires_grad=True)
    swapped=truth.detach()[:,[0,2,1]].clone().requires_grad_()
    # Identical coarse component integrals cannot distinguish these fields.
    _,a=material_component_part_mass_v1(witness,truth,graph)
    _,b=material_component_part_mass_v1(witness,swapped,graph)
    torch.testing.assert_close(a,b)
    fn=lambda p,chunk:native_material_part_support_loss_v1(
        predicted=p[None],target=truth,witness=witness,part_graph=graph,face_chunk=chunk)
    zero,count=fn(truth.detach(),2)
    assert count==2 and zero.item()==0.
    loss,count=fn(swapped,1)
    assert count==2
    torch.testing.assert_close(loss,torch.tensor(.5))
    full,_=fn(swapped,2)
    torch.testing.assert_close(full,loss)
    loss.backward()
    assert swapped.grad.norm()>0 and truth.grad is None
    # Permute raw vertex addresses, keeping the same physical P1 field.
    perm=torch.tensor([2,0,3,1])
    w=SimpleNamespace(vertices=xyz[perm],faces=perm.argsort()[faces])
    reordered,_=native_material_part_support_loss_v1(predicted=swapped.detach()[None,perm],
        target=truth.detach()[perm],witness=w,part_graph=graph)
    torch.testing.assert_close(reordered,loss.detach())


def test_part_support_is_not_dominated_by_large_surface_or_shared_residual():
    from types import SimpleNamespace
    from models.rss_vnext.axis_mechanical_part_graph_v1 import AXISMechanicalPartGraphV1
    from models.rss_vnext.native_indexed_semantic_part_v1 import native_material_part_support_loss_v1
    graph=AXISMechanicalPartGraphV1((0,1),((0,1),(0,2)),torch.tensor([-1,0,1]),2,1)
    xyz=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
        [2.,0.,0.],[2.001,0.,0.],[2.,.001,0.]])
    witness=SimpleNamespace(vertices=xyz,faces=torch.tensor([[0,1,2],[3,4,5]]))
    truth=torch.tensor([[0.,1.,0.]]*3+[[0.,0.,1.]]*3)
    pred=torch.tensor([[0.,1.,0.]]*3+[[1.,0.,0.]]*3)
    loss,count=native_material_part_support_loss_v1(predicted=pred[None],target=truth,
        witness=witness,part_graph=graph)
    # A millionfold area imbalance does not suppress the omitted small part.
    assert count==2
    torch.testing.assert_close(loss,torch.tensor(.5))
    residual=torch.tensor([[1.,0.,0.]]*6)
    value,count=native_material_part_support_loss_v1(predicted=pred[None],target=residual,
        witness=witness,part_graph=graph)
    assert value is None and count==0


def test_native_part_support_reaches_material_axis_and_mira_for_nontrivial_partition():
    # A one-joint CHAIN is a legal parent-contiguous path in AXIS.
    # Joint 0 remains residual, and only joint 1 belongs to PART 0.
    net,teacher,seq,registry=_case(auxiliary=True,body=True,parts=True,part_start=1)
    configure_material_stage_v1(net,NATIVE_STAGE)
    a=net.native_material_objective_v1(teacher=teacher,sequence=seq,manifest="e"*64,
        registry=registry,negative_budget=64)
    assert a["part_surface_support_count"]==1
    support=a["terms"]["part_surface_support"]
    assert support.item()>0.
    grads=torch.autograd.grad(support,(net.tessa.material_domain.surface_decode.weight,
        net.axis.material_joint_value.weight,net.mira.codec.latent_head.weight))
    assert all(bool(torch.isfinite(g).all()) and g.norm()>0 for g in grads)


def test_material_incidence_metric_recovers_split_tetra_without_raw_weld():
    from tests.models.test_rss_vnext_native_incidence_authority_v1 import split_tetra
    from models.rss_vnext.material_incidence_v1 import propose_material_incidence_v1,native_incidence_relation_loss_v1
    w=split_tetra()
    reps=w.incidence_vertex_representatives
    _,ids=torch.unique(reps,return_inverse=True)
    embedding=(2.*torch.nn.functional.one_hot(ids).float()).requires_grad_()
    a=propose_material_incidence_v1(embedding,w.vertices[None],w.faces,max_pairs=100)
    assert a["status"]=="UNQUALIFIED_INCIDENCE_PROPOSAL"
    assert a["quotient_vertex_count"]==4 and a["raw_vertex_count"]==12
    assert a["quotient_fan"]["boundary_edge_count"]==0 and a["exact_coordinate_agreement"]
    assert torch.equal(a["representatives"][:,None]==a["representatives"][None,:],
                       reps[:,None]==reps[None,:])
    assert torch.equal(w.faces,torch.arange(12).reshape(4,3))
    # Same relation under reindexing, with no source representative ordinal.
    perm=torch.randperm(12,generator=torch.Generator().manual_seed(2))
    b=propose_material_incidence_v1(embedding[perm],w.vertices[None,perm],
        perm.argsort()[w.faces],max_pairs=100)
    assert torch.equal(b["representatives"][:,None]==b["representatives"][None,:],
                       reps[perm,None]==reps[None,perm])
    loss=native_incidence_relation_loss_v1(embedding,w,negative_budget=100,seed=0)
    assert loss["positive_count"]==12
    unknown=replace(w,incidence_vertex_representatives=None,incidence_evidence_sha256="")
    assert native_incidence_relation_loss_v1(embedding,unknown,negative_budget=100,seed=0) is None


def test_material_incidence_coincident_negative_and_nontransitive_hold():
    from types import SimpleNamespace
    from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
    from models.rss_vnext.material_incidence_v1 import native_incidence_relation_loss_v1,propose_material_incidence_v1
    xyz=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]).repeat(2,1)
    faces=torch.arange(6).reshape(2,3)
    w=NativeFaceLayerSamplesV1(xyz,faces,torch.zeros(2,dtype=torch.long),torch.arange(2),
        torch.arange(2),torch.full((2,3),1/3),"a"*64,"b"*64,torch.arange(6),"c"*64)
    e=(2.*torch.eye(6)).requires_grad_()
    a=native_incidence_relation_loss_v1(e,w,negative_budget=64,seed=2)
    assert a["positive_count"]==0 and a["coincident_negative_count"]==3
    a["loss"].backward()
    assert e.grad.norm()>0
    p=propose_material_incidence_v1(e.detach(),xyz[None],faces,max_pairs=64)
    assert p["quotient_vertex_count"]==6
    bad=torch.tensor([[0.],[.75],[1.5],[4.],[6.],[8.]])
    assert propose_material_incidence_v1(bad,xyz[None],faces,max_pairs=64)["status"]=="INCIDENCE_NONTRANSITIVE_HOLD"
    assert propose_material_incidence_v1(torch.zeros_like(bad),xyz[None],faces,max_pairs=2)["status"]=="INCIDENCE_PAIR_BUDGET_HOLD"
    collapsed=torch.tensor([[0.],[0.],[3.],[5.],[7.],[9.]])
    assert propose_material_incidence_v1(collapsed,xyz[None],faces,max_pairs=64)["status"].startswith("INCIDENCE_QUOTIENT_HOLD")


def test_material_incidence_native_codec_actual_encoder_decoder_gradients():
    from tests.models.test_rss_vnext_native_incidence_authority_v1 import split_tetra
    net,_,_,_=_case()
    domain=net.tessa.material_domain
    w=split_tetra()
    z=domain.encode_native(witness=w,skin=torch.full((12,2),.5),
        joint_xyz=torch.tensor([[0.,0.,0.],[0.,.5,0.]]),parents=torch.tensor([-1,0]),
        role_ids=torch.tensor([-1,-1]),frames=torch.tensor([[1.,0.,0.,0.,1.,0.]]*2),
        dof=torch.zeros(2,9))
    out=domain.decode(z)
    terms=domain.topology_loss(out,w,negative_budget=64,seed=0,max_wedges=2048)
    g=torch.autograd.grad(terms["incidence_relation"],(domain.incidence_head.weight,
        domain.incidence_graph.weight,domain.surface_code[-1].weight))
    assert all(bool(torch.isfinite(v).all()) and v.norm()>0 for v in g)
    raw=replace(w,incidence_vertex_representatives=None,incidence_evidence_sha256="")
    assert "incidence_relation" not in domain.topology_loss(out,raw,negative_budget=64,seed=0,max_wedges=2048)


def test_material_incidence_vectorized_pair_enumeration_matches_exhaustive():
    from models.rss_vnext.material_incidence_v1 import _within_groups
    gen=torch.Generator().manual_seed(13)
    for ids in (torch.arange(7),torch.zeros(7,dtype=torch.long),
                torch.randint(0,5,(37,),generator=gen)):
        p=torch.triu_indices(len(ids),len(ids),1).T
        expected=p[ids[p[:,0]]==ids[p[:,1]]]
        actual=_within_groups(ids,max_pairs=1000)
        assert torch.equal((actual[:,0]*len(ids)+actual[:,1]).sort().values,
                           expected[:,0]*len(ids)+expected[:,1])
    with pytest.raises(ValueError,match="PAIR_BUDGET_HOLD"):
        _within_groups(torch.zeros(100,dtype=torch.long),max_pairs=20)


def test_material_common_rest_lifts_class_mean_and_preserves_raw_gradient():
    from models.rss_vnext.material_incidence_v1 import material_common_rest_v1
    xyz=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[.2,0.,0.],[1.,1.,0.]]],requires_grad=True)
    reps=torch.tensor([0,1,0,3])
    rest=material_common_rest_v1(xyz,reps)
    torch.testing.assert_close(rest,torch.tensor([[[.1,0.,0.],[1.,0.,0.],[.1,0.,0.],[1.,1.,0.]]]))
    assert torch.equal(rest[:,0],rest[:,2])
    assert rest.shape==xyz.shape and torch.equal(xyz.detach()[0,2],torch.tensor([.2,0.,0.]))
    rest[0,0,0].backward()
    torch.testing.assert_close(xyz.grad[0,:,0],torch.tensor([.5,0.,.5,0.]))
    perm=torch.tensor([2,3,0,1])
    q=material_common_rest_v1(xyz.detach()[:,perm],perm.argsort()[reps[perm]])
    torch.testing.assert_close(q,rest.detach()[:,perm])


def test_material_seam_skin_contrast_preserves_source_disagreement_and_audits_lbs():
    from models.rss_vnext.material_incidence_v1 import (
        material_common_rest_v1,native_material_seam_skin_loss_v1,audit_material_seam_skin_v1)
    from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
    xyz=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
        [1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    faces=torch.arange(6).reshape(2,3)
    reps=torch.tensor([0,1,2,1,4,2])
    w=NativeFaceLayerSamplesV1(xyz,faces,torch.zeros(2,dtype=torch.long),
        torch.zeros(2,dtype=torch.long),torch.arange(2),torch.full((2,3),1/3),
        "a"*64,"b"*64,reps,"c"*64)
    gt=torch.tensor([[.5,.5],[1.,0.],[.5,.5],[0.,1.],[.5,.5],[.5,.5]],requires_grad=True)
    correct,n=native_material_seam_skin_loss_v1(predicted=gt.detach()[None],target=gt,witness=w)
    assert n==2 and correct.item()==0.
    # Blindly averaging a measured skin discontinuity would corrupt truth.
    averaged=torch.full((1,6,2),.5,requires_grad=True)
    loss,n=native_material_seam_skin_loss_v1(predicted=averaged,target=gt,witness=w)
    torch.testing.assert_close(loss,torch.tensor(.25))
    loss.backward()
    assert averaged.grad.norm()>0 and gt.grad is None
    a=audit_material_seam_skin_v1(xyz[None],gt.detach()[None],reps)
    assert a["exact_common_rest"] and not a["exact_shared_skin"]
    assert a["max_representative_skin_l1"]==2.
    assert not a["algebraic_lbs_identity_sufficient"]
    b=audit_material_seam_skin_v1(xyz[None],averaged.detach(),reps)
    assert b["algebraic_lbs_identity_sufficient"]
    # Equality of rest and skin rows is sufficient even with different
    # arbitrary joint matrices, without a finite pose-sampling claim.
    from models.rss_vnext.animation_ready_mesh import posed_lbs_from_joint_matrices
    matrices=torch.randn(1,4,2,4,4,generator=torch.Generator().manual_seed(8))
    matrices[...,3,:]=torch.tensor([0.,0.,0.,1.])
    posed=posed_lbs_from_joint_matrices(xyz[None],averaged.detach(),matrices)
    assert torch.equal(posed,posed[:,:,reps])
    raw=replace(w,incidence_vertex_representatives=None,incidence_evidence_sha256="")
    assert native_material_seam_skin_loss_v1(predicted=averaged,target=gt,witness=raw)==(None,0)


def test_native_material_common_rest_uses_same_projection_in_stationary_helper():
    from tests.models.test_rss_vnext_native_incidence_authority_v1 import split_tetra
    from models.rss_vnext.native_material_training_v1 import _material_native_common_rest_v1
    from models.rss_vnext.material_domain_v1 import MaterialDecodeV1
    w=split_tetra()
    raw=w.vertices[None]+torch.arange(12).view(1,12,1)*.001
    out=MaterialDecodeV1(raw,torch.zeros(1,12,8),torch.zeros(1,2,8),
        torch.zeros(12,32),torch.zeros(1,12,3,16),torch.zeros(1,1,8))
    projected=_material_native_common_rest_v1(out,w)
    assert torch.equal(projected.xyz,projected.xyz[:,w.incidence_vertex_representatives])
    assert projected.surface_h is out.surface_h and projected.edge_embedding is out.edge_embedding
    assert not torch.equal(projected.xyz,raw)


def test_material_seam_audit_identity_map_has_no_measured_seam():
    from models.rss_vnext.material_incidence_v1 import audit_material_seam_skin_v1
    xyz=torch.zeros(1,3,3)
    skin=torch.full((1,3,2),.5)
    a=audit_material_seam_skin_v1(xyz,skin,torch.arange(3))
    assert a["shared_class_count"]==0
    assert a["exact_common_rest"] and a["exact_shared_skin"]
    assert not a["algebraic_lbs_identity_sufficient"]
    assert a["max_representative_skin_l1"]==0.


def test_material_compiler_quotient_replay_binds_raw_and_common_geometry():
    from models.rss_vnext.material_incidence_v1 import (
        replay_material_incidence_geometry_v1,material_common_rest_v1)
    # Two raw triangles, shared quotient edge; disconnected raw graph.
    raw=torch.tensor([[[0.,0.,0.],[.4,0.,0.],[0.,.4,0.],
                       [.42,0.,0.],[.4,.4,0.],[0.,.42,0.]]])
    faces=torch.tensor([[0,1,2],[3,4,5]])
    reps=torch.tensor([0,1,2,1,4,2])
    edge=torch.zeros(6,32)
    edge[3:,:16]=10.
    edge[:,16]=torch.arange(6.)
    face=torch.zeros(1,6,3,16)
    for j in range(6):
        face[0,j,j%3,0]=4.
    inc=2.*torch.nn.functional.one_hot(reps,num_classes=16).float()
    common=material_common_rest_v1(raw,reps)
    kw=dict(raw_xyz=raw,rest_xyz=common,edge_embedding=edge,face_embedding=face,
        incidence_embedding=inc,representatives=reps,faces=faces,max_candidates=64,max_wedges=64)
    result=replay_material_incidence_geometry_v1(**kw)
    assert result["raw_vertex_count"]==6 and result["quotient_vertex_count"]==4
    assert result["quotient_fan"]["boundary_edge_count"]==4
    assert result["max_projection_displacement"]>0 and result["exact_common_rest"]
    with pytest.raises(ValueError,match="COMMON_REST_REPLAY_DRIFT"):
        replay_material_incidence_geometry_v1(**{**kw,"rest_xyz":raw})
    with pytest.raises(ValueError,match="REPRESENTATIVE_REPLAY_DRIFT"):
        replay_material_incidence_geometry_v1(**{**kw,"representatives":torch.arange(6)})


def test_native_material_appearance_receipt_gradient_and_face_address():
    from models.rss_vnext.native_material_appearance_v1 import NativeMaterialAppearanceV1
    net,teacher,seq,registry=_case()
    w=teacher.source_face_witness
    a=NativeMaterialAppearanceV1(torch.arange(len(w.faces)),
        torch.full((len(w.faces),3),1/3),torch.tensor([[.8,.1,.3,.4]]).expand(len(w.faces),-1).clone(),
        torch.ones(len(w.faces)),"c"*64)
    teacher=replace(teacher,native_material_appearance=a)
    key=teacher.source_qualification_key+":native_material_appearance"
    configure_material_stage_v1(net,NATIVE_STAGE)
    args=dict(teacher=teacher,sequence=seq,manifest="e"*64,negative_budget=64)
    with pytest.raises(ValueError,match="APPEARANCE_NOT_ADMITTED"):
        net.native_material_objective_v1(**args,registry=registry)
    registry={**registry,key:a.receipt_fields(w,manifest="e"*64,source_key=teacher.source_qualification_key)}
    result=net.native_material_objective_v1(**args,registry=registry)
    domain=net.tessa.material_domain
    grads=torch.autograd.grad(result["terms"]["native_material_appearance"],
        (domain.appearance_in.weight,domain.surface_decode.weight,domain.appearance_query[-1].weight))
    assert all(bool(torch.isfinite(g).all()) and g.norm()>0 for g in grads)
    # Same physical triangle, distinct decoded raw sheet features.
    xyz=torch.tensor([[[0.,0.,0.],[.5,0.,0.],[0.,.5,0.]]]).repeat(1,2,1)
    features=torch.randn(1,6,domain.width,generator=torch.Generator().manual_seed(8))
    tri=torch.arange(6).reshape(2,3)
    bary=torch.tensor([[.2,.3,.5],[.2,.3,.5]])
    logits=domain.query_appearance(features,xyz,tri,bary)
    assert not torch.allclose(logits[0],logits[1])
    p=torch.tensor([2,0,1])
    torch.testing.assert_close(logits,domain.query_appearance(features,xyz,tri[:,p],bary[:,p]))


def test_material_appearance_lattice_uses_actual_addressed_features():
    from models.rss_vnext.surface_appearance_lattice_v1 import query_surface_appearance_lattice_v1
    class Iris:
        def query(self,planes,points):
            return {"H":points}
    xyz=torch.tensor([[[0.,0.,0.],[.5,0.,0.],[0.,.5,0.]]]).repeat(1,2,1)
    faces=torch.arange(6).reshape(2,3)
    def graphics(h):
        return torch.cat((h,torch.full_like(h[...,:1],.7),torch.zeros_like(h[...,:1])),-1)
    def material(ids,bary):
        x=(ids[:,0]>=3).float()
        return torch.stack((x,1.-x,bary[:,0],x*2.-1.,x*.1),-1)
    n,logits,opacity=query_surface_appearance_lattice_v1(rest_xyz=xyz,faces=faces,
        scene_triplanes=torch.zeros(1,3,1,1,1),iris=Iris(),graphics_head=graphics,
        material_query=material,material_opacity=True)
    assert torch.all(logits[0,:,0]==0) and torch.all(logits[1,:,0]==1)
    assert torch.all(logits[...,3]==.7)
    assert torch.all(opacity[0]==-1) and torch.all(opacity[1]==1)


def test_material_checkpoint_dispatch_uses_actual_generated_scene_encoder_without_seeded_forward(monkeypatch):
    from models.rss_vnext.native_material_training_v1 import (
        MATERIAL_DISPATCH_POLICY_V1,MATERIAL_DISPATCH_STEPS_V1,material_dispatch_seed_v1)
    from models.rss_vnext.material_domain_v1 import MATERIAL_MESH_ABI_V1
    cfg=replace(RSSvNextConfig.tiny_for_test(),tessa_surface_requirement="REQUIRE_EXPLICIT_MATERIAL")
    net=model(cfg).eval()
    img,cam=sample()
    img=torch.rand(1,2,4,16,16)
    gen=torch.rand(1,6,4,16,16)
    from models.rss_vnext.realsas_virtual_camera_policy_v1 import target_canonical_and_six_cameras_v1
    _,gc=target_canonical_and_six_cameras_v1(batch_size=1)
    normals=torch.rand(1,6,3,16,16)*2-1
    # Execute the real shared-H encoder. Only the stochastic decoder is
    # controlled because random untrained weights cannot prove a puppet.
    original=net.encode_generated_multiview
    captured={}
    def encode(*a,**kw):
        state=original(*a,**kw)
        captured["state"]=state
        return state
    monkeypatch.setattr(net,"encode_generated_multiview",encode)
    def retired(*a,**kw):
        raise AssertionError("old seeded forward must never execute")
    monkeypatch.setattr(net,"forward_generated_multiview",retired)
    def candidate(state,**kw):
        assert state is captured["state"]
        assert kw["steps"]==MATERIAL_DISPATCH_STEPS_V1
        assert kw["generator"].initial_seed()==material_dispatch_seed_v1("a"*64,"b"*64)
        assert kw["executable_constraint_operators"]==()
        return dict(state=state,topology_candidate_abi=MATERIAL_MESH_ABI_V1)
    monkeypatch.setattr(net,"propose_material_candidate_v1",candidate)
    args=dict(generated_rgba=gen,generated_cameras=gc,generated_normals=normals,
        generation_checkpoint_sha256="b"*64,source_binding_sha256="a"*64,
        generate_controls=True,executable_constraint_operators=())
    result=net.propose_teacher_free(img,cam,**args)
    assert result["state"].scene_conditioning_authority=="GENERATED_SIX_VIEW_SHARED_SCENE"
    assert result["state"].observed_rgba.shape[1]==2
    assert result["material_dispatch"]["policy"]==MATERIAL_DISPATCH_POLICY_V1
    def hold(*a,**kw):
        raise ValueError("MATERIAL_FLOW_COUNT_BUDGET_HOLD")
    monkeypatch.setattr(net,"propose_material_candidate_v1",hold)
    result=net.propose_teacher_free(img,cam,**args)
    assert result["mesh_status"]=="ABSTAIN" and result["mesh_candidate"] is None
    assert result["mesh_failure"]=="MATERIAL_FLOW_COUNT_BUDGET_HOLD"
    assert result["structural_token_proposal"].shape==(1,0)
    from compiler.rss_vnext.workers.rss_vnext_shape_executor_v4 import (
        _tessa_candidate_tensors_v1,_raw_axis_mira_candidates_v1)
    _,receipt=_tessa_candidate_tensors_v1(result)
    assert not receipt["tessa_mesh_candidate_present"]
    _,receipt=_raw_axis_mira_candidates_v1(result)
    assert receipt["axis_mira_control_status"]=="ABSTAIN_NO_VALID_PREDICTED_MESH"
    with pytest.raises(ValueError,match="LEGACY_OR_UNSUPPORTED_OPTION"):
        net.propose_teacher_free(img,cam,**args,max_topology_tokens=20)
    with pytest.raises(ValueError,match="LEGACY_OR_UNSUPPORTED_OPTION"):
        net.propose_teacher_free(img,cam,**args,flexicubes_extractor=object())


def test_material_dispatch_seed_exact_and_source_dependent():
    from models.rss_vnext.native_material_training_v1 import material_dispatch_seed_v1
    a=material_dispatch_seed_v1("a"*64,"b"*64)
    assert a==material_dispatch_seed_v1("a"*64,"b"*64)
    assert a!=material_dispatch_seed_v1("b"*64,"b"*64)
    assert a!=material_dispatch_seed_v1("a"*64,"c"*64)
    with pytest.raises(ValueError,match="SOURCE_GENERATION_PIN"):
        material_dispatch_seed_v1("invalid","b"*64)


def test_complete_carrier_detects_texel_in_sparse_H_sampling_nullspace():
    from models.iris.vnext.scene_core_v1 import LocalEvidenceFieldV1
    net,_,_,_=_case()
    flow=net.tessa.material_domain.flow.eval()
    # Real default grid/plane resolution, even with test feature width.
    xyz=net._make_query_grid(8)
    planes=torch.zeros(1,3,net.cfg.iris.plane_channels,32,32)
    mutated=planes.clone()
    # A cell not touched by either neighboring endpoint-grid samples.
    mutated[0,0,0,14,16]=1.
    raw=LocalEvidenceFieldV1.sample_triplanes
    assert torch.equal(raw(planes,xyz),raw(mutated,xyz))
    fine=torch.tensor([[[2*(16+.5)/32-1,2*(14+.5)/32-1,0.]]])
    assert not torch.equal(raw(planes,fine),raw(mutated,fine))
    h=torch.zeros(1,512,net.cfg.iris.local_feature_dim)
    a=flow._condition_memory(h,xyz,planes)
    b=flow._condition_memory(h,xyz,mutated)
    assert a.shape[1]==512+3*32*32
    assert torch.equal(a[:,:512],b[:,:512])
    assert int(((a-b).abs().amax(-1)>0).sum())==1
    # Both velocity banks and count consume the same complete memory.
    z=MaterialLatentsV1(torch.randn(1,6,flow.latent),torch.randn(1,2,flow.latent))
    x=flow.velocity(z,torch.tensor(.3),h,query_xyz=xyz,scene_triplanes=planes)
    y=flow.velocity(z,torch.tensor(.3),h,query_xyz=xyz,scene_triplanes=mutated)
    assert not torch.equal(x.surface,y.surface)
    assert not torch.equal(x.articulation,y.articulation)
    assert not torch.equal(flow.count(a.mean(1)),flow.count(b.mean(1)))
    with pytest.raises(ValueError,match="CONDITION_PLANE_DOMAIN"):
        flow.velocity(z,torch.tensor(.3),h,query_xyz=xyz,scene_triplanes=planes[:,:,:0])


def test_trial_record_codec_uses_existing_native_surface_and_articulation_encoder():
    from models.rss_vnext.material_domain_v1 import MaterialDomainV1
    from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1
    net,teacher,seq,registry=_case()
    old=net.tessa.material_domain
    domain=MaterialDomainV1(width=old.width,latent_width=old.latent-3,heads=4,
        pool_tokens=4,layers=1,axis_width=old.axis_projection.out_features,
        axis_surface_tokens=old.axis_pool_queries.shape[1],role_count=old.role_count,
        vertex_cap=old.vertex_cap,joint_cap=old.joint_cap,
        plane_channels=old.flow.condition_plane_channels,
        record_policy=MaterialRecordPolicyV1((-1.,-1.,-1.),.5,4),record_code_width=24,
        record_image_width=net.cfg.iris.image_token_dim)
    w=teacher.source_face_witness
    z,t=domain.encode_native_records_v1(witness=w,skin=teacher.native_skin,
        joint_xyz=torch.tensor([[0.,0.,0.],[0.,.5,0.]]),parents=torch.tensor([-1,0]),
        role_ids=torch.full((2,),-1,dtype=torch.long),
        frames=torch.tensor([[1.,0.,0.,0.,1.,0.]]).repeat(2,1),dof=torch.zeros(2,9))
    out,terms=domain.native_record_objective_v1(z,t,w,negative_budget=64,seed=0)
    (sum(terms.values())+out.articulation_h.square().mean()).backward()
    assert domain.surface_in.weight.grad is not None
    assert domain.articulation_code[-1].weight.grad is not None
    assert domain.record_codec.encode_code.weight.grad is not None
    assert domain.record_pointer.stop.weight.grad is not None


    # Exercise existing unified trainer, actual AXIS and MIRA, on the same
    # explicit trial domain. No separate product/trainer implementation.
    net.tessa.material_domain=domain
    registry["qualified:material_codec"].update(
        material_teacher_fields_v1(net,teacher,seq,"e"*64))
    configure_material_stage_v1(net,NATIVE_STAGE)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=1e-3)
    trial=NativeMaterialTrainerV1(net,opt,NATIVE_STAGE).train_step(
        teacher=teacher,sequence=seq,manifest="e"*64,registry=registry,negative_budget=64,seed=1)
    assert trial["authority"]=="NATIVE_RECORD_TEACHER_FORCED_CODEC_NOT_GENERATED_MESH"
    assert trial["skin"].shape==(1,len(w.vertices),2)
    assert "record_count" in trial["terms"] and "record_stop" in trial["terms"]
    assert "edge" not in trial["terms"]
    assert domain.face_head.weight.grad is None and not domain.face_head.weight.requires_grad
    for param in (domain.record_codec.encode_code.weight,domain.record_pointer.stop.weight,
            domain.record_coupler.decoder[0].s_read.in_proj_weight,
            domain.record_coupler.decoder[0].a_read.in_proj_weight,
            net.axis.coord_head.weight,net.mira.codec.latent_head.weight):
        assert param.grad is not None and torch.isfinite(param.grad).all()
    owners=configure_material_stage_v1(net,FLOW_STAGE)
    assert owners and all(n.startswith("tessa.material_domain.flow.") for n in owners)
    assert any(n.startswith("tessa.material_domain.flow.conditioner.") for n in owners)
    image,camera=sample()
    with torch.no_grad():
        state,_,_=net.encode_observations(image,camera)
    with pytest.raises(ValueError,match="PROPOSAL_REQUIRED"):
        net.material_flow_objective_v1(state=state,teacher=teacher,sequence=seq,
            manifest="e"*64,registry=registry)

    # Stationary FSQ no longer rejects the new representation categorically.
    # A forged receipt and teacher-forced native training still cannot pass
    # the free topology check. Force an actual wrong count for all records.
    with torch.no_grad():
        domain.record_codec.count_head.weight.zero_()
        domain.record_codec.count_head.bias.fill_(-100.)
        domain.record_codec.count_head.bias[-1]=100.
        domain.record_pointer.stop.weight.zero_()
        domain.record_pointer.stop.bias.fill_(100.)
    configure_material_stage_v1(net,TOKEN_STAGE)
    fields=material_stationary_fields_v1(net,teacher,seq,"e"*64)
    assert fields["schema"]=="RSSvNext.NativeMaterialRecordStationaryFSQ.v1"
    registry["qualified:material_stationary_fsq"]={**fields,
        "max_admitted_source_codec_weight_mae":1.,
        "max_record_replay_faces":64,"max_record_replay_steps_per_owner":16,
        "max_record_native_position_error":1.}
    with pytest.raises(ValueError,match="MATERIAL_RECORD_NATIVE_FREE_(COUNT|FACE)_HOLD"):
        net.material_token_objective_v1(teacher=teacher,sequence=seq,manifest="e"*64,registry=registry)
    assert all(n.startswith(("axis.skin_embedding.","axis.skin_code_head."))
               for n,p in net.named_parameters() if p.requires_grad)


def test_record_trial_config_selects_real_owner_and_roundtrips_checkpoint(tmp_path):
    from dataclasses import asdict
    from hashlib import sha256
    from models.rss_vnext.inference_checkpoint_v1 import (
        _load_config,checkpoint_payload_v1,load_inference_checkpoint_v1,
    )
    from models.rss_vnext.model_config_archive_v1 import matches_model_config_digest_v1
    from compiler.rss_vnext.workers.rss_vnext_material_record_release_v1 import resolve_record_pointer_checkpoint_v1
    from compiler.rss_vnext.workers.rss_vnext_material_record_replay_v1 import record_pointer_state_sha256_v1
    import json
    base=RSSvNextConfig.tiny_for_test()
    cfg=replace(base,tessa_surface_requirement="OPTIONAL_RESEARCH",
        material_domain_policy="ADAPTIVE_RECORD_NATIVE_TRIAL_V7",
        material_record_cell_spacing=.5,material_record_max_vertices=4,material_record_code_width=24)
    net=model(cfg).eval()
    domain=net.tessa.material_domain
    assert domain.record_codec is not None and domain.record_codec.policy.max_vertices==4
    assert domain.record_codec.code_width==24
    from models.rss_vnext.material_record_flow_v1 import MaterialRecordFlowV1
    assert type(domain.flow) is MaterialRecordFlowV1
    assert domain.flow.surface_width==domain.record_codec.code_width
    assert domain.flow.articulation_width==domain.latent
    assert not hasattr(domain.flow,"condition_plane_channels")
    assert domain.flow.conditioner.image_width==cfg.iris.image_token_dim
    from models.rss_vnext.material_record_pose_v1 import MaterialCanonicalPoseBridgeV1
    assert type(domain.record_pose_bridge) is MaterialCanonicalPoseBridgeV1
    from models.rss_vnext.material_record_edit_policy_v1 import MaterialEditPolicyV1
    assert type(domain.record_edit_policy) is MaterialEditPolicyV1
    configure_material_stage_v1(net,NATIVE_STAGE)
    assert not any(p.requires_grad for p in domain.record_pose_bridge.parameters())
    assert not any(p.requires_grad for p in domain.record_edit_policy.parameters())
    net.eval()
    old=asdict(base)
    # A pre-record archive predates both record and native capacity fields.
    # Do not manufacture a hybrid historical/new keyset.
    from models.rss_vnext.inference_checkpoint_v1 import (
        _RECORD_ADDED_CONFIG_DEFAULTS,_NATIVE_CAPACITY_ADDED_CONFIG_DEFAULTS,
        _NATIVE_DOWNSTREAM_ADDED_CONFIG_DEFAULTS,
    )
    for k in ("material_native_graph_readout_policy",*_RECORD_ADDED_CONFIG_DEFAULTS,
            *_NATIVE_CAPACITY_ADDED_CONFIG_DEFAULTS,*_NATIVE_DOWNSTREAM_ADDED_CONFIG_DEFAULTS):
        del old[k]
    assert _load_config(old)==base
    hybrid=dict(old,material_flow_hidden_dim=0)
    with pytest.raises(RuntimeError,match="CONFIG_KEYS"):
        _load_config(hybrid)
    historical=sha256(json.dumps(old,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()
    assert matches_model_config_digest_v1(base,historical)
    assert not matches_model_config_digest_v1(cfg,historical)
    with pytest.raises(ValueError,match="RECORD_TRIAL_CONFIG"):
        replace(cfg,tessa_surface_requirement="REQUIRE_SIGNED_IRIS_SURFACE").validate()
    with pytest.raises(ValueError,match="RECORD_DISABLED_FIELDS"):
        replace(base,material_record_max_vertices=4).validate()
    path=tmp_path/"record.pt"
    torch.save(checkpoint_payload_v1(net),path)
    pin=sha256(path.read_bytes()).hexdigest()
    frozen=load_inference_checkpoint_v1(path,expected_sha256=pin,vision_encoder=net.vision,product_mode=False)
    assert frozen.cfg==cfg
    assert frozen.tessa.material_domain.record_codec is not None
    assert type(frozen.tessa.material_domain.flow) is MaterialRecordFlowV1
    assert type(frozen.tessa.material_domain.record_pose_bridge) is MaterialCanonicalPoseBridgeV1
    assert type(frozen.tessa.material_domain.record_edit_policy) is MaterialEditPolicyV1
    pointer=resolve_record_pointer_checkpoint_v1(path,trusted_checkpoint_sha256=pin,max_bytes=path.stat().st_size*2)
    assert pointer.pointer_sha256==record_pointer_state_sha256_v1(frozen.tessa.material_domain.record_pointer)
    with pytest.raises(ValueError,match="DOWNSTREAM_MIGRATION_REQUIRED"):
        frozen.propose_teacher_free(None,None)


def test_record_flow_external_proposal_binding_and_actual_condition_owner():
    from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1,tensor_pin_v1
    from models.rss_vnext.native_material_training_v1 import record_proposal_binding_fields_v1
    net,teacher,seq,registry=_case()
    base=net.cfg
    cfg=replace(base,tessa_surface_requirement="OPTIONAL_RESEARCH",
        material_domain_policy="ADAPTIVE_RECORD_NATIVE_TRIAL_V7",
        material_record_cell_spacing=.5,material_record_max_vertices=4,material_record_code_width=24)
    net=model(cfg)
    registry["qualified:material_codec"].update(material_teacher_fields_v1(net,teacher,seq,"e"*64))
    configure_material_stage_v1(net,FLOW_STAGE)
    image,camera=sample()
    with torch.no_grad():
        state,_,_=net.encode_observations(image,camera)
    # Synthetic fixture ONLY: registry rows emulate independently admitted
    # producer evidence to exercise the real trainer, not actual TRELLIS.
    grid=torch.eye(4);grid[:3,:3]*=.25;grid[:3,3]=-.5
    p=MaterialShapeProposalV1(tensor_pin_v1(state.observed_rgba[:,0]),"b"*40,"c"*64,"d"*64,4,
        torch.tensor([[0,0,0],[1,1,1]]),torch.randn(2,32),
        torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.]]),torch.tensor([[0,1,2]]),grid,torch.eye(4))
    registry["qualified:material_flow"]=material_flow_fields_v1(net,teacher,state,"e"*64,proposal=p)
    kw=dict(state=state,teacher=teacher,sequence=seq,manifest="e"*64,registry=registry,proposal=p)
    with pytest.raises(ValueError,match="UPSTREAM_PROPOSAL_NOT_ADMITTED"):
        net.material_flow_objective_v1(**kw)
    registry["qualified:record_proposal"]={**record_proposal_binding_fields_v1(state,p),
        "upstream_execution_qualified":True,"dataset_manifest_sha256":"e"*64,
        "source_qualification_key":"qualified"}
    with pytest.raises(ValueError,match="FLOW_SOURCE_BINDING"):
        net.material_flow_objective_v1(**{**kw,"proposal":replace(p,features=p.features+1.)})
    with pytest.raises(ValueError,match="FLOW_SOURCE_BINDING"):
        net.material_flow_objective_v1(**{**kw,"state":replace(state,observed_image_tokens=state.observed_image_tokens+.1)})
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=1e-3)
    result=NativeMaterialTrainerV1(net,opt,FLOW_STAGE).train_step(**kw,generator=torch.Generator().manual_seed(11))
    assert torch.isfinite(result["loss"])
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
        for p in net.tessa.material_domain.flow.conditioner.parameters())
    assert all(p.grad is None for p in net.axis.parameters())
    assert all(p.grad is None for p in net.tessa.material_domain.record_codec.parameters())


def test_record_bind_mechanics_shared_actual_axis_mira_replay(monkeypatch):
    from models.rss_vnext.native_material_training_v1 import run_generated_material_mechanics_v1
    net,teacher,seq,registry=_case()
    cfg=replace(net.cfg,tessa_surface_requirement="OPTIONAL_RESEARCH",
        material_domain_policy="ADAPTIVE_RECORD_NATIVE_TRIAL_V7",
        material_record_cell_spacing=.5,material_record_max_vertices=4,material_record_code_width=24)
    net=model(cfg).eval()
    d=net.tessa.material_domain
    w=teacher.source_face_witness
    # A controlled synthetic causal event stream, not a trained free-run
    # claim. The actual AXIS causal replay and both MIRA decodes execute.
    events=[]
    for i in range(seq.kind_ids.shape[1]):
        events.append(RigProgramEventV6(RigTokenKindV6(int(seq.kind_ids[0,i])),
            coord_indices=tuple(seq.coord_indices[0,i].tolist()),
            pointer_a=int(seq.pointer_a[0,i]),pointer_b=int(seq.pointer_b[0,i]),
            pointer_c=int(seq.pointer_c[0,i]),aux_type_id=int(seq.aux_type_ids[0,i]),
            dof_mask=tuple(seq.dof_masks[0,i].tolist()),frame_6d=tuple(seq.frame_6d[0,i].tolist()),
            scalar_params=tuple(seq.scalar_params[0,i].tolist()),
            skin_code_id=int(seq.skin_code_ids[0,i]),anchor_parent_kind=int(seq.anchor_parent_kind[0,i])))
    def generate(memory,**kwargs):
        assert kwargs["required_joint_count"]==2 and kwargs["material_joint_addressing"]
        return tuple(events),(1,0)
    monkeypatch.setattr(net.axis,"generate_events",generate)
    x=w.vertices[None]
    h=torch.randn(1,len(w.vertices),d.width)
    ah=torch.randn(1,2,d.width)
    out=d.record_mechanics_view_v1(x,h,ah)
    r=run_generated_material_mechanics_v1(net,out,w.faces,executable_constraint_operators=())
    assert torch.equal(r["emitted_articulation"],ah[:,[1,0]])
    assert r["hard"].shape==(1,len(w.vertices),2)
    torch.testing.assert_close(r["hard"],r["skin"],atol=5.e-5,rtol=0.)
    assert r["parents"]==(-1,0)
    # Changing topology recomputes the actual surface conditioning.
    other=run_generated_material_mechanics_v1(net,out,w.faces[:1],executable_constraint_operators=())
    assert not torch.equal(r["components"],other["components"])

    # Real hard MIRA seed on edited A addresses, followed by fresh actual
    # causal replay and hard MIRA on reconstructed B. Controlled event
    # fixture only; no free-generation claim.
    from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1
    from models.rss_vnext.material_record_edit_v1 import MaterialEditPlanV1,prepare_material_edit_v1
    from models.rss_vnext.native_material_training_v1 import reevaluate_record_edit_v1
    from models.rss_vnext.material_record_pose_v1 import bind_to_canonical_v1
    memory=torch.randn(1,7,d.width)
    matrices=d.record_pose_bridge.matrices(r["emitted_articulation"],memory,r["joint_xyz"],r["parents"])
    a=bind_to_canonical_v1(x[0],r["hard"][0],matrices).detach()
    # A synthetic predicted pose fixture, not a source->generated map.
    proposal=MaterialShapeProposalV1("a"*64,"b"*40,"c"*64,"d"*64,2,
        torch.tensor([[0,0,0]]),torch.zeros(1,32),a,w.faces,
        torch.eye(4),torch.eye(4))
    bootstrap=dict(authority="UNQUALIFIED_RECORD_BIND_MECHANICS_BOOTSTRAP",
        mechanics=r,bind_view=out,condition_memory=memory,canonical_skin_matrices=matrices)
    feature=h[0].detach().requires_grad_()
    surface=prepare_material_edit_v1(proposal,feature,MaterialEditPlanV1(),
        record_capacity=4,max_vertices=20,max_faces=20)
    fresh=reevaluate_record_edit_v1(net,bootstrap,surface,min_singular_value=.01)
    assert fresh["mechanics"] is not r
    assert fresh["provisional_a_skin"].shape==r["hard"].shape
    assert not fresh["compiler_admission"]
    assert torch.isfinite(fresh["canonical_cycle_loss"])
    grad=torch.autograd.grad(fresh["canonical_cycle_loss"],feature)[0]
    assert torch.isfinite(grad).all()
