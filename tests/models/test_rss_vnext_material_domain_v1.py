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


def _case(*,auxiliary=False,body=False,parts=False):
    torch.manual_seed(47)
    torch.set_num_threads(1)
    cfg=replace(RSSvNextConfig.tiny_for_test(),skin_decoder_mode="POINT_QUERY_CROSS_ATTENTION")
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
        ev.append(RigProgramEventV6(K.CHAIN,pointer_a=0,pointer_b=1,pointer_c=0))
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
    va=d.flow.velocity(a,torch.tensor(.3),h)
    vb=d.flow.velocity(b,torch.tensor(.3),h)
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
    assert set(a["terms"])=={"position","edge","face","axis","skin","influence","chain","deformation","quantization","joint_binding"}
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
    assert all(p.grad is None for p in net.axis.parameters())
    net.eval()
    z=net.tessa.material_domain.flow.generate(state.local_features,steps=2,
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
                max_candidates=64,max_wedges=64))
        arrays,receipt=_tessa_candidate_tensors_v1(proposal)
    receipt["mesh_status"]="UNQUALIFIED_MESH_CANDIDATE"
    with np.load(io.BytesIO(_tensor_archive(**arrays)),allow_pickle=False) as z:
        a={k:z[k] for k in z.files}
    result=_validate_candidate(a,receipt)
    assert result["topology_candidate_abi"]=="EXPLICIT_MATERIAL_MESH_V1"
    assert result["candidate_vertices"]==3 and result["candidate_faces"]==1
    assert result["topology_token_count"]==0
    _replay_tessa(a,receipt)
    changed={**a,"tessa_candidate_faces":a["tessa_candidate_faces"][:,[0,2,1]].copy()}
    with pytest.raises(RuntimeError,match="TOPOLOGY_REPLAY_DRIFT"):
        _replay_material_topology(changed,receipt)
    changed={**a,"tessa_material_face_embedding":np.zeros_like(a["tessa_material_face_embedding"])}
    with pytest.raises(RuntimeError,match="HARD_TOPOLOGY_REPLAY_FAILED"):
        _replay_material_topology(changed,receipt)
    with pytest.raises(RuntimeError,match="PROOF_DOMAIN"):
        _replay_material_topology({**a,"tessa_seed_original_faces":a["tessa_candidate_faces"]},receipt)


def test_material_geometry_unknown_and_mixed_roles_are_not_legacy_layer_truth():
    net,teacher,seq,registry=_case()
    w=teacher.source_face_witness
    w=replace(w,face_layer_ids=torch.full_like(w.face_layer_ids,-1))
    with pytest.raises(ValueError,match="NATIVE_FACE_BARYCENTRIC_DOMAIN"):
        w.replay()
    xyz,layer,component=w.replay(material_geometry=True)
    assert (layer==-1).all()
    assert torch.equal(w.explicit_topology_targets_v1()["oriented_faces"],w.faces)
    teacher=replace(teacher,source_face_witness=w)
    registry["qualified"].update(source_face_witness_sha256=w.receipt_sha256(),
        teacher_receipt_sha256=teacher.receipt_sha256())
    registry["qualified:native_material_source"]=native_material_source_fields_v1(
        w,manifest="e"*64,source_key="qualified")
    registry["qualified:material_codec"]={**material_teacher_fields_v1(net,teacher,seq,"e"*64),
        "frame_dof_qualified":True}
    p=prepare_native_material_payload_v1(w,manifest="e"*64,source_key="qualified",registry=registry)
    assert not p["tensors"]["face_layer_known_mask"].any()
    assert torch.equal(p["tensors"]["fan_to_raw_vertex"][p["tensors"]["fan_faces"]],w.faces)
    configure_material_stage_v1(net,NATIVE_STAGE)
    a=net.native_material_objective_v1(teacher=teacher,sequence=seq,
        manifest="e"*64,registry=registry,negative_budget=64)
    assert torch.isfinite(a["loss"]) and "native_semantic" not in a["terms"]


def test_native_corner_fan_projection_preserves_raw_corner_attributes():
    from models.rss_vnext.surface_topology_context_v1 import (
        partition_material_surface_fans_v1,validate_material_surface_fans_v1,
    )
    f=torch.tensor([[0,1,2],[0,3,4]])
    p=partition_material_surface_fans_v1(f,5)
    assert p["vertex_fan_count"]==6
    raw,ff=p["fan_to_raw_vertex"],p["fan_faces"]
    assert torch.equal(raw[ff],f)
    attrs=torch.randn(5,9)
    assert torch.equal(attrs[raw][ff],attrs[f])
    validate_material_surface_fans_v1(ff,6)
    with pytest.raises(ValueError,match="DISCONNECTED_VERTEX_FAN"):
        validate_material_surface_fans_v1(f,5)


def test_native_material_stages_use_fan_projection_without_reissuing_raw_receipts():
    from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
    from models.rss_vnext.native_indexed_semantic_part_v1 import SEMANTIC_SCHEMA,SEMANTIC_ADMISSION
    net,teacher,seq,registry=_case(auxiliary=True)
    w=replace(teacher.source_face_witness,
        vertices=torch.tensor([[0.,0.,0.],[-.8,0.,0.],[-.4,.7,0.],[.8,0.,0.],[.4,-.7,0.]]),
        faces=torch.tensor([[0,1,2],[0,3,4]]),
        face_layer_ids=torch.tensor([-1,-1]),face_component_ids=torch.tensor([0,0]))
    skin=torch.tensor([[.5,.5],[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
    labels=torch.tensor([0,0,0,1,1]); mask=torch.ones(5,dtype=torch.bool)
    teacher=replace(teacher,source_face_witness=w,native_skin=skin,
        native_humanoid_labels=labels,native_humanoid_mask=mask)
    registry["qualified"].update(source_face_witness_sha256=w.receipt_sha256(),
        native_skin_sha256=tensor_sha256_v1(skin),teacher_receipt_sha256=teacher.receipt_sha256())
    registry["qualified:native_material_source"]=native_material_source_fields_v1(
        w,manifest="e"*64,source_key="qualified")
    registry["qualified:material_codec"]={**material_teacher_fields_v1(net,teacher,seq,"e"*64),
        "frame_dof_qualified":True}
    registry["qualified:native_semantic"]=dict(schema=SEMANTIC_SCHEMA,
        admission_status=SEMANTIC_ADMISSION,dataset_manifest_sha256="e"*64,
        source_qualification_key="qualified",source_asset_sha256=w.source_asset_sha256,
        source_face_witness_sha256=w.receipt_sha256(),
        taxonomy_sha256=net.cfg.humanoid_auxiliary_taxonomy_sha256,
        native_vertex_labels_sha256=tensor_sha256_v1(labels),
        native_vertex_mask_sha256=tensor_sha256_v1(mask),source_teacher_is_loss_only=True)
    configure_material_stage_v1(net,NATIVE_STAGE)
    a=net.native_material_objective_v1(teacher=teacher,sequence=seq,manifest="e"*64,
        registry=registry,negative_budget=64)
    assert a["latent"].surface.shape[1]==6 and a["skin"].shape==(1,6,2)
    assert torch.equal(a["fan_to_raw_vertex"][a["fan_faces"]],w.faces)
    assert torch.isfinite(a["loss"]) and torch.isfinite(a["terms"]["native_semantic"])
    a["loss"].backward()
    assert net.tessa.material_domain.surface_decode.weight.grad is not None
    assert teacher.source_face_witness.receipt_sha256()==registry["qualified"]["source_face_witness_sha256"]
    from models.rss_vnext.native_material_training_v1 import _encode
    with torch.no_grad():
        z,_,_,_,fan_teacher,raw=_encode(net,teacher,seq,"e"*64,registry)
    assert z.surface.shape[1]==6 and torch.equal(fan_teacher.native_skin,skin[raw])
    assert fan_teacher.native_humanoid_labels is None


def test_material_segmented_component_category_pool_preserves_tokens_and_gradients():
    from models.rss_vnext.humanoid_semantic_auxiliary_v1 import (
        HumanoidAuxiliarySemanticFieldV1,humanoid_taxonomy_sha256_v1,
    )
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import LABELS_V2,KINDS_V2
    torch.manual_seed(141)
    head=HumanoidAuxiliarySemanticFieldV1(vertex_width=8,hidden_width=16,
        labels=LABELS_V2,kinds=KINDS_V2,
        taxonomy_sha256=humanoid_taxonomy_sha256_v1(LABELS_V2,KINDS_V2)).double()
    h=torch.randn(1,53,8,dtype=torch.float64,requires_grad=True)
    ids=torch.randint(0,8,(53,))*7
    mass=torch.rand(1,53,dtype=torch.float64)
    pred=head(h,vertex_mass=mass)
    a,ci,ki=head.component_auxiliary_context_v1(pred,h,ids,vertex_mass=mass)
    b,cj,kj=head.component_auxiliary_context_v1(pred,h,ids,vertex_mass=mass,segmented=True)
    assert torch.equal(ci,cj) and torch.equal(ki,kj)
    assert torch.allclose(a,b,atol=1e-10,rtol=1e-10)
    probe=torch.randn_like(a)
    targets=(h,head.classifier[-1].weight,head.token_map[-1].weight,head.label_embedding)
    ag=torch.autograd.grad((a*probe).sum(),targets,retain_graph=True)
    bg=torch.autograd.grad((b*probe).sum(),targets)
    assert all(torch.allclose(g,q,atol=1e-9,rtol=1e-9) for g,q in zip(ag,bg))
    p=torch.randperm(len(ids))
    pred=head(h[:,p],vertex_mass=mass[:,p])
    perm,_,_=head.component_auxiliary_context_v1(pred,h[:,p],ids[p],
        vertex_mass=mass[:,p],segmented=True)
    assert torch.allclose(b,perm,atol=1e-10,rtol=1e-10)
    # Pieta-scale patch count; no top-k, no categorical collapse, no
    # physical-instance claim. Keep the original rare patch support.
    with torch.no_grad():
        c=1663
        hp=torch.randn(1,3*c,8,dtype=torch.float64)
        ip=torch.arange(c).repeat_interleave(3)
        mp=torch.rand(1,3*c,dtype=torch.float64)
        mp[:,:3]*=1e-9
        pp=head(hp,vertex_mass=mp)
        full,cp,kp=head.component_auxiliary_context_v1(pp,hp,ip,
            vertex_mass=mp,segmented=True)
        assert full.shape==(1,1663*11,8)
        assert cp.unique().numel()==c and kp.unique().numel()==11
        assert torch.isfinite(full).all() and full[0,:11].abs().sum()>0


def test_material_joint_selector_is_causal_bijective_and_row_equivariant():
    from models.rss_vnext.material_domain_v1 import MaterialLatentsV1
    from models.rss_vnext.native_material_training_v1 import MaterialJointSelectorV1
    net,_,_,_=_case()
    d=net.tessa.material_domain
    torch.manual_seed(91)
    z=MaterialLatentsV1(torch.randn(1,6,d.latent),torch.randn(1,3,d.latent)*.1)
    out=d.decode(z)
    q=torch.randn(1,3,net.cfg.control_hidden_dim,requires_grad=True)
    score=d.joint_binding_logits(out,q)
    p=torch.tensor([2,0,1])
    perm=replace(out,articulation_h=out.articulation_h[:,p],
                 articulation_xyz=out.articulation_xyz[:,p])
    assert torch.allclose(d.joint_binding_logits(perm,q),score[:,:,p])
    a=MaterialJointSelectorV1(d,out,net.axis.config)
    b=MaterialJointSelectorV1(d,perm,net.axis.config)
    for k in range(3):
        assert a(q[:,k:k+1],k)==b(q[:,k:k+1],k)
    ao=torch.tensor(a.addresses); bo=torch.tensor(b.addresses)
    assert torch.equal(p[bo],ao) and ao.unique().numel()==3
    assert torch.allclose(d.joint_binding_features(out,q,ao),
                          d.joint_binding_features(perm,q,bo))
    with pytest.raises(ValueError,match="CAUSAL_ORDER_HOLD"):
        a(q[:,:1],3)
    loss=score.square().mean()+d.joint_binding_features(out,q,ao).square().mean()
    loss.backward()
    assert d.joint_binding_query.weight.grad is not None
    assert d.joint_binding_key.weight.grad is not None
    assert d.joint_binding_value.weight.grad is not None


def test_material_compiler_joint_binding_rejects_reorder_duplicate_and_pivot_drift():
    import numpy as np
    from compiler.rss_vnext.core.rss_vnext_material_joint_binding_v1 import (
        validate_material_joint_binding_v1,
    )
    xyz=np.array([[[.25,.5,-.125],[-.5,.125,.75],[0.,0.,0.]]],dtype=np.float32)
    order=np.array([2,0,1],dtype=np.int64)
    bins=np.rint((xyz[0].astype(np.float64)+1)*127.5).astype(np.int64)
    events=[{"kind":1}]+[{"kind":2,"coord_indices":bins[k].tolist()} for k in order]
    arrays=dict(material_articulation_xyz=xyz,material_joint_addresses=order)
    proof=validate_material_joint_binding_v1(arrays,events,joint_count=3)
    assert proof["material_joint_binding_count"]==3
    with pytest.raises(RuntimeError,match="PROOF_PIVOT_DRIFT"):
        validate_material_joint_binding_v1({**arrays,"material_joint_addresses":order[::-1]},
            events,joint_count=3)
    with pytest.raises(RuntimeError,match="PROOF_DOMAIN"):
        validate_material_joint_binding_v1({**arrays,"material_joint_addresses":np.array([0,0,1])},
            events,joint_count=3)
    with pytest.raises(RuntimeError,match="PROOF_MISSING"):
        validate_material_joint_binding_v1({},events,joint_count=3)
    with pytest.raises(RuntimeError,match="PROOF_EVENT_COUNT"):
        validate_material_joint_binding_v1(arrays,events[:-1],joint_count=3)


def test_material_slr_independent_face_receipt_mask_and_gradient():
    from models.rss_vnext.material_slr_face_v1 import (
        native_material_slr_fields_v1,native_material_slr_loss_v1,material_slr_readout_v1,
    )
    net,teacher,seq,registry=_case()
    w=teacher.source_face_witness
    labels=torch.tensor([1,-1]);mask=torch.tensor([True,False])
    registry["qualified:native_material_slr"]=native_material_slr_fields_v1(
        net,w,labels,mask,manifest="e"*64,source_key="qualified")
    configure_material_stage_v1(net,NATIVE_STAGE)
    kw=dict(teacher=teacher,sequence=seq,manifest="e"*64,registry=registry,
        negative_budget=64,native_slr_fields=(labels,mask))
    a=net.native_material_objective_v1(**kw)
    g=torch.autograd.grad(a["terms"]["native_slr"],
        (net.presentation_role_head[-1].weight,net.tessa.material_domain.surface_decode.weight))
    assert all(torch.isfinite(q).all() and q.abs().sum()>0 for q in g)
    changed=labels.clone();changed[0]=2
    with pytest.raises(ValueError,match="MATERIAL_SLR_RECEIPT_DRIFT"):
        net.native_material_objective_v1(**{**kw,"native_slr_fields":(changed,mask)})
    # Adjacent faces with different features, shared vertex. Face probabilities
    # remain distinct; per-vertex context is an area-weighted posterior.
    xyz=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[-1.,0.,0.]]])
    faces=torch.tensor([[0,1,2],[0,2,3]])
    h=torch.tensor([[[0.,0.],[9.,0.],[0.,0.],[0.,9.]]])
    face,vertex=material_slr_readout_v1(torch.nn.Identity(),xyz,h,faces)
    assert face.argmax(-1).tolist()==[0,1]
    assert torch.allclose(vertex[0,0].softmax(-1),face.softmax(-1).mean(0))
