from __future__ import annotations

"""Source-only native R3 queries train the SAME predicted skin field without
source mesh topology/GT normals entering student conditioning.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from models.rss_vnext.native_face_layer_truth_v1 import (
    NativeFaceLayerSamplesV1, tensor_sha256_v1,
)
from models.rss_vnext.native_source_skin_field_v1 import (
    ADMISSION,SCHEMA,SourceNativeR3SkinFieldTeacherV1,
    native_r3_mira_skin_loss_v1,
)


def _source(*, overlap=False):
    verts=torch.tensor([
        [0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
        [0.,0.,0. if overlap else .03],
        [1.,0.,0. if overlap else .03],
        [0.,1.,0. if overlap else .03],
    ])
    witness=NativeFaceLayerSamplesV1(
        vertices=verts,
        faces=torch.tensor([[0,1,2],[3,4,5]],dtype=torch.long),
        face_layer_ids=torch.tensor([0,1],dtype=torch.long),
        face_component_ids=torch.tensor([1,2],dtype=torch.long),
        sample_face_ids=torch.tensor([0,1],dtype=torch.long),
        sample_barycentric=torch.tensor([[.2,.3,.5],[.2,.3,.5]]),
        source_asset_sha256="a"*64,layer_namespace_sha256="b"*64,
    )
    skin=torch.zeros(6,2)
    skin[:3,0]=1.
    skin[3:,1]=1.
    teacher=SourceNativeR3SkinFieldTeacherV1(
        source_face_witness=witness,native_skin=skin,
        source_qualification_key="qualified",
        axis_teacher_sequence_sha256="c"*64,
        native_skin_joint_order_sha256="d"*64,
        sample_mask=torch.tensor([True,True]),
    )
    receipt={
        "schema":SCHEMA,
        "admission_status":ADMISSION,
        "dataset_manifest_sha256":"e"*64,
        "source_asset_sha256":witness.source_asset_sha256,
        "source_face_witness_sha256":witness.receipt_sha256(),
        "teacher_receipt_sha256":teacher.receipt_sha256(),
        "native_skin_sha256":tensor_sha256_v1(skin),
        "axis_teacher_sequence_sha256":"c"*64,
        "native_skin_joint_order_sha256":"d"*64,
        "source_geometry_rig_skin_share_original_asset_identity":True,
        "source_surface_barycentric_is_native_not_student_nearest":True,
        "source_skin_visible_only_to_loss":True,
        "rights_source_qualified":True,
    }
    return teacher,{"qualified":receipt}


def _csr_teacher(teacher,registry):
    """Synthetic independent-registry fixture only; never production admission."""
    from dataclasses import replace
    from models.rss_vnext.native_csr_skin_rows_v1 import NativeCSRSourceSkinRowsV1
    from models.rss_vnext.native_source_skin_field_v1 import CSR_SCHEMA
    dense=teacher.native_skin
    n,j=dense.shape
    # Native palette order is reversed relative to actual AXIS.
    native=dense.flip(-1)
    indices=native.nonzero()
    counts=(native>0).sum(-1)
    support=counts>0
    csr=NativeCSRSourceSkinRowsV1(
        torch.cat((counts.new_zeros(1),counts.cumsum(0))),indices[:,1],
        native[indices[:,0],indices[:,1]],support,
        torch.arange(j),torch.arange(j).flip(0))
    w=teacher.source_face_witness
    numeric=(support[w.faces[w.sample_face_ids]] | (w.sample_barycentric==0)).all(-1)
    field=replace(teacher,native_skin=csr,native_vertex_skin_mask=support,
        native_source_receipt_sha256="1"*64,native_skin_archive_sha256="2"*64,
        native_surface_report_sha256="3"*64,native_vertex_rows=torch.arange(n),
        native_sample_skin_numeric_known=numeric)
    row=dict(registry["qualified"],schema=CSR_SCHEMA,
        teacher_receipt_sha256=field.receipt_sha256(),
        native_skin_sha256=csr.receipt_sha256(),
        native_vertex_skin_mask_sha256=tensor_sha256_v1(support),
        native_skin_coverage_policy="QUALIFIED_VERTEX_AND_TRIANGLE_MASK_V1",
        **field.csr_evidence_fields())
    return field,{"qualified:native_r3_csr":row}


def test_csr_r3_replay_and_loader_reject_legacy_or_wrong_provenance():
    from dataclasses import replace
    from models.rss_vnext.native_source_skin_field_v1 import load_native_r3_csr_teacher_v1
    dense,reg=_source()
    field,csr_reg=_csr_teacher(dense,reg)
    kwargs=dict(dataset_manifest_sha256="e"*64,expected_axis_sequence_sha256="c"*64)
    for a,b in zip(dense.replay(trusted_registry=reg,**kwargs),
                   field.replay(trusted_registry=csr_reg,**kwargs)):
        torch.testing.assert_close(a,b)
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        field.replay(trusted_registry=reg,**kwargs)
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        replace(field,native_vertex_rows=field.native_vertex_rows.flip(0)).replay(
            trusted_registry=csr_reg,**kwargs)
    s=field.native_skin
    loaded=load_native_r3_csr_teacher_v1(witness=field.source_face_witness,
        vertex_skin_indptr=s.indptr,vertex_skin_palette_column=s.columns,
        vertex_skin_weight=s.weights,native_vertex_skin_numeric_known=s.support,
        native_palette_nodes=s.native_palette_nodes,axis_native_nodes=s.axis_native_nodes,
        native_vertex_rows=field.native_vertex_rows,
        sample_skin_numeric_known=field.native_sample_skin_numeric_known,
        sample_mask=field.sample_mask,source_qualification_key="qualified",
        native_source_receipt_sha256="1"*64,native_skin_archive_sha256="2"*64,
        native_surface_report_sha256="3"*64,axis_teacher_sequence_sha256="c"*64,
        native_skin_joint_order_sha256="d"*64,dataset_manifest_sha256="e"*64,
        trusted_registry=csr_reg)
    assert loaded.receipt_sha256()==field.receipt_sha256()


def test_csr_r3_unknown_zero_bary_corner_is_not_lbs_authority():
    from dataclasses import replace
    dense,reg=_source()
    w=replace(dense.source_face_witness,
        sample_barycentric=torch.tensor([[0.,.5,.5],[.2,.3,.5]]))
    skin=dense.native_skin.clone()
    skin[0]=0
    dense=replace(dense,native_skin=skin,source_face_witness=w,
                  sample_mask=torch.tensor([False,True]))
    reg={"qualified":dict(reg["qualified"],source_face_witness_sha256=w.receipt_sha256())}
    field,csr_reg=_csr_teacher(dense,reg)
    assert field.native_sample_skin_numeric_known.tolist()==[True,True]
    kw=dict(trusted_registry=csr_reg,dataset_manifest_sha256="e"*64,
            expected_axis_sequence_sha256="c"*64)
    assert field.replay(**kw)[-1].tolist()==[[False,True]]
    with pytest.raises(ValueError,match="SAMPLE_SKIN_SUPPORT_DRIFT"):
        replace(field,sample_mask=torch.ones(2,dtype=torch.bool)).replay(**kw)


class _IRIS(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Linear(3,8)
    def query(self,planes,xyz):
        return {"H":self.proj(xyz)}


class _MIRA(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Linear(8,2)
        self.received_normals="UNSET"
    def forward(self,h,xyz,hidden,logits,seq,*,vertex_normals=None):
        self.received_normals=vertex_normals
        return (
            F.softmax(self.proj(h),dim=-1),
            torch.ones(1,2,dtype=torch.bool),
            torch.zeros(1,2,3),
        )


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.iris=_IRIS()
        self.mira=_MIRA()
        self.cfg=SimpleNamespace(iris=SimpleNamespace(local_feature_dim=8))


def test_same_field_r3_source_skin_gradients_and_no_gt_normal_leak():
    model=_Model()
    teacher,registry=_source()
    state=SimpleNamespace(scene_triplanes=torch.ones(1,3,2,2,2))
    seq=SimpleNamespace(kind_ids=torch.tensor([[1,2,2]]))
    loss,parts=native_r3_mira_skin_loss_v1(
        model=model,state=state,
        axis_hidden=torch.zeros(1,3,8),
        axis_skin_code_logits=torch.zeros(1,3,8),
        axis_teacher_sequence=seq,
        teacher=teacher,registry=registry,
        dataset_manifest_sha256="e"*64,
        axis_sequence_sha256="c"*64,
    )
    assert parts["qualified_point_count"]==2
    assert model.mira.received_normals is None
    loss.backward()
    assert model.iris.proj.weight.grad is not None
    assert model.mira.proj.weight.grad is not None
    assert torch.isfinite(model.iris.proj.weight.grad).all()


def test_same_xyz_different_slr_surface_weights_must_not_be_mixed():
    model=_Model()
    teacher,registry=_source(overlap=True)
    with pytest.raises(ValueError,match="OVERLAPPING_SLR_IDENTITY"):
        native_r3_mira_skin_loss_v1(
            model=model,
            state=SimpleNamespace(scene_triplanes=torch.ones(1,3,2,2,2)),
            axis_hidden=torch.zeros(1,3,8),
            axis_skin_code_logits=torch.zeros(1,3,8),
            axis_teacher_sequence=SimpleNamespace(
                kind_ids=torch.tensor([[1,2,2]]),
            ),
            teacher=teacher,registry=registry,
            dataset_manifest_sha256="e"*64,
            axis_sequence_sha256="c"*64,
        )


def test_missing_external_source_admission_rejected():
    teacher,_=_source()
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        teacher.replay(
            trusted_registry={},
            dataset_manifest_sha256="e"*64,
            expected_axis_sequence_sha256="c"*64,
        )


@pytest.mark.parametrize("native_only", [False,True])
def test_native_indexed_domain_uses_real_shared_model_and_separate_source_topology(native_only):
    from dataclasses import replace
    from models.rss_vnext import (
        RSSvNextConfig,RSSvNextPatchEncoderForTests,RSSvNextUnifiedCharacterModel,
    )
    from tests.models.test_rss_vnext_surface_mechanics_context_v1 import _state,_seed
    from tests.models.test_rss_vnext_unified_character_model import sequence_two_joints
    torch.manual_seed(918)
    torch.set_num_threads(1)
    cfg=replace(RSSvNextConfig.tiny_for_test(),
                skin_group_mixture_policy="HUMANOID_TAILORRIG_RECIPROCAL_GEODESIC_V1",
                skin_max_influences=2)
    net=RSSvNextUnifiedCharacterModel(
        cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim),
    ).train()
    state=_state(net)
    # Product candidate has 4 vertices; native query has 6 surface vertices
    # in two distinct disconnected shells. No M* receipt is used.
    candidate=(None if native_only else
        net.build_seeded_mechanics_candidate_v1(state,_seed())["mesh_candidate"])
    memory=net._control_memory(state,net._structural_memory(state,None),candidate)
    from models.axis.rig_program_model_v6 import RigTokenKindV6
    seq=sequence_two_joints()
    # The generic fixture intentionally leaves optional JOINT payloads unset.
    # Geodesic MIRA requires a real rooted skeleton with quantized coordinates.
    joint_slots=torch.where(seq.kind_ids[0]==int(RigTokenKindV6.JOINT))[0]
    assert joint_slots.numel()==2
    coord_indices=seq.coord_indices.clone()
    pointer_a=seq.pointer_a.clone()
    coord_indices[0,joint_slots]=torch.tensor([[128,120,128],[150,160,128]])
    pointer_a[0,joint_slots]=torch.tensor([-1,0])
    seq=replace(seq,coord_indices=coord_indices,pointer_a=pointer_a)
    controls=net.axis(memory,seq)
    teacher,registry=_source(overlap=False)
    if native_only:
        teacher=replace(teacher,source_face_witness=replace(
            teacher.source_face_witness,face_layer_ids=torch.tensor([-1,1])))
        registry={"qualified":{**registry["qualified"],
            "source_face_witness_sha256":teacher.source_face_witness.receipt_sha256(),
            "teacher_receipt_sha256":teacher.receipt_sha256()}}
        with pytest.raises(ValueError,match="BARYCENTRIC_DOMAIN"):
            teacher.replay(trusted_registry=registry,dataset_manifest_sha256="e"*64,
                           expected_axis_sequence_sha256="c"*64)
    kwargs=dict(model=net,state=state,axis_hidden=controls["hidden"],
                axis_skin_code_logits=controls["skin_code_logits"],
                axis_teacher_sequence=seq,teacher=teacher,registry=registry,
                dataset_manifest_sha256="e"*64,axis_sequence_sha256="c"*64)
    loss,parts=native_r3_mira_skin_loss_v1(**kwargs)
    csr_teacher,csr_registry=_csr_teacher(teacher,registry)
    csr_loss,csr_parts=native_r3_mira_skin_loss_v1(
        **{**kwargs,"teacher":csr_teacher,"registry":csr_registry})
    for term in ("kl","l1","chain_kl","probe_deformation"):
        torch.testing.assert_close(parts[term],csr_parts[term],atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(loss,csr_loss,atol=1e-6,rtol=1e-5)
    params=(net.mira.hierarchical_skin.bone_scorer.weight,
            net.surface_mechanics_context.conditioner[-1].weight,
            net.iris.scene.scene_queries)
    a=torch.autograd.grad(loss,params,retain_graph=True)
    b=torch.autograd.grad(csr_loss,params,retain_graph=True)
    for x,y in zip(a,b):
        torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-5)
    # Only the SECOND triangle is supervised. The first component must
    # remain in reciprocal context, but its three output rows are omitted.
    partial=replace(teacher,sample_mask=torch.tensor([False,True]))
    partial_registry={"qualified":dict(registry["qualified"],
        teacher_receipt_sha256=partial.receipt_sha256())}
    compact,compact_registry=_csr_teacher(partial,partial_registry)
    full_loss,full_parts=native_r3_mira_skin_loss_v1(
        **{**kwargs,"teacher":partial,"registry":partial_registry})
    compact_loss,compact_parts=native_r3_mira_skin_loss_v1(
        **{**kwargs,"teacher":compact,"registry":compact_registry})
    assert full_parts["native_student_output_vertices"]==6
    assert compact_parts["native_student_output_vertices"]==3
    assert compact_parts["qualified_point_count"]==1
    for term in ("kl","l1","chain_kl","probe_deformation"):
        torch.testing.assert_close(full_parts[term],compact_parts[term],atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(full_loss,compact_loss,atol=1e-6,rtol=1e-5)
    a=torch.autograd.grad(full_loss,params,retain_graph=True)
    b=torch.autograd.grad(compact_loss,params,retain_graph=True)
    for x,y in zip(a,b):
        torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-5)
    if native_only:
        assert candidate is None
    else:
        assert candidate.rest_vertices_iris.shape[1]==4
    assert parts["qualified_point_count"]==2
    assert parts["chain_kl"].isfinite() and parts["probe_deformation"].isfinite()
    torch.testing.assert_close(parts["source_sampled_area_fraction"],torch.tensor(1.))
    loss.backward()
    assert net.mira.hierarchical_skin.bone_scorer.weight.grad is not None
    assert net.mira.hierarchical_skin.bone_scorer.weight.grad.abs().sum()>0
    assert net.surface_mechanics_context.conditioner[-1].weight.grad is not None
    assert net.iris.scene.scene_queries.grad is not None
    assert net.iris.scene.scene_queries.grad.abs().sum()>0
    # Exactly identical component geometry supplies no distinct identity cue.
    ambiguous,ambiguous_registry=_source(overlap=True)
    with pytest.raises(ValueError,match="INDEXED_COMPONENT_ALIAS_CONFLICT"):
        native_r3_mira_skin_loss_v1(**{**kwargs,"teacher":ambiguous,"registry":ambiguous_registry})
    # A source label may not become an implicit training authority.
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        native_r3_mira_skin_loss_v1(**{**kwargs,"registry":{}})


def test_native_probes_and_chain_loss_distinguish_skin_without_mstar_transport():
    from models.rss_vnext.native_indexed_chain_deformation_v1 import (
        native_chain_groups_v1,native_rotation_probes_v1,native_indexed_chain_deformation_v1,
    )
    teacher,_=_source()
    w=teacher.source_face_witness
    pivots=torch.tensor([[0.,0.,0.],[.5,0.,0.]])
    native=teacher.native_skin
    m=native_rotation_probes_v1(pivots,(-1,0),17)
    torch.testing.assert_close(m,native_rotation_probes_v1(pivots,(-1,0),17))
    assert not torch.equal(m,native_rotation_probes_v1(pivots,(-1,0),18))
    assert native_chain_groups_v1((-1,0,1,1,2),pivots.device).tolist()==[0,1,2,3,2]
    kwargs=dict(xyz=w.vertices[None],faces=w.faces,tri=w.faces,
                bary=w.sample_barycentric,mass=torch.tensor([.5,.5]),
                native_skin=native,pivots=pivots,parents=(-1,0),seed=17)
    exact=native[None]
    a,b=native_indexed_chain_deformation_v1(**kwargs,dense=exact,skin=exact)
    assert a.abs()<1.e-7 and b.abs()<1.e-7
    bad=torch.full_like(exact,.5,requires_grad=True)
    a,b=native_indexed_chain_deformation_v1(**kwargs,dense=bad,skin=bad)
    assert a>0 and b>0
    (a+b).backward()
    assert bad.grad.abs().sum()>0


def test_native_sparse_loader_does_not_need_candidate_and_namespaced_receipt():
    from models.rss_vnext.native_source_skin_field_v1 import load_native_r3_sparse_teacher_v1
    teacher,registry=_source()
    native=teacher.native_skin
    weights,indices=native.max(-1,keepdim=True)
    kwargs=dict(witness=teacher.source_face_witness,native_joint_indices=indices,
        native_joint_weights=weights,native_joint_count=2,sample_mask=teacher.sample_mask,
        source_qualification_key="qualified",axis_teacher_sequence_sha256="c"*64,
        native_skin_joint_order_sha256="d"*64,dataset_manifest_sha256="e"*64)
    both={"qualified":{"schema":"candidate-transport"}, "qualified:native_r3":registry["qualified"]}
    loaded=load_native_r3_sparse_teacher_v1(**kwargs,trusted_registry=both)
    assert loaded.receipt_sha256()==teacher.receipt_sha256()
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        load_native_r3_sparse_teacher_v1(**kwargs,trusted_registry={"qualified":both["qualified"]})


def test_actual_seeded_trainer_accepts_native_only_skin_without_candidate_transport(monkeypatch):
    from dataclasses import replace
    from tests.models.test_rss_vnext_product_seeded_axis_mira_training_v1 import _rig_case
    from models.rss_vnext.product_axis_mira_seeded_training_v1 import ProductSeededAXISMIRAWeightsV1
    from models.rss_vnext.training_engine import axis_teacher_sequence_sha256_v6
    net,batch,make,*_=_rig_case(monkeypatch)
    source=batch.seeded_tessa_source_teacher
    native,registry=_source()
    witness=replace(native.source_face_witness,source_asset_sha256=source.source_asset_sha256)
    seq_digest=axis_teacher_sequence_sha256_v6(batch.axis_teacher_sequence)
    native=replace(native,source_face_witness=witness,
                   native_skin=torch.ones(len(witness.vertices),1),
                   source_qualification_key=source.source_qualification_key,
                   axis_teacher_sequence_sha256=seq_digest)
    receipt=dict(registry["qualified"],dataset_manifest_sha256="f"*64,
        source_asset_sha256=source.source_asset_sha256,
        source_face_witness_sha256=witness.receipt_sha256(),
        teacher_receipt_sha256=native.receipt_sha256(),
        native_skin_sha256=tensor_sha256_v1(native.native_skin),
        axis_teacher_sequence_sha256=seq_digest)
    batch=replace(batch,seeded_tessa_source_teacher=replace(
        source,native_face_layer_samples=witness,native_r3_skin_field_teacher=native))
    trainer=make(weights=ProductSeededAXISMIRAWeightsV1(
        axis_program=1.,source_skin=1.,source_skin_kl=.25,source_r3_skin=1.),
        native_skin_registry={source.source_qualification_key+":native_r3":receipt},
        sparse=True)
    result=trainer.objective(batch)
    assert result.product_axis_mira_parts["source_r3_skin"] is not None
    assert "skin" not in result.product_axis_mira_parts
    assert result.axis_posed_surface_loss is None
    assert torch.isfinite(result.total_loss)


def test_native_semantics_receipt_and_component_part_without_candidate_map():
    from models.rss_vnext.native_indexed_semantic_part_v1 import (
        SEMANTIC_SCHEMA,SEMANTIC_ADMISSION,native_indexed_semantic_loss_v1,
        native_sampled_component_part_loss_v1)
    from models.rss_vnext.humanoid_semantic_auxiliary_v1 import (
        HumanoidAuxiliarySemanticFieldV1,humanoid_taxonomy_sha256_v1)
    from models.rss_vnext.axis_mechanical_part_graph_v1 import AXISMechanicalPartGraphV1
    teacher,_=_source()
    w=teacher.source_face_witness
    names=("torso","wing"); kinds=("BODY","AUXILIARY")
    head=HumanoidAuxiliarySemanticFieldV1(vertex_width=8,hidden_width=8,
        labels=names,kinds=kinds,taxonomy_sha256=humanoid_taxonomy_sha256_v1(names,kinds))
    h=torch.randn(1,6,8,requires_grad=True)
    labels=torch.tensor([0,0,0,1,1,1]); mask=torch.ones(6,dtype=torch.bool)
    receipt=dict(schema=SEMANTIC_SCHEMA,admission_status=SEMANTIC_ADMISSION,
        dataset_manifest_sha256="e"*64,source_qualification_key="qualified",
        source_asset_sha256=w.source_asset_sha256,source_face_witness_sha256=w.receipt_sha256(),
        taxonomy_sha256=head.taxonomy_sha256,native_vertex_labels_sha256=tensor_sha256_v1(labels),
        native_vertex_mask_sha256=tensor_sha256_v1(mask),source_teacher_is_loss_only=True)
    kw=dict(head=head,h=h,witness=w,labels=labels,mask=mask,
            receipt=receipt,manifest="e"*64,source_key="qualified")
    loss,n,area=native_indexed_semantic_loss_v1(**kw)
    assert n==6 and area>.99
    loss.backward()
    assert head.classifier[-1].weight.grad.abs().sum()>0
    assert h.grad.abs().sum()>0
    with pytest.raises(ValueError,match="RECEIPT_DRIFT"):
        native_indexed_semantic_loss_v1(**{**kw,"receipt":{}})
    graph=AXISMechanicalPartGraphV1(part_by_chain=(0,),chain_paths=((1,),),
        joint_group_ids=torch.tensor([-1,0]),declared_part_count=1,unknown_joint_count=1)
    target=torch.tensor([[[1.,0.],[0.,1.]]])
    pred=torch.full_like(target,.5,requires_grad=True)
    args=dict(target=target,sample_component_ids=torch.tensor([10,20]),
              mass=torch.tensor([.9,.1]),part_graph=graph)
    exact,_=native_sampled_component_part_loss_v1(predicted=target,**args)
    assert exact==0
    bad,n=native_sampled_component_part_loss_v1(predicted=pred,**args)
    assert n==2 and bad==1
    bad.backward()
    assert pred.grad.abs().sum()>0


def test_partial_native_skin_preserves_unknown_rows_and_requires_triangle_support():
    from dataclasses import replace
    teacher,registry=_source()
    v=teacher.native_skin.clone()
    v[4]=0.
    support=torch.tensor([True,True,True,True,False,True])
    mask=torch.tensor([True,False])
    partial=replace(teacher,native_skin=v,sample_mask=mask,native_vertex_skin_mask=support)
    row=dict(registry["qualified"],teacher_receipt_sha256=partial.receipt_sha256(),
        native_skin_sha256=tensor_sha256_v1(v),
        native_vertex_skin_mask_sha256=tensor_sha256_v1(support),
        native_skin_coverage_policy="QUALIFIED_VERTEX_AND_TRIANGLE_MASK_V1")
    kwargs=dict(dataset_manifest_sha256="e"*64,expected_axis_sequence_sha256="c"*64,
                trusted_registry={"qualified":row})
    _,_,gt,valid=partial.replay(**kwargs)
    assert valid.tolist()==[[True,False]]
    torch.testing.assert_close(gt[0,0],torch.tensor([1.,0.]))
    assert v[4].sum()==0 and partial.native_skin[4].sum()==0
    with pytest.raises(ValueError,match="SAMPLE_SKIN_SUPPORT_DRIFT"):
        replace(partial,sample_mask=torch.ones(2,dtype=torch.bool)).replay(**kwargs)
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        partial.replay(**{**kwargs,"trusted_registry":registry})
    from models.rss_vnext.native_source_skin_field_v1 import load_native_r3_sparse_teacher_v1
    weights,indices=v.max(-1,keepdim=True)
    loaded=load_native_r3_sparse_teacher_v1(witness=teacher.source_face_witness,
        native_joint_indices=indices,native_joint_weights=weights,native_joint_count=2,
        sample_mask=mask,native_vertex_skin_mask=support,source_qualification_key="qualified",
        axis_teacher_sequence_sha256="c"*64,native_skin_joint_order_sha256="d"*64,
        dataset_manifest_sha256="e"*64,trusted_registry={"qualified":row})
    assert loaded.receipt_sha256()==partial.receipt_sha256()
    torch.testing.assert_close(loaded.native_skin,v)
