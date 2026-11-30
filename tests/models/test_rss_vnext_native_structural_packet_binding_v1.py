"""Exercise the existing native R3 admission against assembled packet bytes."""
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch
from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6
from models.rss_vnext.native_rig_materialized_binding_v1 import (
    NativeRigInputsV1, build_native_axis_scaffold_v1,
)
from models.rss_vnext.native_codec_materialized_binding_v1 import GEOMETRY_ONLY_NAMESPACE_SHA256
from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1, tensor_sha256_v1
from models.rss_vnext.native_csr_skin_rows_v1 import NativeCSRSourceSkinRowsV1
from models.rss_vnext.native_source_skin_field_v1 import ADMISSION, CSR_SCHEMA, SourceNativeR3SkinFieldTeacherV1
from models.rss_vnext.native_structural_packet_binding_v1 import PACKET_SCHEMA, load_structural_packet_r3_v1
from models.rss_vnext.training_engine import axis_teacher_sequence_sha256_v6


def fixture(tmp_path):
    cfg=AXISRigProgramConfigV6(scene_dim=16,hidden_dim=16,layers=1,heads=4,
        max_sequence_length=32,max_pointer_entities=8,coord_bins=1024,
        coord_min=-256,coord_max=256,coordinate_policy="CORE_TAIL_REFINED_V1")
    model=SimpleNamespace(axis=SimpleNamespace(config=cfg),cfg=SimpleNamespace(skin_tokens_per_joint=1))
    seq,nodes=build_native_axis_scaffold_v1(model=model,rig_arrays=dict(
        native_node_ids=np.array([10,20]),parent_joint_index=np.array([-1,0]),
        joint_xyz=np.array([[0.,0.,0.],[0.,.2,0.]]),
        joint_rotation_candidate=np.array([[1.,0.,0.,0.,1.,0.]]*2),
        joint_rotation_numeric_valid=np.ones(2,bool),joint_role_anchor_candidate=np.full(2,-1)))
    rig=NativeRigInputsV1(seq,nodes,"a"*64,"source","b"*64,"c"*64)
    v=torch.tensor([[0.,0.,0.],[.2,0.,0.],[0.,.2,0.]])
    f=torch.tensor([[0,1,2]])
    b=torch.tensor([[.25,.25,.5],[.5,.25,.25]])
    w=NativeFaceLayerSamplesV1(v,f,torch.tensor([-1]),torch.tensor([0]),
        torch.tensor([0,0]),b,rig.source_asset_sha256,GEOMETRY_ONLY_NAMESPACE_SHA256)
    csr=NativeCSRSourceSkinRowsV1(torch.arange(4),torch.tensor([1,1,0]),
        torch.ones(3),torch.ones(3,dtype=torch.bool),torch.tensor([20,10]),
        torch.tensor(nodes)).validate()
    mask=torch.tensor([True,False]);numeric=torch.ones(2,dtype=torch.bool)
    vr=torch.tensor([8,9,11])
    a=dict(vertices=v,faces=f,native_vertex_rows=vr,native_face_ids=torch.tensor([42]),
        face_layer_ids=torch.tensor([2]),face_component_ids=w.face_component_ids,
        sample_face_ids=torch.tensor([42,42]),sample_local_face_rows=w.sample_face_ids,
        sample_barycentric=b,sample_xyz=w.replay(require_layer_partition=False)[0],
        axis_native_nodes=csr.axis_native_nodes,indptr=csr.indptr,columns=csr.columns,
        weights=csr.weights,support=csr.support,native_palette_nodes=csr.native_palette_nodes,
        native_sample_skin_numeric_known=numeric,sample_full_corner_support=numeric)
    archive=tmp_path/"STRUCTURAL_SOURCE.npz"
    np.savez_compressed(archive,**{k:x.numpy() for k,x in a.items()})
    h=sha256(archive.read_bytes()).hexdigest()
    report=dict(schema=PACKET_SCHEMA,source_asset_sha256=rig.source_asset_sha256,
        native_receipt_sha256=rig.native_receipt_sha256,canonical_frame_sha256=rig.canonical_frame_sha256,
        archive_sha256=h,surface_report_sha256="d"*64,source_geometry_loss_only=True,
        teacher_admission=False,model_batch_bound=False,training_started=False,
        state="SOURCE_NUMERIC_REPLAY_READY")
    rp=tmp_path/"REPORT.json";rp.write_text(json.dumps(report))
    teacher=SourceNativeR3SkinFieldTeacherV1(w,csr,"source",axis_teacher_sequence_sha256_v6(seq),
        tensor_sha256_v1(csr.axis_native_nodes),mask,native_vertex_skin_mask=csr.support,
        native_source_receipt_sha256=rig.native_receipt_sha256,native_skin_archive_sha256=h,
        native_surface_report_sha256="d"*64,native_vertex_rows=vr,
        native_sample_skin_numeric_known=numeric)
    row=dict(schema=CSR_SCHEMA,admission_status=ADMISSION,dataset_manifest_sha256="e"*64,
        source_asset_sha256=rig.source_asset_sha256,source_face_witness_sha256=w.receipt_sha256(),
        teacher_receipt_sha256=teacher.receipt_sha256(),native_skin_sha256=csr.receipt_sha256(),
        axis_teacher_sequence_sha256=teacher.axis_teacher_sequence_sha256,
        native_skin_joint_order_sha256=teacher.native_skin_joint_order_sha256,
        source_geometry_rig_skin_share_original_asset_identity=True,
        source_surface_barycentric_is_native_not_student_nearest=True,
        source_skin_visible_only_to_loss=True,rights_source_qualified=True,
        native_vertex_skin_mask_sha256=tensor_sha256_v1(csr.support),
        native_skin_coverage_policy="QUALIFIED_VERTEX_AND_TRIANGLE_MASK_V1",
        structural_packet_report_sha256=sha256(rp.read_bytes()).hexdigest(),
        **teacher.csr_evidence_fields())
    args=dict(directory=tmp_path,rig_inputs=rig,sequence=seq,sample_mask=mask,
        layer_namespace_sha256=GEOMETRY_ONLY_NAMESPACE_SHA256,manifest_sha256="e"*64,
        trusted_registry={"source:native_r3_csr":row})
    return args,teacher


def test_packet_existing_r3_receipt_and_loss_replay(tmp_path):
    args,teacher=fixture(tmp_path)
    actual=load_structural_packet_r3_v1(**args)
    assert actual.receipt_sha256()==teacher.receipt_sha256()
    assert actual.source_face_witness.face_layer_ids.tolist()==[-1]
    result=actual.replay(trusted_registry=args["trusted_registry"],
        dataset_manifest_sha256=args["manifest_sha256"],
        expected_axis_sequence_sha256=teacher.axis_teacher_sequence_sha256,
        sample_indices=torch.tensor([0]),require_layer_partition=False)
    torch.testing.assert_close(result[2],torch.tensor([[[.5,.5]]]))
    # Unreviewed numeric SLR remains unknown; an arbitrary namespace is refused.
    with pytest.raises(ValueError,match="SLR_REVIEW_REQUIRED"):
        load_structural_packet_r3_v1(**dict(args,layer_namespace_sha256="f"*64))


def test_packet_rejects_missing_registry_mask_and_prefix_drift(tmp_path):
    args,teacher=fixture(tmp_path)
    with pytest.raises(ValueError,match="REVIEW_REQUIRED"):
        load_structural_packet_r3_v1(**dict(args,trusted_registry={}))
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        load_structural_packet_r3_v1(**dict(args,sample_mask=torch.ones(2,dtype=torch.bool)))
    seq=args["sequence"]
    pointer=seq.pointer_a.clone();pointer[0,1]=0
    with pytest.raises(ValueError,match="PREFIX_DRIFT"):
        load_structural_packet_r3_v1(**dict(args,sequence=replace(seq,pointer_a=pointer)))
    rp=tmp_path/"REPORT.json";rp.write_text(rp.read_text()+" ")
    with pytest.raises(ValueError,match="REPORT_DRIFT"):
        load_structural_packet_r3_v1(**args)


def test_packet_binds_existing_e_batch_without_mutating_conditioning(tmp_path):
    from models.rss_vnext.training_engine import RSSvNextStructuralTrainingBatch
    from models.rss_vnext.native_structural_packet_binding_v1 import bind_structural_packet_native_mira_v1
    args,teacher=fixture(tmp_path)
    rig=args["rig_inputs"]
    # Synthetic source identity envelope only; the actual trainer separately
    # verifies seeded TESSA, live A/B conditioning and stationary D receipts.
    rgba=torch.rand(1,2,4,8,8)
    generated=torch.rand(1,6,4,8,8)
    batch=RSSvNextStructuralTrainingBatch(rgba=rgba,camera_features=None,
        product_generated_rgba=generated,source_qualification_key=rig.source_qualification_key,
        seeded_tessa_source_teacher=SimpleNamespace(source_asset_sha256=rig.source_asset_sha256))
    kwargs={k:v for k,v in args.items() if k!="sequence"}
    bound=bind_structural_packet_native_mira_v1(batch,**kwargs,
        prefix_admission_key="prefix",final_sequence=rig.sequence)
    assert bound.rgba is rgba and bound.product_generated_rgba is generated
    assert bound.native_axis_prefix_sequence is rig.sequence
    assert bound.native_mira_final_sequence is rig.sequence
    assert bound.native_mira_field_teacher.receipt_sha256()==teacher.receipt_sha256()
    assert batch.native_axis_prefix_sequence is None and batch.native_mira_field_teacher is None
    with pytest.raises(ValueError,match="CODE_POLICY"):
        bind_structural_packet_native_mira_v1(batch,**kwargs,
            prefix_admission_key="prefix",final_sequence=None)
    with pytest.raises(ValueError,match="ALREADY_BOUND"):
        bind_structural_packet_native_mira_v1(bound,**kwargs,
            prefix_admission_key="prefix",final_sequence=rig.sequence)
