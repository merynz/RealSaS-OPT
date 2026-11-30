"""Native rig address and codec scaffold regression, no real source admission."""
import numpy as np
import pytest
import torch
from tools.truth_foundry.native_rig_teacher_materialization_v1 import measure_native_rig_v1
from models.rss_vnext import RSSvNextConfig,RSSvNextUnifiedCharacterModel,RSSvNextPatchEncoderForTests
from models.rss_vnext.native_rig_materialized_binding_v1 import build_native_axis_scaffold_v1
from dataclasses import replace


def fixture():
    # Deliberately noncausal node row order and different skin palette order.
    # Native helper 20 is not removed despite zero direct skin support.
    nodes=np.array([30,10,20,99])
    parents=np.array([20,99,10,-1])
    local=np.tile(np.eye(4),(4,1,1))
    local[0,0,3]=.1;local[1,1,3]=.2;local[2,0,3]=.4
    world=local.copy()
    world[1]=world[3]@local[1];world[2]=world[1]@local[2];world[0]=world[2]@local[0]
    decisions=[dict(node=int(k),parent=int(p),state="RETAIN",role_candidate=None)
        for k,p in zip(nodes[:3],parents[:3])]
    return dict(node_ids=nodes,parent_ids=parents,local=local,world=world,
        source_to_canonical=np.eye(4),palette_nodes=np.array([30,10,20]),
        joint_decisions=decisions,anchor_decisions=[dict(role="root",node=10,ancestry_evidence_pass=True)],
        role_names=("root",),role_parents=(-1,))


def test_native_rig_addresses_and_scaffold_preserve_all_joints():
    args=fixture()
    a,r=measure_native_rig_v1(**args)
    assert a["native_node_ids"].tolist()==[10,20,30]
    assert a["parent_joint_index"].tolist()==[-1,0,1]
    assert a["palette_order_to_joint_index"].tolist()==[2,0,1]
    assert r["root_count"]==1 and r["anchor_ancestry_holds"]==[]
    assert r["skipped_nonpalette_ancestry"]=={"10":[99]}
    assert not r["axis_program_admitted"] and not a["joint_role_teacher_mask"].any()
    cfg=RSSvNextConfig.tiny_for_test()
    model=RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim))
    seq,nodes=build_native_axis_scaffold_v1(model=model,rig_arrays=a)
    assert nodes==(10,20,30)
    from models.axis.rig_program_model_v6 import RigTokenKindV6 as K
    joint=seq.kind_ids[0]==int(K.JOINT)
    assert seq.pointer_a[0,joint].tolist()==[-1,0,1]
    assert seq.pointer_b[0,joint].tolist()==[-1,-1,-1]
    # Outlying helper must block conversion, not be clipped or deleted.
    a["joint_xyz"][1,0]=1.1
    with pytest.raises(ValueError,match="COORDINATE_RANGE_HOLD"):
        build_native_axis_scaffold_v1(model=model,rig_arrays=a)


def test_native_affine_transform_retained_and_outside_coordinate_marked():
    args=fixture()
    args["local"][2,0,0]=2.
    args["local"][2,0,3]=1.1
    args["world"][2]=args["world"][1]@args["local"][2]
    args["world"][0]=args["world"][2]@args["local"][0]
    a,r=measure_native_rig_v1(**args)
    assert r["nonuniform_affine_nodes"]==[20,30]
    assert r["outside_coordinate_domain"]==[20,30]
    assert np.array_equal(a["joint_world_gltf"][1],args["world"][2])
    assert np.all(a["joint_coord_indices_candidate"][1:]==-1)
    assert not r["teacher_admission"]


def test_independent_archive_binders_preserve_unknown_slr_and_palette(tmp_path):
    import json
    from hashlib import sha256
    from models.rss_vnext.native_rig_materialized_binding_v1 import (
        load_native_rig_inputs_v1, SCHEMA as RIG_SCHEMA, ADMISSION as RIG_ADMISSION,
    )
    from models.rss_vnext.native_codec_materialized_binding_v1 import (
        load_native_codec_inputs_v1, bind_materialized_native_codec_batch_v1,
        SCHEMA as CODEC_SCHEMA, ADMISSION as CODEC_ADMISSION,
        PARTIAL_ARCHIVE_SCHEMA,PARTIAL_ARCHIVE_ADMISSION,load_materialized_native_partial_r3_v1,
    )
    from models.rss_vnext.training_engine import architecture_digest,axis_teacher_sequence_sha256_v6
    from models.rss_vnext.realsas_virtual_camera_policy_v1 import target_canonical_and_six_cameras_v1
    cfg=replace(RSSvNextConfig.tiny_for_test(),component_signed_field_enabled=True,
                skin_decoder_mode="POINT_QUERY_CROSS_ATTENTION")
    model=RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim)).eval()
    rig,rr=measure_native_rig_v1(**fixture())
    v=np.array([[0,0,0],[.2,0,0],[0,.2,0]],np.float32)
    f=np.array([[0,1,2]],np.int64)
    b=np.array([[.25,.25,.5]],np.float32)
    surface=dict(vertices=v,faces=f,face_layer_ids=np.array([-1],np.int64),
        face_component_ids=np.array([0],np.int64),sample_face_ids=np.array([0],np.int64),
        sample_barycentric=b,sample_xyz=(v[f]*b[:,:,None]).sum(1),
        slr_numeric_known=np.array([False]),trainer_mask=np.array([False]),
        native_vertex_skin_numeric_known=np.ones(3,bool),
        native_palette_nodes=np.array([30,10,20],np.int64),
        native_skin_palette_order=np.array([[.2,.8,0],[.6,.4,0],[1,0,0]],np.float32))
    sr=dict(schema="BUSTED.NativeSurfaceTeacherMaterialization.v1",
        skin_state="NUMERIC_READY_AXIS_ORDER_HOLD",teacher_admission=False,model_batch_bound=False)
    def save(name,filename,arrays,report):
        folder=tmp_path/name;folder.mkdir();archive=folder/filename
        np.savez_compressed(archive,**arrays)
        report=dict(report,native_receipt_sha256="b"*64,source_asset_sha256="c"*64,
            frame={"canonical_from_reference_yup":np.eye(4).tolist()},
            targets_sha256=sha256(archive.read_bytes()).hexdigest())
        raw=json.dumps(report).encode();(folder/"REPORT.json").write_bytes(raw)
        return folder,sha256(raw).hexdigest(),report["targets_sha256"]
    rd,rh,ra=save("rig","NATIVE_RIG_TARGETS.npz",rig,rr)
    common=dict(dataset_manifest_sha256="a"*64,source_asset_sha256="c"*64,
        source_qualification_key="synthetic",architecture_sha256=architecture_digest(cfg),
        source_rights_independently_verified=True,canonical_frame_independently_verified=True,
        native_receipt_sha256="b"*64)
    rrow=dict(common,schema=RIG_SCHEMA,admission_status=RIG_ADMISSION,
        native_joint_frame_prefix_independently_verified=True,
        source_rig_as_encoder_input=False,rig_report_sha256=rh,rig_targets_sha256=ra)
    rargs=dict(model=model,rig_directory=rd,review_key="rig",manifest_sha256="a"*64,
        source_asset_sha256="c"*64,source_qualification_key="synthetic")
    with pytest.raises(ValueError,match="REVIEW_REQUIRED"):
        load_native_rig_inputs_v1(registry={},**rargs)
    inputs=load_native_rig_inputs_v1(registry={"rig":rrow},**rargs)
    assert inputs.native_node_ids==(10,20,30)
    # Independent rig input exists even before a surface archive is produced.
    sd,sh,sa=save("surface","NATIVE_SURFACE_TARGETS.npz",surface,sr)
    schema=cfg.semantic_role_schema()
    crow=dict(common,schema=CODEC_SCHEMA,admission_status=CODEC_ADMISSION,
        canonical_frame_sha256=inputs.canonical_frame_sha256,
        axis_teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(inputs.sequence),
        native_skin_full_coverage_independently_verified=True,
        source_slr_namespace_independently_verified=True,
        role_schema_id=schema.schema_id,role_names=list(schema.roles),
        source_geometry_as_encoder_input=False,
        surface_report_sha256=sh,surface_targets_sha256=sa,layer_namespace_sha256="d"*64)
    args=dict(model=model,rig=inputs,surface_directory=sd,review_key="codec",manifest_sha256="a"*64)
    with pytest.raises(ValueError,match="REVIEW_REQUIRED"):
        load_native_codec_inputs_v1(registry={},**args)
    bound=load_native_codec_inputs_v1(registry={"codec":crow},**args)
    assert bound.witness.face_layer_ids.tolist()==[-1]
    torch.testing.assert_close(bound.weights[0],torch.tensor([[.8,0,.2],[.4,0,.6],[0,0,1.]]))
    from models.rss_vnext.native_codec_materialized_binding_v1 import (
        GEOMETRY_ONLY_POLICY,GEOMETRY_ONLY_NAMESPACE_SHA256,
    )
    unreviewed_surface=dict(surface,face_layer_ids=np.array([1],np.int64),
        slr_numeric_known=np.array([True]))
    gd,gh,ga=save("geometry_only","NATIVE_SURFACE_TARGETS.npz",unreviewed_surface,sr)
    grow=dict(crow,skin_witness_semantic_policy=GEOMETRY_ONLY_POLICY,
        native_geometry_skin_witness_independently_verified=True,
        layer_namespace_sha256=GEOMETRY_ONLY_NAMESPACE_SHA256,
        surface_report_sha256=gh,surface_targets_sha256=ga)
    for key in ("source_slr_namespace_independently_verified","role_schema_id","role_names"):
        grow.pop(key)
    gargs=dict(args,surface_directory=gd)
    with pytest.raises(ValueError,match="REVIEW_REQUIRED"):
        load_native_codec_inputs_v1(registry={"codec":dict(grow,native_geometry_skin_witness_independently_verified=False)},**gargs)
    geo=load_native_codec_inputs_v1(registry={"codec":grow},**gargs)
    assert geo.witness.face_layer_ids.tolist()==[-1]
    assert geo.witness.layer_namespace_sha256==GEOMETRY_ONLY_NAMESPACE_SHA256
    torch.testing.assert_close(geo.weights,bound.weights)
    with pytest.raises(ValueError,match="BARYCENTRIC_DOMAIN"):
        geo.witness.replay(require_layer_partition=True)

    _,cam=target_canonical_and_six_cameras_v1(1)
    with torch.no_grad():
        state=model.encode_generated_multiview(torch.rand(1,2,4,16,16),None,
            generated_rgba=torch.rand(1,6,4,16,16),generated_cameras=cam,
            generated_normals=torch.zeros(1,6,3,16,16),
            generation_checkpoint_sha256="e"*64,source_binding_sha256="f"*64)
    batch=bind_materialized_native_codec_batch_v1(model=model,state=state,inputs=bound,
        source_binding_sha256="f"*64,admission_key="codec")
    assert batch.topology_teacher_tokens is None
    assert batch.native_face_witness is bound.witness
    assert torch.equal(batch.source_dense_weights,bound.weights)
    # Same canonical rig, separate partial archive and independent R3 review.
    from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1,tensor_sha256_v1
    from models.rss_vnext.native_source_skin_field_v1 import (
        SourceNativeR3SkinFieldTeacherV1,SCHEMA as R3_SCHEMA,ADMISSION as R3_ADMISSION,
    )
    pv=np.concatenate((v,np.array([[.2,.2,0]],np.float32)))
    pf=np.array([[0,1,2],[1,3,2]],np.int64)
    pb=np.repeat(b,2,axis=0)
    ps={**surface,"vertices":pv,"faces":pf,"face_layer_ids":np.array([-1,-1],np.int64),
        "face_component_ids":np.array([0,0],np.int64),"sample_face_ids":np.array([0,1],np.int64),
        "sample_barycentric":pb,"sample_xyz":(pv[pf]*pb[:,:,None]).sum(1),
        "slr_numeric_known":np.array([False,False]),"trainer_mask":np.zeros(2,bool),
        "native_vertex_skin_numeric_known":np.array([True,True,True,False]),
        "skin_numeric_known":np.array([True,False]),
        "native_skin_palette_order":np.concatenate((surface["native_skin_palette_order"],np.zeros((1,3),np.float32)))}
    pd,ph,pa=save("partial","NATIVE_SURFACE_TARGETS.npz",ps,
        dict(sr,skin_state="INCOMPLETE_VERTEX_SKIN_HOLD"))
    prow=dict(crow,schema=PARTIAL_ARCHIVE_SCHEMA,admission_status=PARTIAL_ARCHIVE_ADMISSION,
        native_skin_partial_support_independently_verified=True,
        surface_report_sha256=ph,surface_targets_sha256=pa)
    prow.pop("native_skin_full_coverage_independently_verified")
    witness=NativeFaceLayerSamplesV1(**{k:torch.from_numpy(ps[k]) for k in (
        "vertices","faces","face_layer_ids","face_component_ids","sample_face_ids","sample_barycentric")},
        source_asset_sha256="c"*64,layer_namespace_sha256="d"*64)
    teacher=SourceNativeR3SkinFieldTeacherV1(source_face_witness=witness,
        native_skin=torch.from_numpy(ps["native_skin_palette_order"][:,[1,2,0]].copy()),
        source_qualification_key="synthetic",axis_teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(inputs.sequence),
        native_skin_joint_order_sha256=tensor_sha256_v1(torch.tensor(inputs.native_node_ids,dtype=torch.long)),
        sample_mask=torch.tensor([True,False]),native_vertex_skin_mask=torch.tensor([True,True,True,False]))
    r3=dict(schema=R3_SCHEMA,admission_status=R3_ADMISSION,dataset_manifest_sha256="a"*64,
        source_asset_sha256="c"*64,source_face_witness_sha256=witness.receipt_sha256(),
        teacher_receipt_sha256=teacher.receipt_sha256(),native_skin_sha256=tensor_sha256_v1(teacher.native_skin),
        axis_teacher_sequence_sha256=teacher.axis_teacher_sequence_sha256,
        native_skin_joint_order_sha256=teacher.native_skin_joint_order_sha256,
        native_vertex_skin_mask_sha256=tensor_sha256_v1(teacher.native_vertex_skin_mask),
        native_skin_coverage_policy="QUALIFIED_VERTEX_AND_TRIANGLE_MASK_V1",
        source_geometry_rig_skin_share_original_asset_identity=True,
        source_surface_barycentric_is_native_not_student_nearest=True,
        source_skin_visible_only_to_loss=True,rights_source_qualified=True)
    pargs=dict(args,surface_directory=pd,review_key="partial")
    with pytest.raises(ValueError,match="NOT_ADMITTED"):
        load_materialized_native_partial_r3_v1(registry={"partial":prow},**pargs)
    loaded=load_materialized_native_partial_r3_v1(
        registry={"partial":prow,"synthetic:native_r3":r3},**pargs)
    assert loaded.receipt_sha256()==teacher.receipt_sha256()
    assert loaded.sample_mask.tolist()==[True,False]
    assert loaded.native_skin[-1].sum()==0
    with pytest.raises(ValueError,match="REVIEW_REQUIRED"):
        load_native_codec_inputs_v1(registry={"partial":prow},**pargs)
    with (rd/"NATIVE_RIG_TARGETS.npz").open("ab") as fh:fh.write(b"drift")
    with pytest.raises(ValueError,match="ARCHIVE_DRIFT"):
        load_native_rig_inputs_v1(registry={"rig":rrow},**rargs)
    with (sd/"NATIVE_SURFACE_TARGETS.npz").open("ab") as fh:fh.write(b"drift")
    with pytest.raises(ValueError,match="ARCHIVE_DRIFT"):
        load_native_codec_inputs_v1(registry={"codec":crow},**args)


def test_partial_native_frame_archive_binds_only_prefix_not_codec(tmp_path):
    import json
    from hashlib import sha256
    from models.rss_vnext.native_rig_materialized_binding_v1 import (
        load_native_rig_inputs_v1,NativePartialRigInputsV1,NativeRigInputsV1,
        PARTIAL_SCHEMA,PARTIAL_ADMISSION,
    )
    from models.rss_vnext.training_engine import architecture_digest,source_surface_tensor_sha256
    from models.axis.rig_program_model_v6 import RigTokenKindV6 as K
    cfg=RSSvNextConfig.tiny_for_test()
    model=RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim))
    a,report=measure_native_rig_v1(**fixture())
    # Fixture represents an unavailable rigid rotation label, not a source
    # transform repair. The original native node remains in the graph.
    a["joint_rotation_numeric_valid"][1]=False
    a["joint_rotation_candidate"][1]=0.
    with pytest.raises(ValueError,match="DOMAIN_HOLD"):
        build_native_axis_scaffold_v1(model=model,rig_arrays=a)
    seq,nodes=build_native_axis_scaffold_v1(model=model,rig_arrays=a,allow_partial_frames=True)
    assert nodes==(10,20,30)
    frames=seq.kind_ids==int(K.FRAME)
    known=frames&(seq.frame_6d!=0).any(-1)
    assert known[frames].tolist()==[True,False,True]
    archive=tmp_path/"NATIVE_RIG_TARGETS.npz"
    np.savez_compressed(archive,**a)
    report.update(native_receipt_sha256="b"*64,source_asset_sha256="c"*64,
        targets_sha256=sha256(archive.read_bytes()).hexdigest(),
        frame={"canonical_from_reference_yup":np.eye(4).tolist()})
    raw=json.dumps(report).encode()
    (tmp_path/"REPORT.json").write_bytes(raw)
    row=dict(schema=PARTIAL_SCHEMA,admission_status=PARTIAL_ADMISSION,
        dataset_manifest_sha256="a"*64,source_asset_sha256="c"*64,
        source_qualification_key="synthetic",architecture_sha256=architecture_digest(cfg),
        source_rights_independently_verified=True,canonical_frame_independently_verified=True,
        native_joint_frame_prefix_independently_verified=False,
        source_joint_graph_independently_verified=True,
        source_known_rotation_rows_independently_verified=True,
        source_rig_as_encoder_input=False,native_receipt_sha256="b"*64,
        rig_report_sha256=sha256(raw).hexdigest(),rig_targets_sha256=report["targets_sha256"],
        source_frame_known_event_mask_sha256=source_surface_tensor_sha256(known))
    kw=dict(model=model,rig_directory=tmp_path,review_key="rig",manifest_sha256="a"*64,
        source_asset_sha256="c"*64,source_qualification_key="synthetic")
    with pytest.raises(ValueError,match="MASK_DRIFT"):
        load_native_rig_inputs_v1(**kw,registry={"rig":dict(row,
            source_frame_known_event_mask_sha256="f"*64)})
    inputs=load_native_rig_inputs_v1(**kw,registry={"rig":row})
    assert isinstance(inputs,NativePartialRigInputsV1)
    assert not isinstance(inputs,NativeRigInputsV1)
    assert torch.equal(inputs.frame_known_event_mask,known)
    a["joint_rotation_candidate"][1,0]=1.
    with pytest.raises(ValueError,match="PARTIAL_FRAME_SENTINEL"):
        build_native_axis_scaffold_v1(model=model,rig_arrays=a,allow_partial_frames=True)
