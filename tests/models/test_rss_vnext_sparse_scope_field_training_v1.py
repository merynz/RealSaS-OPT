from dataclasses import replace
import pytest
import torch
from models.rss_vnext import RSSvNextConfig,RSSvNextPatchEncoderForTests,RSSvNextUnifiedCharacterModel
from models.rss_vnext.component_context_sequence_v1 import ComponentContextSequenceV1
from models.rss_vnext.sparse_scope_field_training_v1 import (
    SparseScopeFieldTeacherV1,sparse_scope_field_objective_v1,SCHEMA,
)
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.realsas_virtual_camera_policy_v1 import target_canonical_and_six_cameras_v1


def _case(n=4,complete=True):
    torch.manual_seed(629)
    torch.set_num_threads(1)
    cfg=replace(RSSvNextConfig.tiny_for_test(),component_signed_field_enabled=True,
        component_context_sequence_enabled=True)
    model=RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim))
    sequence=model.component_udf.context_sequence
    _,cameras=target_canonical_and_six_cameras_v1(1)
    state=model.encode_generated_multiview(torch.rand(1,2,4,16,16),None,
        generated_rgba=torch.rand(1,6,4,16,16),generated_cameras=cameras,
        generated_normals=torch.zeros(1,6,3,16,16),
        generation_checkpoint_sha256="e"*64,source_binding_sha256="f"*64)
    q=torch.tensor([[0.,0.,0.],[.2,.3,.1],[-.2,0.,.1]])
    sr=torch.arange(n).repeat_interleave(2)
    qr=torch.tensor([0,1]).repeat(n)
    u=torch.linspace(.01,.9,2*n)
    k=torch.full((n,),-1,dtype=torch.long)
    k[0]=0;k[1]=1
    sm=sr==0
    s=torch.zeros_like(u);s[0]=-u[0];s[1]=u[1]
    teacher=SparseScopeFieldTeacherV1(q,torch.arange(n)+17,k,qr,sr,u,s,sm,complete,"scope")
    identity=dict(manifest_sha256="a"*64,source_asset_sha256="b"*64,
        source_qualification_key="native",source_binding_sha256="f"*64,
        generation_checkpoint_sha256="e"*64,tensor_digest=tensor_sha256_v1)
    row=dict(schema=SCHEMA,admission_status="QUALIFIED_SPARSE_GEOMETRIC_SCOPE_FIELDS",
        dataset_manifest_sha256="a"*64,source_asset_sha256="b"*64,
        source_qualification_key="native",source_binding_sha256="f"*64,generation_checkpoint_sha256="e"*64,
        coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",independently_complete_inventory=complete,
        source_rights_independently_verified=True,canonical_frame_independently_verified=True,
        geometric_scope_addresses_independently_verified=True,exact_udf_independently_verified=True,
        known_domain_labels_independently_verified=True,signed_distance_independently_verified=True,
        native_shell_bijection_required=False,source_geometry_as_encoder_input=False,
        tensor_sha256={k:tensor_sha256_v1(v) for k,v in teacher.tensor_fields().items()})
    args=dict(model=model,state=state,context_sequence=sequence,teacher=teacher,registry={"scope":row},
              step_budget=n+1,pair_chunk=16,**identity)
    return model,sequence,args


@pytest.mark.parametrize("complete",[True,False])
def test_sparse_variable_context_loss_same_h_and_no_fixed_slot_limit(complete):
    model,sequence,args=_case(70,complete)
    original=args["state"].region_slot_features
    losses,report=sparse_scope_field_objective_v1(**args)
    assert report["observed_scopes"]==70 and report["stop_supervised"]==complete
    assert report["unknown_kind_scopes"]==68 and report["signed_scopes"]==1
    assert len(set(report["matched_predicted_contexts"]))==70
    assert args["state"].region_slot_features is original
    assert original.shape[1]==model.cfg.region_slots
    losses["total"].backward()
    for p in (model.iris.scene.scene_queries,model.component_udf.distance[0].weight,
              model.component_udf.signed_distance[0].weight,sequence.existence.weight,
              sequence.recurrent.weight_hh):
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().sum()>0


def test_sparse_scope_requires_exact_receipt_and_full_work_budget():
    _,_,args=_case()
    with pytest.raises(ValueError,match="RECEIPT_DRIFT"):
        sparse_scope_field_objective_v1(**{**args,"registry":{}})
    with pytest.raises(ValueError,match="WORK_BUDGET_HOLD"):
        sparse_scope_field_objective_v1(**{**args,"match_pair_budget":1})
    with pytest.raises(ValueError,match="TRAIN_RESOURCE_HOLD"):
        sparse_scope_field_objective_v1(**{**args,"step_budget":4})
    with pytest.raises(ValueError,match="SIGN_AUTHORITY"):
        replace(args["teacher"],scope_kind=torch.full((4,),-1,dtype=torch.long)).validate()


def test_materialized_scope_binder_binds_exact_review_partition(tmp_path):
    import json
    import hashlib
    import numpy as np
    from models.rss_vnext.native_scope_materialized_binding_v1 import bind_materialized_scope_batch_v1,REVIEW_SCHEMA,REPORT_SCHEMA
    from models.rss_vnext.native_rig_materialized_binding_v1 import frame_digest_v1
    from models.rss_vnext.training_engine import RSSvNextStructuralTrainingBatch
    from types import SimpleNamespace
    _,_,args=_case(4,True)
    teacher=args["teacher"]
    batch=RSSvNextStructuralTrainingBatch(rgba=args["state"].observed_rgba,camera_features=None,
        source_qualification_key="native",product_source_binding_sha256="f"*64,
        product_generation_checkpoint_sha256="e"*64,
        seeded_tessa_source_teacher=SimpleNamespace(source_asset_sha256="b"*64))
    targets=tmp_path/"SCOPED_FIELD_TARGETS.npz"
    np.savez_compressed(targets,**{k:v.numpy() for k,v in teacher.tensor_fields().items()},
        inventory_complete=np.asarray(True))
    digest=hashlib.sha256(targets.read_bytes()).hexdigest()
    transform=np.eye(4).tolist()
    frame=frame_digest_v1({"frame":{"canonical_from_reference_yup":transform}})
    review=dict(canonical_from_reference_yup=transform,scope_ids=teacher.scope_ids.tolist(),
        scope_kind=teacher.scope_kind.tolist(),native_face_ids=list(range(4)),
        face_scope_ids=teacher.scope_ids.tolist(),inventory_complete=True)
    report=dict(schema=REPORT_SCHEMA,native_receipt_sha256="c"*64,source_asset_sha256="b"*64,
        scene_sha256="d"*64,decision_sha256="1"*64,targets_sha256=digest,
        teacher_admission=False,model_batch_bound=False,review=review)
    rpath=tmp_path/"REPORT.json"
    def write_report():
        rpath.write_text(json.dumps(report))
        return hashlib.sha256(rpath.read_bytes()).hexdigest()
    row=dict(schema=REVIEW_SCHEMA,admission_status="QUALIFIED_NATIVE_SCOPE_MATERIALIZED_INPUTS",
        dataset_manifest_sha256="a"*64,source_asset_sha256="b"*64,scene_sha256="d"*64,
        decision_sha256="1"*64,source_qualification_key="native",native_receipt_sha256="c"*64,
        canonical_frame_sha256=frame,source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,scope_partition_independently_verified=True,
        exact_udf_independently_verified=True,source_geometry_as_encoder_input=False,
        report_sha256=write_report(),targets_archive_sha256=digest,native_component_inventory_sha256="2"*64,
        independently_complete_inventory=True,known_domain_labels_independently_verified=True,
        signed_distance_independently_verified=True)
    field=dict(args["registry"]["scope"],targets_archive_sha256=digest,
        native_component_inventory_sha256="2"*64,observed_rgba_sha256=tensor_sha256_v1(batch.rgba))
    def run():
        return bind_materialized_scope_batch_v1(batch,directory=tmp_path,review_key="review",
            review_registry={"review":row},admission_key="scope",teacher_registry={"scope":field},
            manifest_sha256="a"*64,native_receipt_sha256="c"*64,source_asset_sha256="b"*64,
            scene_sha256="d"*64,decision_sha256="1"*64,canonical_frame_sha256=frame)
    assert torch.equal(run().sparse_scope_source_teacher.scope_ids,teacher.scope_ids)
    review["scope_kind"][0]=-1
    row["report_sha256"]=write_report()
    with pytest.raises(ValueError,match="PARTITION_DRIFT"):
        run()
