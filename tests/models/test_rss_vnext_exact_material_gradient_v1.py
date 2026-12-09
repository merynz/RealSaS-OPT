from dataclasses import replace
import pytest
import torch
from torch import nn
from models.rss_vnext.training_gradient_interference_v1 import audit_exact_material_gradient_reachability_v1 as audit
from models.rss_vnext.native_material_training_v1 import (
    NATIVE_STAGE,NativeMaterialWeightsV1,configure_material_stage_v1,material_teacher_fields_v1)
from models.rss_vnext.material_canonical_frame_v1 import (
    CanonicalProfileV1,SCALE_EDGES,calibrate_anatomical_frame_v1,CanonicalGridAdapterV1)
from models.rss_vnext.native_canonical_record_geometry_v1 import NativeCanonicalRecordGeometryV1
from models.rss_vnext.native_canonical_axis_v1 import NativeCanonicalAXISPayloadV1
from models.rss_vnext.humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1
from tests.models.test_rss_vnext_material_domain_v1 import _case
from tests.models.test_rss_vnext_unified_character_model import model


def test_exact_gradient_states_and_no_mutation():
    a,b,c,d=(nn.Parameter(torch.tensor(2.)) for _ in range(4))
    d.requires_grad_(False);a.grad=torch.tensor(9.)
    terms={"x":(a*a+b*0,2.),"y":(c*0,1.)}
    names=(("axis.a",a),("mira.codec.b",b),("unused",c),("vision.frozen",d))
    total=sum(v*w for v,w in terms.values())
    r=audit(named_parameters=names,loss_terms=terms,total_loss=total,
        max_trainable_elements=3,required_routes={"x":("axis.","mira.codec."),"y":("axis.",)})
    x=r["terms"]["x"]["parameters"]
    assert [x[k]["state"] for k in ("axis.a","mira.codec.b","unused")]==["NONZERO","CONNECTED_ZERO","DISCONNECTED"]
    assert r["frozen_tensor_counts"]=={"SOURCE_VISION":1}
    assert not r["required_routes_connected"]
    assert a.grad.item()==9. and b.grad is None and c.grad is None
    with pytest.raises(ValueError,match="BUDGET_HOLD"):
        audit(named_parameters=names,loss_terms=terms,total_loss=total,max_trainable_elements=2)
    with pytest.raises(ValueError,match="TOTAL_DRIFT"):
        audit(named_parameters=names,loss_terms=terms,total_loss=total+1,max_trainable_elements=3)
    total.backward()
    assert a.grad.item()==17.


def test_actual_unified_v8_native_objective_gradient_reachability():
    old,teacher,sequence,registry=_case(auxiliary=True)
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import LABELS_V8,KINDS_V8,TAXONOMY_V8_SHA256
    net=model(replace(old.cfg,tessa_surface_requirement="OPTIONAL_RESEARCH",
        humanoid_auxiliary_class_labels=LABELS_V8,humanoid_auxiliary_class_kinds=KINDS_V8,
        humanoid_auxiliary_taxonomy_sha256=TAXONOMY_V8_SHA256,
        material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        material_record_cell_spacing=.5,material_record_max_vertices=4,material_record_code_width=24))
    w=teacher.source_face_witness
    profile=CanonicalProfileV1.provisional_a()
    frame=calibrate_anatomical_frame_v1(profile,profile.xyz,torch.ones(19,dtype=torch.bool),
        torch.ones(len(SCALE_EDGES),dtype=torch.bool))
    p,_=axis_joint_rest_from_sequence_v1(sequence,net.axis.config)
    bind=torch.eye(4).repeat(len(p),1,1);bind[:,:3,3]=p
    g=NativeCanonicalRecordGeometryV1(frame,bind,torch.linalg.inv(bind),w.vertices.clone(),
        teacher.native_skin_joint_order_sha256)
    a=NativeCanonicalAXISPayloadV1(CanonicalGridAdapterV1(torch.zeros(3,dtype=torch.double),4.,.8),
        torch.empty(0,3),torch.empty(0,3),torch.empty(0,4))
    kw=dict(manifest="e"*64,source_key="qualified")
    registry["qualified:native_canonical_geometry"]=g.receipt_fields(w,teacher.native_skin,**kw)
    registry["qualified:native_canonical_axis"]=a.receipt_fields(sequence,net.axis.config,g,w,teacher.native_skin,**kw)
    registry["qualified:material_codec"].update(material_teacher_fields_v1(net,teacher,sequence,"e"*64))
    configure_material_stage_v1(net,NATIVE_STAGE)
    from tools.truth_foundry.native_mechanical_teacher_binding_v1 import build_reviewed_joint_function_targets_v1
    fn=build_reviewed_joint_function_targets_v1(teacher=teacher,sequence=sequence,axis_nodes=[10,20],
        review_rows=[(10,"twist",True,"AUTHORED_AXIAL_ROTATION_DISTRIBUTION","a"*64),
                     (10,"correction",True,"AUTHORED_POSE_DEPENDENT_CORRECTION","b"*64)],
        manifest="e"*64)
    registry["qualified:native_joint_functions"]=fn.receipt_fields(teacher,sequence,manifest="e"*64)
    from tools.truth_foundry.native_factory_conditional_v8 import bind_conditional_native_v8
    kw,channels=bind_conditional_native_v8(model=net,base=dict(teacher=teacher,sequence=sequence,
        manifest="e"*64,registry=registry,canonical=g,canonical_axis=a),
        channels={"joint_function_targets":fn})
    assert channels["expected_terms"]["joint_function_targets"]==["joint_function"]
    r=net.native_material_objective_v1(**kw,negative_budget=64)
    assert "native_semantic" not in r["terms"] and "joint_function" in r["terms"]
    grads=torch.autograd.grad(r["terms"]["joint_function"],
        (net.humanoid_auxiliary_joint_owner.function_head[-1].weight,
         net.axis.scene_cross_attention.in_proj_weight),retain_graph=True)
    assert all(bool(torch.isfinite(q).all()) and q.norm()>0 for q in grads)
    weights=NativeMaterialWeightsV1()
    report=audit(named_parameters=net.named_parameters(),
        loss_terms={k:(v,getattr(weights,k)) for k,v in r["terms"].items()},
        total_loss=r["loss"],max_trainable_elements=sum(p.numel() for p in net.parameters() if p.requires_grad),
        required_routes={"position":("tessa.material_domain.record_codec.xyz_head.",),
            "axis":("axis.",),"skin":("mira.codec.",),
            "bind_position":("tessa.material_domain.record_bind_relation.",),
            "reference_cycle":("tessa.material_domain.record_bind_relation.","axis.","mira.codec.")})
    assert report["required_routes_connected"],report["route_failures"]
    assert report["full_trainable_tensor_coverage"]
    from models.rss_vnext.material_loss_calibration_v1 import summarize_native_gradient_audit_v1
    summary=summarize_native_gradient_audit_v1(report)
    assert summary["terms"]["position"]["weight"]==100.
    assert summary["terms"]["skin"]["weight"]==1.
    assert summary["required_routes_connected"]
    assert not summary["optimizer_step_performed"]
    assert any(r["weighted_norm"]>0 for r in summary["terms"]["position"]["owners"].values())
    assert all(p.grad is None for p in net.parameters())
    r["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    from tools.truth_foundry.native_factory_native_evaluator_v8 import evaluate_native_reconstruction_v8
    net.eval()
    result=evaluate_native_reconstruction_v8(model=net,teacher=teacher,sequence=sequence,
        manifest="e"*64,registry=registry,canonical=g,canonical_axis=a,
        max_replay_faces=64,max_steps_per_owner=16,probe_seed=9)
    assert result["capacity"]["budgets"]["vertex_rows"]["actual"]==len(w.vertices)
    assert result["axis_structure_teacher_forced"] and not result["stationary_receipt_minted"]
    assert not result["training_admission"]
    if result["status"] in ("FREE_COUNT_HOLD","FREE_FACE_HOLD"):
        assert result["measurements"]["free_oriented_topology_exact"]==0
        assert result["measurements"]["hard_source_skin_tv"] is None
    from tools.truth_foundry.native_factory_token_evaluator_v8 import evaluate_native_token_transfer_v8
    token=evaluate_native_token_transfer_v8(model=net,teacher=teacher,sequence=sequence,
        manifest="e"*64,registry=registry,canonical=g,canonical_axis=a,
        max_replay_faces=64,max_steps_per_owner=16,probe_seed=9)
    assert token["status"]=="STATIONARY_PARENT_MISSING"
    assert all(v is None for v in token["measurements"].values())
    assert not token["training_admission"]



def test_calibration_distinguishes_weights_and_actor_coverage():
    from models.rss_vnext.material_loss_calibration_v1 import (
        summarize_native_gradient_audit_v1,aggregate_native_gradient_calibration_v1)
    a=nn.Parameter(torch.tensor(2.));b=nn.Parameter(torch.tensor(1.))
    terms={"position":(a*a,100.),"skin":(a*10+b*0,1.)}
    report=audit(named_parameters=(("axis.a",a),("mira.codec.b",b)),loss_terms=terms,
        total_loss=sum(v*w for v,w in terms.values()),max_trainable_elements=2)
    s=summarize_native_gradient_audit_v1(report)
    p=s["terms"]["position"]["owners"];q=s["terms"]["skin"]["owners"]
    owner=next(k for k,v in p.items() if v["state"]=="NONZERO")
    other=next(k for k in p if k!=owner)
    assert p[owner]["raw_norm"]==4. and p[owner]["weighted_norm"]==400.
    assert q[owner]["weighted_norm"]==10.
    assert p[owner]["magnitude_share"]==pytest.approx(400/410)
    assert p[other]["state"]=="DISCONNECTED" and q[other]["state"]=="CONNECTED_ZERO"
    out=aggregate_native_gradient_calibration_v1({"a":"wing","b":"wing","c":"body"},{"a":s,"c":s})
    row=next(r for r in out["rows"] if r["stratum"]=="wing" and r["term"]=="position" and r["owner"]==owner)
    assert row["actor_count"]==2 and row["unmeasured_actor"]==1 and row["nonzero"]==1
    assert out["unmeasured_actor_ids"]==["b"] and not out["automatic_weight_update"]
    assert a.grad is None and b.grad is None


def test_fixed_native_structure_skin_payload_is_causal_and_source_code_independent():
    from models.axis.rig_program_model_v6 import RigTokenKindV6
    from tools.truth_foundry.native_factory_token_evaluator_v8 import emit_fixed_structure_skin_payload_v8
    net,teacher,seq,registry=_case()
    net.eval()
    with torch.no_grad():
        from models.rss_vnext.native_material_training_v1 import _encode,_memory
        z,*_=_encode(net,teacher,seq,"e"*64,registry)
        out=net.tessa.material_domain.decode(z)
        memory=_memory(net,out,teacher.source_face_witness.faces)
        emitted,slots=emit_fixed_structure_skin_payload_v8(net.axis,memory,seq)
        altered=seq.skin_code_ids.clone()
        altered[0,slots]=(emitted.skin_code_ids[0,slots]+1)%net.axis.config.skin_vocab_size
        again,_=emit_fixed_structure_skin_payload_v8(net.axis,memory,replace(seq,skin_code_ids=altered))
        assert torch.equal(emitted.skin_code_ids,again.skin_code_ids)
        for k in vars(seq):
            if k!="skin_code_ids":
                assert torch.equal(getattr(seq,k),getattr(emitted,k))
        full=net.axis(memory,emitted,material_joint_order=tuple(range(out.articulation_h.shape[1])))
        assert torch.equal(full["skin_code_logits"][0,slots-1].argmax(-1),emitted.skin_code_ids[0,slots])


def test_token_measurement_real_axis_and_mira_on_fixed_native_carrier():
    # Isolate the downstream token evaluator after a real legacy native
    # stationary replay. The canonical V8 entry still requires its own
    # full exact stationary gate; this fixture is not V8 admission.
    from models.rss_vnext.native_material_training_v1 import (
        material_stationary_fields_v1,_stationary_material_replay_v1)
    from tools.truth_foundry.native_factory_token_evaluator_v8 import _measure_emitted_payload_v8
    net,teacher,seq,registry=_case()
    net.eval()
    registry["qualified:material_stationary_fsq"]={**material_stationary_fields_v1(net,teacher,seq,"e"*64),
        "max_admitted_source_codec_weight_mae":1.}
    with torch.no_grad():
        replay=_stationary_material_replay_v1(net,teacher=teacher,sequence=seq,manifest="e"*64,registry=registry)
        pivots,_=axis_joint_rest_from_sequence_v1(seq,net.axis.config)
        report=_measure_emitted_payload_v8(net,teacher,replay,reference_xyz=teacher.source_face_witness.vertices,
            source_pivots=pivots,adapter=CanonicalGridAdapterV1(torch.zeros(3,dtype=torch.double),1.,1.),probe_seed=9)
    assert report["measurements"]["emitted_fsq_payload_replay_exact"]==1
    assert 0<=report["measurements"]["free_hard_skin_tv"]<=1
    assert report["measurements"]["free_posed_surface_rmse_anatomical"]>=0
    assert report["hard_decoder_max_abs_error"]<=1e-5


def test_actual_v8_structural_only_native_objective_and_step():
    """Synthetic test authority ONLY; no source actor qualification."""
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import LABELS_V8,KINDS_V8,TAXONOMY_V8_SHA256
    from models.rss_vnext.native_canonical_axis_v1 import STRUCTURAL_MECHANICS_SCOPE
    from models.rss_vnext.training_engine import axis_teacher_sequence_sha256_v6
    old,teacher,sequence,registry=_case(auxiliary=True)
    net=model(replace(old.cfg,tessa_surface_requirement="OPTIONAL_RESEARCH",
        humanoid_auxiliary_class_labels=LABELS_V8,humanoid_auxiliary_class_kinds=KINDS_V8,
        humanoid_auxiliary_taxonomy_sha256=TAXONOMY_V8_SHA256,
        material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        material_record_cell_spacing=.5,material_record_max_vertices=4,material_record_code_width=24))
    sequence=replace(sequence,dof_masks=torch.zeros_like(sequence.dof_masks))
    seqhash=axis_teacher_sequence_sha256_v6(sequence)
    teacher=replace(teacher,axis_teacher_sequence_sha256=seqhash)
    registry["qualified"].update(axis_teacher_sequence_sha256=seqhash,teacher_receipt_sha256=teacher.receipt_sha256())
    w=teacher.source_face_witness
    profile=CanonicalProfileV1.provisional_a()
    frame=calibrate_anatomical_frame_v1(profile,profile.xyz,torch.ones(19,dtype=torch.bool),
        torch.ones(len(SCALE_EDGES),dtype=torch.bool))
    p,_=axis_joint_rest_from_sequence_v1(sequence,net.axis.config)
    bind=torch.eye(4).repeat(len(p),1,1);bind[:,:3,3]=p
    g=NativeCanonicalRecordGeometryV1(frame,bind,torch.linalg.inv(bind),w.vertices.clone(),
        teacher.native_skin_joint_order_sha256)
    a=NativeCanonicalAXISPayloadV1(CanonicalGridAdapterV1(torch.zeros(3,dtype=torch.double),4.,.8),
        torch.empty(0,3),torch.empty(0,3),torch.empty(0,4),source_mechanics_scope=STRUCTURAL_MECHANICS_SCOPE)
    scope=dict(manifest="e"*64,source_key="qualified")
    registry["qualified:native_canonical_geometry"]=g.receipt_fields(w,teacher.native_skin,**scope)
    registry["qualified:native_canonical_axis"]=a.receipt_fields(sequence,net.axis.config,g,w,teacher.native_skin,**scope)
    registry["qualified:material_codec"]=dict(material_teacher_fields_v1(net,teacher,sequence,"e"*64),
        source_mechanics_scope=STRUCTURAL_MECHANICS_SCOPE)
    configure_material_stage_v1(net,NATIVE_STAGE)
    kw=dict(teacher=teacher,sequence=sequence,manifest="e"*64,registry=registry,
        canonical=g,canonical_axis=a,negative_budget=64)
    row=registry["qualified:material_codec"]
    row["frame_dof_qualified"]=True
    with pytest.raises(ValueError,match="UNKNOWN_MECHANICS_CLAIM"):
        net.native_material_objective_v1(**kw)
    row["frame_dof_qualified"]=False
    r=net.native_material_objective_v1(**kw)
    assert {"position","axis","skin","bind_position","reference_cycle","quantization"}<=set(r["terms"])
    assert "component_part_attention" not in r["terms"] and "part_surface_support" not in r["terms"]
    assert torch.isfinite(r["loss"])
    trainable=[(n,p) for n,p in net.named_parameters() if p.requires_grad]
    opt=torch.optim.AdamW([p for _,p in trainable],lr=1e-4)
    r["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for _,p in trainable if p.grad is not None)
    selected={}
    for prefix in ("tessa.material_domain.","axis.","mira.codec."):
        selected[prefix]=next(p for n,p in trainable if n.startswith(prefix)
                              and p.grad is not None and bool(p.grad.abs().sum()>0))
    before={k:p.detach().clone() for k,p in selected.items()}
    opt.step()
    assert all(not torch.equal(before[k],p) for k,p in selected.items())
