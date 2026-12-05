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
