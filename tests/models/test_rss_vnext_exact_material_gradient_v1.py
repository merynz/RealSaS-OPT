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
    old,teacher,sequence,registry=_case()
    net=model(replace(old.cfg,tessa_surface_requirement="OPTIONAL_RESEARCH",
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
    r=net.native_material_objective_v1(teacher=teacher,sequence=sequence,
        manifest="e"*64,registry=registry,canonical=g,canonical_axis=a,negative_budget=64)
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
    assert all(p.grad is None for p in net.parameters())
    r["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
