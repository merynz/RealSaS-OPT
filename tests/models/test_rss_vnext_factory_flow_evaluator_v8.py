from types import SimpleNamespace
import pytest
import torch
from models.axis.rig_program_model_v6 import AXISSequenceV6,RigProgramEventV6 as E,RigTokenKindV6 as K
from models.rss_vnext.material_record_behavior_v1 import RoleRotationProbeV1,surface_trace_v1,generated_role_probe_poses_v1
from models.rss_vnext.material_record_aux_probe_v1 import AuxiliaryRotationProbeV1
from models.rss_vnext.material_observation_pose_v1 import GeneratedObservationPosePolicyV1
from tools.truth_foundry.native_factory_flow_evaluator_v8 import (
    symmetric_quadrature_distance_v8,_reviewed_action_recall_v8,measure_generated_flow_candidate_v8)


def test_quadrature_distance_exact_translation_and_chunk_parity():
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=torch.double)
    f=torch.tensor([[0,1,2]])
    a=surface_trace_v1(x,f,x[None],max_samples=3)
    y=x+torch.tensor([0.,0.,2.])
    b=surface_trace_v1(y,f,y[None],max_samples=3)
    assert symmetric_quadrature_distance_v8(a,a,chunk=1).item()==0.
    assert symmetric_quadrature_distance_v8(a,b,chunk=1).item()==pytest.approx(2.)
    assert symmetric_quadrature_distance_v8(b,a,chunk=3).item()==pytest.approx(2.)


def test_action_address_denominator_does_not_count_repeated_axes_as_new_parts():
    p=(RoleRotationProbeV1(0,0,.1),RoleRotationProbeV1(0,1,.1),
       AuxiliaryRotationProbeV1(1,(-1.,-1.,-1.),(1.,1.,1.),2,.2))
    assert _reviewed_action_recall_v8(p,[True,False,True])==(.5,2)
    assert _reviewed_action_recall_v8(p,[True,True,True])==(1.,2)


def test_bootstrap_reference_actions_compose_bind_lbs_and_missing_role_holds():
    # Actual FK/LBS on a synthetic generated candidate, NOT a learned FLOW fit.
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=torch.double)
    f=torch.tensor([[0,1,2]])
    pivot=torch.tensor([[2.,0.,0.]],dtype=torch.double)
    mat=torch.eye(4,dtype=torch.double)[None];mat[0,0,3]=2.
    seq=AXISSequenceV6.from_events([E(K.BOS),E(K.JOINT,pointer_b=0),
        E(K.FRAMES_START),E(K.FRAME,pointer_a=0,frame_6d=(1.,0.,0.,0.,1.,0.),
            dof_mask=(0.,0.,0.,0.,0.,1.,0.,0.,0.)),E(K.EOS)],device=x.device)
    candidate=dict(authority="UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP",
        compiler_admission=False,canonical_xyz=x+pivot,bind_faces=f,
        bind_view=SimpleNamespace(xyz=x[None]),canonical_skin_matrices=mat,
        mechanics=dict(seq=seq,joint_xyz=pivot,parents=(-1,),hard=torch.ones(1,3,1,dtype=x.dtype)))
    model=SimpleNamespace(cfg=SimpleNamespace(humanoid_body_template_joint_names=("root","missing")))
    policy=GeneratedObservationPosePolicyV1(seed=1,steps=1,max_faces=8,max_steps_per_owner=4,
        max_candidate_slots=8,max_samples=3,bandwidths=(.2,),reference_cycle_limit=.1,rigid_local_offset_limit=.1)
    p=RoleRotationProbeV1(0,2,torch.pi/2)
    posed=generated_role_probe_poses_v1(candidate,(p,),2)
    torch.testing.assert_close(posed[0],torch.tensor([[2.,0.,0.],[2.,1.,0.],[1.,0.,0.]],dtype=x.dtype))
    native=surface_trace_v1(candidate["canonical_xyz"],f,posed,max_samples=3)
    r=measure_generated_flow_candidate_v8(model,candidate,native,(p,),policy=policy,aux_min_probability=None)
    assert r["measurements"]==dict(generated_bootstrap_valid=1,generated_surface_distance_anatomical=0.,
        qualified_part_recall=1.,generated_behavior_distance=0.)
    missing=RoleRotationProbeV1(1,2,.1)
    r=measure_generated_flow_candidate_v8(model,candidate,native,(p,missing),policy=policy,aux_min_probability=None)
    assert r["measurements"]["qualified_part_recall"]==.5
    assert r["measurements"]["generated_behavior_distance"] is None
    assert r["status"]=="GENERATED_ACTION_SUPPORT_HOLD"


def test_oracle_decode_case_is_measurement_only_and_retains_holds(monkeypatch):
    import models.rss_vnext.native_material_training_v1 as n
    from tools.truth_foundry import native_factory_flow_evaluator_v8 as e
    z=SimpleNamespace(surface=SimpleNamespace(cells=torch.zeros(3,3,dtype=torch.long)),
                      articulation=torch.zeros(1,2,4))
    kw=dict(model=object(),state=object(),proposal=object(),z=z,memory=object(),frame=object(),
        native=object(),probes=(),aux_min_probability=None,
        policy=GeneratedObservationPosePolicyV1(seed=1,steps=1,max_faces=8,max_steps_per_owner=4,
            max_candidate_slots=8,max_samples=3,bandwidths=(.2,),reference_cycle_limit=.1,rigid_local_offset_limit=.1))
    calls=[]
    def decode(*a,**k):
        calls.append(a[3]);return {"private_oracle_payload":object()}
    monkeypatch.setattr(n,"_decode_record_bind_mechanics_v1",decode)
    monkeypatch.setattr(e,"measure_generated_flow_candidate_v8",lambda *a,**k:dict(status="MEASURED_NOT_ADMITTED",measurements={}))
    r=e._measure_flow_latent_case_v8(case="NATIVE_D_NATIVE_Z",**kw)
    assert calls==[z] and r["native_structure_teacher_forced"] and r["native_latent_teacher_forced"]
    assert "private_oracle_payload" not in r and not r["compiler_admission"]
    def hold(*a,**k):raise ValueError("MATERIAL_RECORD_BOOTSTRAP_GEOMETRY_HOLD")
    monkeypatch.setattr(n,"_decode_record_bind_mechanics_v1",hold)
    r=e._measure_flow_latent_case_v8(case="NATIVE_D_SAMPLED_Z",**kw)
    assert r["measurements"]["generated_bootstrap_valid"]==0
    assert r["native_structure_teacher_forced"] and not r["native_latent_teacher_forced"]
