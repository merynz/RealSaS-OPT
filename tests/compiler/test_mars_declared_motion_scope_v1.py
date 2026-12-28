"""Data-free opt-in declaration court. No source actor IDs, product rights or admission."""
from dataclasses import replace
from copy import deepcopy
import numpy as np
import pytest
from compiler.realsas_compiler_core.canonical_rig_ir_v2 import (
    CanonicalRigIRV2,CanonicalDeformJointIRV2,CanonicalJointFrameIRV2,CanonicalRigControlIRV2,
    canonical_rig_lineage_hash_v2,_hash_deform_structure,_hash_control_program)
from compiler.realsas_compiler_core.canonical_mechanics_ir_v1 import CanonicalMechanicsIRV1,canonical_mechanics_lineage_hash_v1
from compiler.realsas_compiler_core.control_motion_ir_v1 import (
    ControlMotionClipProposalIRV1,ControlMotionTrackProposalIRV1,ControlMotionKeyProposalIRV1,
    qualify_control_motion_v1,seal_control_motion_proposal_v1)
from compiler.realsas_compiler_core.source_motion_to_controls_v1 import retarget_source_motion_to_canonical_controls_v1
from compiler.realsas_compiler_core.mars_declared_motion_scope_v1 import (
    SCHEMA,POLICY,declared_motion_scope_digest_v1,evaluate_mars_declared_motion_scope_v1)
from compiler.realsas_compiler_core.types import QualificationError
from compiler.realsas_compiler_core.hashing import content_sha256

I=((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))
ROOT,BASE,TIP="ROOT","AUX_BASE","AUX_TIP"
C=("C0","C1","C2")
P=((0.,0.,0.),(0.,1.,0.),(0.,2.,0.))
J=(ROOT,BASE,TIP)
def _parents(narrow=False):
    h="a"*64
    rig=CanonicalRigIRV2(joints=tuple(CanonicalDeformJointIRV2(j,P[i],None if i==0 else J[i-1],j)for i,j in enumerate(J)),
        local_frames=tuple(CanonicalJointFrameIRV2(j,I,("RZ",)if narrow and i==2 else ("TX","TY","TZ","RX","RY","RZ"))for i,j in enumerate(J)),
        controls=tuple(CanonicalRigControlIRV2(c,"ROOT"if i==0 else "FK",(J[i],),None if i==0 else C[i-1],P[i],c)for i,c in enumerate(C)),
        chains=(),constraints=(),attachment_anchors=(),deform_root_joint_ids=(ROOT,),
        mesh_lineage_hash=h,feature_evidence_binding_hash=h,proposal_evidence_hash=h,
        rig_program_qualification_hash=h,deform_structure_hash="",control_program_hash="",rig_lineage_hash="",
        metadata={"authority":"DATA_FREE_TEST_ONLY"})
    rig=replace(rig,deform_structure_hash=_hash_deform_structure(rig));rig=replace(rig,control_program_hash=_hash_control_program(rig));rig=replace(rig,rig_lineage_hash=canonical_rig_lineage_hash_v2(rig))
    mech=CanonicalMechanicsIRV1(mesh_lineage_hash=h,rig_lineage_hash=rig.rig_lineage_hash,deform_structure_hash=rig.deform_structure_hash,
        control_program_hash=rig.control_program_hash,skin_lineage_hash=h,constraint_schedule=(),executable_operator_ids=(),
        rest_pose_hash=h,qualification_hash=h,mechanics_lineage_hash="",metadata={"authority":"DATA_FREE_TEST_ONLY"})
    mech=replace(mech,mechanics_lineage_hash=canonical_mechanics_lineage_hash_v1(mech))
    return rig,mech

def _proposal(rig,mech,tracks=C,loop=False,terminal_scale=(1.,1.,1.),end=1.):
    trs=[]
    for c in tracks:
        t=(.3,0.,0.)if c=="C2"else (0.,0.,0.)
        trs.append(ControlMotionTrackProposalIRV1("T:"+c,c,(
            ControlMotionKeyProposalIRV1(0.,(0.,0.,0.),(1.,0.,0.,0.),(1.,1.,1.)),
            ControlMotionKeyProposalIRV1(end,t,(1.,0.,0.,0.),terminal_scale))))
    return seal_control_motion_proposal_v1(ControlMotionClipProposalIRV1("CLIP","Clip","EXPLICIT_ACTION",1.,loop,tuple(trs),rig.rig_lineage_hash,rig.control_program_hash,mech.mechanics_lineage_hash))

def _scope(rig,mech,proposal,required=C,rest=(),aux_kind="DECLARED_EXACT_CONTROLLER_ACTIONS",aux=(BASE,TIP),binding=None):
    v={"schema":SCHEMA,"policy":POLICY,"intent_id":"EXPLICIT_REQUESTED_ACTION_SCOPE","rig_lineage_hash":rig.rig_lineage_hash,
        "control_program_hash":rig.control_program_hash,"mechanics_lineage_hash":mech.mechanics_lineage_hash,
        "proposal_lineage_hash":proposal.proposal_lineage_hash,"required_track_control_ids":list(required),
        "rest_local_control_ids":list(rest),"auxiliary_scope":{"kind":aux_kind,
            "required_actions":[{"canonical_joint_id":j,"canonical_control_id":C[J.index(j)]}for j in aux],
            "source_binding_sha256":None if binding is None else content_sha256(binding)},"scope_sha256":""}
    v["scope_sha256"]=declared_motion_scope_digest_v1(v);return v

def _evaluate(r,m,p,s,**kwargs):return evaluate_mars_declared_motion_scope_v1(rig=r,mechanics=m,proposal=p,scope=s,**kwargs)
def test_existing_motion_full_scope_and_partial_intent():
    r,m=_parents();p=_proposal(r,m);s=_scope(r,m,p);o=_evaluate(r,m,p,s)
    assert o["status"]=="PASS_MEASURED_DECLARED_SCOPE_NOT_MOTION_FIDELITY"
    assert o["requested_auxiliary_actions"]=={BASE:"C1",TIP:"C2"} and len(o["sampled_states"])==3
    assert o["receipt_sha256"]==content_sha256({k:v for k,v in o.items()if k!="receipt_sha256"})
    assert all(o[k] is False for k in ("all_actor_auxiliaries_inferred_or_covered","source_legal_dof_certified",
        "contact_or_release_certified","retarget_fidelity_certified","product_admission"))
    partial=_proposal(r,m,tracks=("C0","C1"))
    assert qualify_control_motion_v1(partial,rig=r,mechanics=m).qualification_report["status"]=="PASS_CONTROL_MOTION_VALIDATED"
    with pytest.raises(QualificationError,match="TRACK_ACCOUNTING"):
        _evaluate(r,m,partial,_scope(r,m,partial))
    with pytest.raises(QualificationError,match="AUX_ACTION_TRACK_REQUIRED"):
        _evaluate(r,m,partial,_scope(r,m,partial,required=("C0","C1"),rest=("C2",)))
    # Legitimate partial request explicitly declares local rest on unrequested tip.
    o=_evaluate(r,m,partial,_scope(r,m,partial,required=("C0","C1"),rest=("C2",),aux=(BASE,)))
    assert o["rest_local_control_count"]==1 and o["requested_auxiliary_actions"]=={BASE:"C1"}
    assert o["product_admission"] is False

def test_dof_chart_before_stronger_behavior_claim():
    r,m=_parents(narrow=True);p=_proposal(r,m)
    assert qualify_control_motion_v1(p,rig=r,mechanics=m).qualification_report["status"]=="PASS_CONTROL_MOTION_VALIDATED"
    with pytest.raises(QualificationError,match="MEASURED_DOF_HOLD"):
        _evaluate(r,m,p,_scope(r,m,p))

def test_scope_seals_are_not_rebind_authority_and_unsupported_actions_hold():
    r,m=_parents();p=_proposal(r,m);s=_scope(r,m,p)
    bad=deepcopy(s);bad["required_track_control_ids"]=["C0"]
    with pytest.raises(QualificationError,match="REQUEST_DIGEST"):_evaluate(r,m,p,bad)
    bad["scope_sha256"]=declared_motion_scope_digest_v1(bad)
    with pytest.raises(QualificationError,match="CONTROL_SCOPE_NOT_PARTITION"):_evaluate(r,m,p,bad)
    with pytest.raises(QualificationError,match="TRACK_INTERVAL_INCOMPLETE"):
        q=_proposal(r,m,end=.5);_evaluate(r,m,q,_scope(r,m,q))
    with pytest.raises(QualificationError,match="NONUNIT_SCALE_UNSUPPORTED"):
        q=_proposal(r,m,terminal_scale=(1.,2.,1.));_evaluate(r,m,q,_scope(r,m,q))
    bad=deepcopy(s);bad["auxiliary_scope"]["required_actions"][0]["canonical_control_id"]="C0"
    bad["scope_sha256"]=declared_motion_scope_digest_v1(bad)
    with pytest.raises(QualificationError,match="AUX_ACTION_NOT_EXACT_FK"):_evaluate(r,m,p,bad)

def test_loop_left_limit_is_sampled_and_no_continuous_time_claim():
    r,m=_parents();p=_proposal(r,m,loop=True);q=_evaluate(r,m,p,_scope(r,m,p))
    assert float(np.nextafter(1.,0.)) in [x["time_seconds"]for x in q["sampled_states"]]
    assert q["continuous_time_certified"]is False

def test_actual_existing_source_auxiliary_gate_and_exact_track_binding():
    r,m=_parents();src={"source_skeleton":[{"source_joint_id":j,"parent_source_joint_id":None if i==0 else J[i-1],"rest_position":list(P[i])}for i,j in enumerate(J)],
      "tracks":[{"source_joint_id":j,"keyframes":[{"time_seconds":t,"local_rotation_quat_xyzw":[0.,0.,0.,1.],
      "local_translation_xyz":[0.,0.,0.],"local_scale_xyz":[1.,1.,1.]}for t in (0.,1.)]}for j in J],
      "metadata":{"source_body_scale":2.}}
    b={"target_joint_to_source":dict(zip(J,J)),"target_joint_to_control":dict(zip(J,C)),"object_rotation":np.eye(3).tolist(),"target_body_scale":2.,
       "part_bindings":{"schema":"BUSTED.HumanoidAuxiliaryCausalPartBinding.v1",
           "authority":"PREDICTED_CATEGORY_ON_CAUSAL_PART_NOT_SOURCE_OR_PHYSICS",
           "body_joint_count":1,"body_joint_indices":[0],"source_semantic_authority":False,
           "attachment_qualified":False,"physics_qualified":False,
           "part_proposals":[{"part_id":7,"predicted_category":"wing","auxiliary_joint_indices":[1,2],
           "state":"LEARNED_TYPED_AUXILIARY_PART_PROPOSAL"}]},"required_categories":["wing"]}
    p=retarget_source_motion_to_canonical_controls_v1(src,rig=r,mechanics=m,target_joint_to_source=b["target_joint_to_source"],
        target_joint_to_control=b["target_joint_to_control"],object_rotation=b["object_rotation"],target_body_scale=b["target_body_scale"],
        clip_id="SOURCE",display_name="SOURCE",intent="PRIVATE_SYNTHETIC_TEST",loop=False)
    s=_scope(r,m,p,aux_kind="EXPLICIT_SOURCE_AUXILIARY_RETARGET",binding=b)
    o=_evaluate(r,m,p,s,source_payload=src,source_auxiliary_binding=b)
    assert o["source_auxiliary_coverage"]["mapped_auxiliary_joint_count"]==2
    # Changing a source address with a newly sealed request is not proof the existing retarget clip came from it.
    drift=deepcopy(b);drift["target_joint_to_source"][BASE]=TIP
    bad=_scope(r,m,p,aux_kind="EXPLICIT_SOURCE_AUXILIARY_RETARGET",binding=drift)
    with pytest.raises(QualificationError,match="AUX_SOURCE_CLIP_PROVENANCE"):
        _evaluate(r,m,p,bad,source_payload=src,source_auxiliary_binding=drift)
    partial_scope=_scope(r,m,p,aux_kind="EXPLICIT_SOURCE_AUXILIARY_RETARGET",aux=(BASE,),binding=b)
    with pytest.raises(QualificationError,match="AUX_SOURCE_SCOPE_DIFFERS"):
        _evaluate(r,m,p,partial_scope,source_payload=src,source_auxiliary_binding=b)

def test_required_track_must_enter_existing_execution_graph():
    r,m=_parents()
    # Syntactically valid control that targets nothing, with no constraint/descendant.
    r=replace(r,controls=r.controls+(CanonicalRigControlIRV2("UNUSED","IK_POLE",(),None,(0.,0.,0.),"UNUSED"),))
    r=replace(r,control_program_hash=_hash_control_program(r));r=replace(r,rig_lineage_hash=canonical_rig_lineage_hash_v2(r))
    m=replace(m,rig_lineage_hash=r.rig_lineage_hash,control_program_hash=r.control_program_hash)
    m=replace(m,mechanics_lineage_hash=canonical_mechanics_lineage_hash_v1(m))
    p=_proposal(r,m,tracks=(*C,"UNUSED"))
    assert qualify_control_motion_v1(p,rig=r,mechanics=m).qualification_report["status"]=="PASS_CONTROL_MOTION_VALIDATED"
    with pytest.raises(QualificationError,match="UNCONSUMED_CONTROL_TRACK"):
        _evaluate(r,m,p,_scope(r,m,p,required=(*C,"UNUSED")))

# Existing solver constraint cases; fixtures here are data-free and independent
# of private actor source patterns and existing test internals.
def _constraint_case(controls,constraints,chains=()):
    r,m=_parents()
    r=replace(r,controls=controls,constraints=constraints,chains=chains)
    r=replace(r,control_program_hash=_hash_control_program(r));r=replace(r,rig_lineage_hash=canonical_rig_lineage_hash_v2(r))
    m=replace(m,rig_lineage_hash=r.rig_lineage_hash,control_program_hash=r.control_program_hash,
        constraint_schedule=tuple(c.canonical_constraint_id for c in constraints),executable_operator_ids=tuple(c.operator_id for c in constraints))
    m=replace(m,mechanics_lineage_hash=canonical_mechanics_lineage_hash_v1(m))
    return r,m

def _constraint_prop(r,m,translations):
    trs=tuple(ControlMotionTrackProposalIRV1("T"+c,c,(ControlMotionKeyProposalIRV1(0.),
        ControlMotionKeyProposalIRV1(1.,translation=t)))for c,t in translations.items())
    return seal_control_motion_proposal_v1(ControlMotionClipProposalIRV1("CONSTRAINT","Constraint","EXPLICIT_NUMERIC_SCOPE",1.,False,trs,r.rig_lineage_hash,r.control_program_hash,m.mechanics_lineage_hash))

def _constraint_scope(r,m,p):
    return _scope(r,m,p,required=tuple(t.canonical_control_id for t in p.tracks),aux_kind="NONE_REQUESTED_NO_EXISTENCE_CLAIM",aux=())

def _ik_case(weight=1.,pole_weight=1.,chain=J):
    from compiler.realsas_compiler_core.canonical_rig_ir_v2 import CanonicalRigChainIRV2,CanonicalRigConstraintIRV2
    target=("C_IK","C_POLE")
    controls=(CanonicalRigControlIRV2(target[0],"IK_EFFECTOR",(chain[-1],),None,P[J.index(chain[-1])],"IK"),
        CanonicalRigControlIRV2(target[1],"IK_POLE",(),None,(1.,1.,0.),"POLE"))
    chains=(CanonicalRigChainIRV2("K",chain,"GENERIC_KINEMATIC_CHAIN","PK"),)
    constraints=(CanonicalRigConstraintIRV2("Q","IK",target,(chain[-1],),"K",{"p0":weight,"p1":pole_weight,"p2":1.},"PQ"),)
    return _constraint_case(controls,constraints,chains)

def test_measured_reachable_ik_and_unreachable_constraints():
    r,m=_ik_case()
    p=_constraint_prop(r,m,{"C_IK":(1.,-.5,0.),"C_POLE":(-1.,0.,1.)})
    q=_evaluate(r,m,p,_constraint_scope(r,m,p))
    assert q["status"]=="PASS_MEASURED_DECLARED_SCOPE_NOT_MOTION_FIDELITY"
    assert q["max_constraint_residual"]<=2e-5 and q["physical_limits_certified"] is False
    p=_constraint_prop(r,m,{"C_IK":(10.,0.,0.),"C_POLE":(-1.,0.,1.)})
    with pytest.raises(QualificationError,match="CONSTRAINT_RESIDUAL_HOLD"):
        _evaluate(r,m,p,_constraint_scope(r,m,p))

def _input(c):
    return CanonicalRigControlIRV2(c,"IK_EFFECTOR",(),None,(0.,0.,0.),c)
def _op(k,name,c,weight):
    from compiler.realsas_compiler_core.canonical_rig_ir_v2 import CanonicalRigConstraintIRV2
    return CanonicalRigConstraintIRV2(k,name,(c,),(ROOT,),None,{"p0":weight},k)

def test_overwritten_copy_and_undefined_aim_fail():
    # COPY ignores declared p0 and is an active direct write in existing solver.
    r,m=_constraint_case((_input("A"),_input("B")),(_op("Q1","COPY_TRANSFORM","A",0.),_op("Q2","COPY_TRANSFORM","B",1.)))
    p=_constraint_prop(r,m,{"A":(1.,0.,0.),"B":(0.,0.,0.)})
    with pytest.raises(QualificationError,match="CONSTRAINT_RESIDUAL_HOLD"):
        _evaluate(r,m,p,_constraint_scope(r,m,p))
    r,m=_constraint_case((_input("A"),),(_op("Q1","AIM","A",1.),))
    p=_constraint_prop(r,m,{"A":(1.,0.,0.)})
    with pytest.raises(QualificationError,match="OPERATOR_POSTCONDITION_HOLD"):
        _evaluate(r,m,p,_constraint_scope(r,m,p))

def test_inactive_follow_and_disabled_or_two_node_ik_pole_do_not_account_for_required_track():
    r,m=_constraint_case((_input("A"),),(_op("Q1","FOLLOW","A",0.),))
    p=_constraint_prop(r,m,{"A":(1.,0.,0.)})
    with pytest.raises(QualificationError,match="UNCONSUMED_CONTROL_TRACK"):
        _evaluate(r,m,p,_constraint_scope(r,m,p))
    for kw in (dict(pole_weight=0.),dict(chain=(ROOT,BASE))):
        r,m=_ik_case(**kw)
        p=_constraint_prop(r,m,{"C_IK":(0.,0.,0.),"C_POLE":(0.,0.,0.)})
        with pytest.raises(QualificationError,match="UNCONSUMED_CONTROL_TRACK"):
            _evaluate(r,m,p,_constraint_scope(r,m,p))
        # Explicitly local-rest on inactive optional pole is legitimate.
        p=_constraint_prop(r,m,{"C_IK":(0.,0.,0.)})
        s=_scope(r,m,p,required=("C_IK",),rest=("C_POLE",),aux_kind="NONE_REQUESTED_NO_EXISTENCE_CLAIM",aux=())
        assert _evaluate(r,m,p,s)["status"]=="PASS_MEASURED_DECLARED_SCOPE_NOT_MOTION_FIDELITY"
    # A constant tracked action on a genuinely active input is permitted.
    r,m=_constraint_case((_input("A"),),(_op("Q1","FOLLOW","A",1.),))
    p=_constraint_prop(r,m,{"A":(0.,0.,0.)})
    assert _evaluate(r,m,p,_constraint_scope(r,m,p))["status"]=="PASS_MEASURED_DECLARED_SCOPE_NOT_MOTION_FIDELITY"
