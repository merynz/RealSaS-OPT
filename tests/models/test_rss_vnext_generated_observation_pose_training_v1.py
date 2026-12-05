import pytest
import torch
from dataclasses import replace
from models.rss_vnext.material_observation_pose_v1 import (
    GeneratedObservationPosePolicyV1,generated_observation_surface_terms_v1,
    _indexed_observation_pose_v1)
from models.rss_vnext.material_record_pose_v1 import MaterialCanonicalPoseBridgeV1
from models.rss_vnext.material_bind_relation_v1 import MaterialBindRelationV1
from models.axis.rig_program_model_v6 import AXISSequenceV6,RigProgramEventV6,RigTokenKindV6 as K


def test_generated_pose_loss_uses_independent_native_and_student_topology():
    torch.manual_seed(83)
    source=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    source_faces=torch.tensor([[0,1,2]])
    # Student has FOUR raw vertices, TWO faces, TWO joints. No shared ordinal
    # relation to the three source rows is used by the objective.
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[.5,.5,0.],[0.,1.,0.]])
    f=torch.tensor([[0,1,2],[0,2,3]])
    joints=torch.tensor([[0.,0.,0.],[.5,.5,0.]])
    bind=MaterialBindRelationV1(x,joints,torch.eye(3).repeat(2,1,1))
    skin=torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
    seq=AXISSequenceV6.from_events([RigProgramEventV6(K.BOS),
        RigProgramEventV6(K.JOINT,coord_indices=(128,128,128)),
        RigProgramEventV6(K.JOINT,pointer_a=0,coord_indices=(128,180,128)),
        RigProgramEventV6(K.EOS)],device=torch.device("cpu"))
    bridge=MaterialCanonicalPoseBridgeV1(16,2)
    pred=_indexed_observation_pose_v1(bridge,bind,torch.randn(1,2,16),
        torch.randn(1,4,16),(-1,0),skin,f,seq)
    kw=dict(native_reference=source,native_posed=source+torch.tensor([.4,-.2,.3]),
        native_faces=source_faces,generated_reference=x,generated_posed=pred.xyz,
        generated_faces=f,max_samples=64,bandwidths=(.1,.5,1.),chunk=8)
    terms=generated_observation_surface_terms_v1(**kw)
    assert terms["observation_surface_trace"]>0 and terms["observation_posed_surface"]>0
    # Permutation of independent native addresses and student addresses
    # preserves complete quadrature. No nearest-neighbor label transport.
    sp=torch.tensor([2,0,1]);gp=torch.tensor([3,1,0,2])
    permuted=generated_observation_surface_terms_v1(**dict(kw,
        native_reference=source[sp],native_posed=kw["native_posed"][sp],
        native_faces=sp.argsort()[source_faces],generated_reference=x[gp],
        generated_posed=pred.xyz[gp],generated_faces=gp.argsort()[f]))
    for k in terms:
        torch.testing.assert_close(terms[k],permuted[k],rtol=1e-7,atol=1e-10)
    sum(terms.values()).backward()
    for p in (bridge.read.in_proj_weight,bridge.pose[-1].weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0
    with pytest.raises(ValueError,match="FROZEN_REFERENCE_REQUIRED"):
        generated_observation_surface_terms_v1(**dict(kw,generated_reference=x.clone().requires_grad_()))


def test_generated_observation_policy_has_no_native_count_or_external_outcome():
    p=GeneratedObservationPosePolicyV1(3,4,64,16,64,128,(.1,.5),.01,.01)
    fields=p.binding_fields()
    assert fields["max_candidate_slots"]==64
    assert fields["bandwidths"]==[.1,.5]
    for invalid in (replace(p,max_samples=8193),replace(p,bandwidths=(0.,)),
                    replace(p,steps=0),replace(p,reference_cycle_limit=float("nan"))):
        with pytest.raises(ValueError,match="POLICY"):
            invalid.binding_fields()
