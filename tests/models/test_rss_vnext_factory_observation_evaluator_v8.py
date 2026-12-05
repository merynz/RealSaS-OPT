from types import SimpleNamespace
import pytest
import torch
from models.axis.rig_program_model_v6 import AXISSequenceV6,RigProgramEventV6 as E,RigTokenKindV6 as K
from models.rss_vnext.material_record_pose_v1 import MaterialCanonicalPoseBridgeV1
from models.rss_vnext.material_bind_relation_v1 import MaterialBindRelationV1
from models.rss_vnext.material_observation_pose_v1 import GeneratedObservationPosePolicyV1,predict_v8_observation_pose_v1
from tools.truth_foundry.native_factory_observation_evaluator_v8 import (
    _pose_pivots,measure_reviewed_role_pivot_rmse_v8,measure_generated_observation_candidate_v8,
    reviewed_observation_role_pivot_fields_v8)


def test_role_pivots_compare_by_role_not_native_order_and_missing_holds():
    roles=torch.tensor([0,1,2])
    p=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,2.,0.]],dtype=torch.double)
    kw=dict(source_roles=roles,source_pivots=p,generated_roles=roles[[2,0,1]],
        generated_pivots=p[[2,0,1]],selected_roles=(0,1,2))
    out=measure_reviewed_role_pivot_rmse_v8(**kw)
    assert out["rmse_anatomical"]==0. and out["role_coverage"]==1.
    kw["generated_pivots"]=kw["generated_pivots"]+1.
    assert measure_reviewed_role_pivot_rmse_v8(**kw)["rmse_anatomical"]==pytest.approx(3**.5)
    kw["generated_roles"]=torch.tensor([2,0,0])
    out=measure_reviewed_role_pivot_rmse_v8(**kw)
    assert out["rmse_anatomical"] is None and out["role_coverage"]==1/3
    assert [r["status"] for r in out["role_rows"]]==["AMBIGUOUS","MISSING","MEASURED"]


def test_actual_pose_bridge_generated_replay_and_source_role_review():
    torch.manual_seed(13)
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=torch.tensor([[0,1,2]])
    j=torch.tensor([[0.,0.,0.]])
    b=MaterialBindRelationV1(x,j,torch.eye(3)[None])
    seq=AXISSequenceV6.from_events([E(K.BOS),E(K.JOINT,pointer_b=0),E(K.EOS)],device=x.device)
    bridge=MaterialCanonicalPoseBridgeV1(16,2).eval()
    model=SimpleNamespace(cfg=SimpleNamespace(material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"),
        tessa=SimpleNamespace(material_domain=SimpleNamespace(record_pose_bridge=bridge)))
    candidate=dict(authority="UNQUALIFIED_CANONICAL_RECORD_BIND_MECHANICS_BOOTSTRAP",compiler_admission=False,
        bind_relation=b,bind_faces=f,canonical_xyz=x,condition_memory=torch.randn(1,4,16),
        mechanics=dict(seq=seq,parents=(-1,),hard=torch.ones(1,3,1),emitted_articulation=torch.randn(1,1,16)))
    policy=GeneratedObservationPosePolicyV1(seed=1,steps=1,max_faces=8,max_steps_per_owner=4,
        max_candidate_slots=8,max_samples=3,bandwidths=(.2,),reference_cycle_limit=.1,rigid_local_offset_limit=.1)
    with torch.no_grad():
        pred=predict_v8_observation_pose_v1(model,candidate,condition_memory=candidate["condition_memory"])
        p=_pose_pivots(j,pred.matrices)
        r=measure_generated_observation_candidate_v8(model,candidate,native_reference=x,
            native_posed=pred.xyz,native_faces=f,source_roles=torch.tensor([0]),source_posed_pivots=p,
            selected_roles=(0,),policy=policy)
    assert r["measurements"]==dict(generated_observation_replay_valid=1,
        observation_surface_distance_anatomical=0.,observation_role_pivot_rmse_anatomical=0.)
    fields=dict(schema="RSSvNext.NativeObservationPoseTeacher.v3",dataset_manifest_sha256="a"*64,
        source_qualification_key="fixture")
    review=reviewed_observation_role_pivot_fields_v8(native_fields=fields,sequence=seq,
        role_names=("root","missing"),selected_roles=(0,),source_posed_pivots=p,evidence_sha256="b"*64)
    assert review["selected_roles"]==[0]
    with pytest.raises(ValueError,match="SOURCE_ROLE_SUPPORT_HOLD"):
        reviewed_observation_role_pivot_fields_v8(native_fields=fields,sequence=seq,
            role_names=("root","missing"),selected_roles=(1,),source_posed_pivots=p,evidence_sha256="b"*64)
