"""Scoped observation/measure candidates never replace F00 or F04."""
import copy
import numpy as np
import pytest
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json,compile_native_membership_ranges_v8
from models.rss_vnext.reference_framing_policy_v8 import SQUARE_INPUT_POLICY
from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceGeometryCandidateV1
from models.rss_vnext.surface_conditioning_measure_v1 import native_bone_surface_pool_v1
from models.rss_vnext.skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
from tools.truth_foundry.native_actor_scope_candidate_v1 import SCHEMA
from tools.truth_foundry.native_fixed_camera_bank_candidate_v1 import build_fixed_camera_bank_candidate_v1
from tools.truth_foundry.native_reference_render_plan_v1 import (
    build_reference_render_plan_v1,verify_reference_render_plan_v1,reference_soup_inputs_v1)
from tools.truth_foundry.native_reference_observation_v8 import (
    native_reference_observation_identity_v8,observation_policy_sha256_v8,GEOMETRIC)


def _case():
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[-20.,0.,0.],[20.,0.,0.],[0.,0.,20.]])
    f=np.array([[0,1,2],[3,4,5]],dtype=np.int64)
    arrays=dict(reference_vertices_source_world=x,faces=f,
        face_owner_privileged=np.arange(2),face_material_privileged=np.arange(2),
        triangle_uv=np.zeros((2,3,2)),triangle_uv_valid=np.ones(2,dtype=bool))
    r=dict(schema=SCHEMA,source_candidate_sha256="a"*64,ordered_faces_sha256=digest_json(f.tolist()),
        atlas_sha256="b"*64,teacher_admission=False,ranges=[
        dict(start=0,end=1,scope="ACTOR",reason="reviewed",evidence_sha256="c"*64),
        dict(start=1,end=2,scope="SCENE",reason="reviewed",evidence_sha256="d"*64)])
    return x,f,arrays,r


def test_scoped_render_plan_keeps_original_addresses_and_blocks_layer_jobs():
    x,f,a,r=_case()
    asset="e"*64;program="f"*64
    m=compile_native_membership_ranges_v8(faces=f.tolist(),source_asset_sha256=asset,
        ordered_faces_sha256=digest_json(f.tolist()),membership_ranges=[
        [0,1,2,2,"1"*64],[1,2,0,0,"2"*64]],level_review_sha256=["3"*64]*3)
    obs=native_reference_observation_identity_v8(arrays=a,source_asset_sha256=asset,dependencies={},
        vertex_color=np.ones((6,4),np.float32),normal_kind=GEOMETRIC,source_address_evidence_sha256=program)
    kw=dict(arrays=a,membership_bounds=m["membership_bounds"],level_reviewed=m["level_reviewed"],
        membership_review_candidate=m,membership_only=True,cameras=build_fixed_camera_bank_candidate_v1(x[:3],np.eye(3))["cameras"],
        resolution=512,source_asset_sha256=asset,reference_program_sha256=program,
        appearance_policy_sha256=observation_policy_sha256_v8(obs),renderer_sha256="4"*64,
        native_reference_selection=dict(schema="BUSTED.NativeReferenceSelection.v8",
            source_asset_sha256=asset,reference_program_sha256=program,reference_state_sha256="5"*64,
            anatomical_frame_sha256="6"*64,selection=dict(policy="SOURCE_NATIVE_REFERENCE_V1",
            state_kind="SOURCE_DECLARED_DEFAULT",source_state_evidence_sha256="7"*64)),
        observation_identity=obs,framing_policy=SQUARE_INPUT_POLICY)
    with pytest.raises(ValueError,match="FULL_ACTOR_FRUSTUM_HOLD"):
        build_reference_render_plan_v1(**kw)
    plan=build_reference_render_plan_v1(**kw,actor_scope_review=r,actor_scope_review_sha256=digest_json(r))
    assert verify_reference_render_plan_v1(plan,a)==plan
    assert plan["base"]["selection"]["selected_counts"]==[2,1,1]
    payload,ids=reference_soup_inputs_v1(plan,a,0)
    assert ids==(0,) and np.array_equal(payload["faces"],f)
    assert all(j["status"]=="WITHHELD_ACTOR_SCOPE_LAYER_REVIEW" for j in plan["jobs"][1:])
    bad=copy.deepcopy(plan);bad["jobs"][0]["selected_faces"]=[0,1]
    with pytest.raises(ValueError,match="PLAN_DRIFT"):
        verify_reference_render_plan_v1(bad,a)
    r["ranges"][1]["scope"]="UNKNOWN"
    with pytest.raises(ValueError,match="UNKNOWN_HOLD"):
        build_reference_render_plan_v1(**kw,actor_scope_review=r,actor_scope_review_sha256=digest_json(r))


def test_scoped_quadrature_keeps_joint_and_vertex_rows():
    x,f,_,_=_case();v=torch.tensor(x,dtype=torch.float32);tri=torch.tensor(f)
    w=NativeFaceGeometryCandidateV1(v,tri,torch.arange(2),torch.arange(2),
        torch.full((2,3),1/3),"a"*64,"b"*64)
    skin=torch.tensor([[1.,0.]]*3+[[0.,1.]]*3)
    p=native_bone_surface_pool_v1(witness=w,vertex_features=v,vertex_weights=skin,
        geometry_candidate=True,diagnostic_face_ids=torch.tensor([0]))
    assert p["mass"].tolist()==[.5,0.] and p["supported"].tolist()==[True,False]
    mass=tessa_vertex_surface_mass_v1(v[None],tri[:1])[0]
    assert mass[3:].tolist()==[0.,0.,0.] and mass.sum().item()==pytest.approx(1.)
    with pytest.raises(ValueError,match="DIAGNOSTIC_FACE_DOMAIN"):
        native_bone_surface_pool_v1(witness=w,vertex_features=v,vertex_weights=skin,
            geometry_candidate=True,diagnostic_face_ids=torch.tensor([0,0]))


def test_reviewed_l1_candidate_preserves_scene_exclusion_and_l2_hold():
    from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
    x,f,a,r=_case()
    # Add an actor equipment triangle independently indexed from host.
    x=np.concatenate([x[:3],x[:3]+[0.,0.,.3],x[3:]])
    f=np.arange(9,dtype=np.int64).reshape(3,3)
    a=dict(reference_vertices_source_world=x,faces=f,
        face_owner_privileged=np.arange(3),face_material_privileged=np.arange(3),
        triangle_uv=np.zeros((3,3,2)),triangle_uv_valid=np.ones(3,dtype=bool))
    r["ordered_faces_sha256"]=digest_json(f.tolist())
    r["ranges"][0]["end"]=2;r["ranges"][1].update(start=2,end=3)
    asset="e"*64;program="f"*64
    def membership(bounds):
        return compile_native_membership_ranges_v8(faces=f.tolist(),source_asset_sha256=asset,
            ordered_faces_sha256=digest_json(f.tolist()),membership_ranges=[
                [j,j+1,*b,"1"*64] for j,b in enumerate(bounds)],level_review_sha256=["3"*64,None,None])
    m=membership([[1,2],[0,0],[0,2]])
    obs=native_reference_observation_identity_v8(arrays=a,source_asset_sha256=asset,dependencies={},
        vertex_color=np.ones((9,4),np.float32),normal_kind=GEOMETRIC,source_address_evidence_sha256=program)
    kw=dict(arrays=a,membership_bounds=m["membership_bounds"],level_reviewed=m["level_reviewed"],
        membership_review_candidate=m,membership_only=True,
        cameras=build_fixed_camera_bank_candidate_v1(x[:6],np.eye(3))["cameras"],
        resolution=512,source_asset_sha256=asset,reference_program_sha256=program,
        appearance_policy_sha256=observation_policy_sha256_v8(obs),renderer_sha256="4"*64,
        native_reference_selection=dict(schema="BUSTED.NativeReferenceSelection.v8",
            source_asset_sha256=asset,reference_program_sha256=program,reference_state_sha256="5"*64,
            anatomical_frame_sha256="6"*64,selection=dict(policy="SOURCE_NATIVE_REFERENCE_V1",
            state_kind="SOURCE_DECLARED_DEFAULT",source_state_evidence_sha256="7"*64)),
        observation_identity=obs,framing_policy=SQUARE_INPUT_POLICY,
        actor_scope_review=r,actor_scope_review_sha256=digest_json(r))
    review=dict(schema="BUSTED.NativeActorL1SelectionReviewCandidate.v1",source_asset_sha256=asset,
        reference_program_sha256=program,membership_candidate_sha256=m["candidate_sha256"],
        actor_scope_review_sha256=digest_json(r),level=1,
        retained_face_ids_sha256=array_digest_v1(np.array([0],np.int64)),
        excluded_face_ids_sha256=array_digest_v1(np.array([1],np.int64)),
        visual_evidence_sha256="8"*64,geometric_reveal_binding_sha256="9"*64,
        reason="reviewed separate equipment",teacher_admission=False)
    def build(k,rv):
        return build_reference_render_plan_v1(**k,actor_scope_layer_review=rv,
            actor_scope_layer_review_sha256=digest_json(rv))
    plan=build(kw,review)
    assert verify_reference_render_plan_v1(plan,a)==plan
    assert reference_soup_inputs_v1(plan,a,0)[1]==(0,1)
    assert reference_soup_inputs_v1(plan,a,1)[1]==(0,)
    assert plan["jobs"][2]["status"]=="WITHHELD_ACTOR_SCOPE_LAYER_REVIEW"
    assert not plan["teacher_admission"]
    # Unknown scene membership does not block known actor L1.
    assert plan["base"]["selection"]["level_unknown_counts"][1]==1
    bad=dict(review,level=2)
    with pytest.raises(ValueError,match="L1_REVIEW_PIN"):build(kw,bad)
    bad=dict(review,retained_face_ids_sha256="0"*64)
    with pytest.raises(ValueError,match="L1_ADDRESS_DRIFT"):build(kw,bad)
    mm=membership([[1,2],[0,2],[0,2]])
    with pytest.raises(ValueError,match="L1_UNRESOLVED"):
        build(dict(kw,membership_bounds=mm["membership_bounds"],membership_review_candidate=mm),
              dict(review,membership_candidate_sha256=mm["candidate_sha256"]))
