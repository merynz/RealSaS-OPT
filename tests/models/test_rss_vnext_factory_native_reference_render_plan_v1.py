import copy
import numpy as np
import pytest
from tools.truth_foundry.native_reference_render_plan_v1 import (
    VIEWS,build_reference_render_plan_v1,verify_reference_render_plan_v1,reference_soup_inputs_v1,
)


def fixture():
    arrays=dict(reference_vertices_source_world=np.arange(27,dtype=np.float64).reshape(9,3),
        faces=np.arange(9,dtype=np.int64).reshape(3,3),
        face_owner_privileged=np.array([0,1,0]),face_material_privileged=np.array([1,0,2]),
        triangle_uv=np.zeros((3,3,2)),triangle_uv_valid=np.ones(3,dtype=bool))
    cameras=[dict(view=v,origin=[0.,0.,10.],right=[1.,0.,0.],up=[0.,1.,0.],
                  forward=[0.,0.,-1.],ortho_width=1.125,ortho_height=2.,clip_start=.1,clip_end=20.)
             for v in VIEWS]
    return dict(arrays=arrays,max_level=[2,0,1],level_reviewed=[True]*3,cameras=cameras,
        resolution=512,source_asset_sha256="a"*64,reference_program_sha256="b"*64,
        appearance_policy_sha256="c"*64,renderer_sha256="d"*64)


def test_reference_render_plan_preserves_face_addresses_and_common_pose():
    kw=fixture(); plan=build_reference_render_plan_v1(**kw)
    assert verify_reference_render_plan_v1(plan,kw["arrays"])==plan
    assert [j["selected_faces"] for j in plan["jobs"]]==[[0,1,2],[0,2],[0]]
    assert len(set(j["base_sha256"] for j in plan["jobs"]))==1
    payload,ids=reference_soup_inputs_v1(plan,kw["arrays"],1)
    assert ids==(0,2)
    np.testing.assert_array_equal(payload["faces"],kw["arrays"]["faces"])
    np.testing.assert_array_equal(payload["face_material_privileged"],kw["arrays"]["face_material_privileged"])
    payload["faces"][0,0]=5
    assert kw["arrays"]["faces"][0,0]==0
    assert not plan["teacher_admission"]


def test_reference_render_plan_drift_and_withheld_slot():
    kw=fixture();kw["max_level"]=[2,-1,1]
    plan=build_reference_render_plan_v1(**kw)
    assert plan["jobs"][1]==dict(level=1,status="WITHHELD_NATIVE_FACE_LEVEL")
    with pytest.raises(ValueError,match="LEVEL_WITHHELD"):
        reference_soup_inputs_v1(plan,kw["arrays"],1)
    bad=copy.deepcopy(plan);bad["base"]["cameras"][0]["origin"][0]+=1
    with pytest.raises(ValueError,match="PLAN_DRIFT"):
        verify_reference_render_plan_v1(bad,kw["arrays"])
    kw["arrays"]["reference_vertices_source_world"][0,0]+=1
    with pytest.raises(ValueError,match="PLAN_DRIFT"):
        verify_reference_render_plan_v1(plan,kw["arrays"])


def test_reference_render_plan_rejects_camera_order_and_aspect():
    kw=fixture();kw["cameras"].reverse()
    with pytest.raises(ValueError,match="CAMERA_ORDER"):
        build_reference_render_plan_v1(**kw)
    kw=fixture();kw["cameras"][0]["ortho_width"]=2.
    with pytest.raises(ValueError,match="CAMERA_FRUSTUM"):
        build_reference_render_plan_v1(**kw)


def test_reference_bounds_keep_known_dressed_slot_and_reject_unknown_core():
    kw=fixture();kw.pop("max_level");kw["membership_bounds"]=[[2,2],[0,0],[1,2]]
    plan=build_reference_render_plan_v1(**kw)
    assert [job["status"] for job in plan["jobs"]]==[
        "RENDER_CANDIDATE","RENDER_CANDIDATE","WITHHELD_NATIVE_FACE_LEVEL"]
    assert plan["base"]["selection"]["level_unknown_counts"]==[0,0,1]
    assert reference_soup_inputs_v1(plan,kw["arrays"],1)[1]==(0,2)
    assert verify_reference_render_plan_v1(plan,kw["arrays"])==plan
    with pytest.raises(ValueError,match="LEVEL_WITHHELD"):
        reference_soup_inputs_v1(plan,kw["arrays"],2)
    bad=copy.deepcopy(plan);bad["base"]["membership_bounds"][2]=[2,2]
    with pytest.raises(ValueError,match="PLAN_DRIFT"):
        verify_reference_render_plan_v1(bad,kw["arrays"])
    with pytest.raises(ValueError,match="MEMBERSHIP_POLICY"):
        build_reference_render_plan_v1(**kw,max_level=[2,0,1])


def test_reference_bounds_do_not_require_unknown_dressed_for_known_core():
    # One uncertain garment-or-equipment row is known not anatomical.
    kw=fixture();kw.pop("max_level");kw["membership_bounds"]=[[2,2],[0,1],[1,1]]
    plan=build_reference_render_plan_v1(**kw)
    assert plan["base"]["selection"]["level_valid"]==[True,False,True]
    assert reference_soup_inputs_v1(plan,kw["arrays"],2)[1]==(0,)
    kw["membership_bounds"][1]=[2,1]
    with pytest.raises(ValueError,match="BOUNDS_DOMAIN"):
        build_reference_render_plan_v1(**kw)


def test_membership_only_plan_is_explicit_and_replayed():
    kw=fixture();kw.pop("max_level");kw["membership_bounds"]=[[2,2],[0,0],[1,2]]
    kw["membership_only"]=True
    plan=build_reference_render_plan_v1(**kw)
    assert plan["base"]["membership_only"] is True
    assert verify_reference_render_plan_v1(plan,kw["arrays"])==plan
    bad=copy.deepcopy(plan);bad["base"].pop("membership_only")
    with pytest.raises(ValueError,match="PLAN_DRIFT"):
        verify_reference_render_plan_v1(bad,kw["arrays"])
    with pytest.raises(ValueError,match="MEMBERSHIP_POLICY"):
        build_reference_render_plan_v1(**fixture(),membership_only=True)


def test_native_reference_plan_pins_selection_to_existing_render_recipe():
    kw=fixture()
    fields=dict(schema="BUSTED.NativeReferenceSelection.v8",
        selection=dict(policy="SOURCE_NATIVE_REFERENCE_V1",state_kind="SOURCE_BIND_REST",
                       source_state_evidence_sha256="e"*64),
        source_asset_sha256=kw["source_asset_sha256"],
        reference_program_sha256=kw["reference_program_sha256"],
        reference_state_sha256="f"*64,anatomical_frame_sha256="1"*64)
    plan=build_reference_render_plan_v1(**kw,native_reference_selection=fields)
    assert plan["base"]["native_reference_selection"]==fields
    assert verify_reference_render_plan_v1(plan,kw["arrays"])==plan
    assert plan["base_sha256"]!=build_reference_render_plan_v1(**kw)["base_sha256"]
    assert not plan["teacher_admission"]
    bad=copy.deepcopy(plan);bad["base"]["native_reference_selection"]["reference_state_sha256"]="2"*64
    with pytest.raises(ValueError,match="PLAN_DRIFT"):
        verify_reference_render_plan_v1(bad,kw["arrays"])
    with pytest.raises(ValueError,match="RENDER_SELECTION_DRIFT"):
        build_reference_render_plan_v1(**kw,native_reference_selection=dict(fields,reference_program_sha256="3"*64))


def test_supplemental_views_preserve_production_abi_and_budget():
    from tools.truth_foundry.native_reference_render_plan_v1 import (
        build_supplemental_render_plan_v8,verify_supplemental_render_plan_v8,
        select_supplemental_views_v8)
    kw=fixture()
    for i in (2,5,8):kw["arrays"]["reference_vertices_source_world"][i,0]+=1
    fields=dict(schema="BUSTED.NativeReferenceSelection.v8",
        selection=dict(policy="SOURCE_NATIVE_REFERENCE_V1",state_kind="SOURCE_BIND_REST",
                       source_state_evidence_sha256="e"*64),
        source_asset_sha256=kw["source_asset_sha256"],reference_program_sha256=kw["reference_program_sha256"],
        reference_state_sha256="f"*64,anatomical_frame_sha256="1"*64)
    plan=build_reference_render_plan_v1(**kw,native_reference_selection=fields)
    arrays=kw["arrays"];original=copy.deepcopy(plan)
    args=dict(plan=plan,arrays=arrays)
    s=build_supplemental_render_plan_v8(**args,head_landmarks=[[0.,0.,0.],[0.,1.,0.]],
        head_review_sha256="2"*64)
    assert len(s["identity"]["cameras"])==33
    assert len(plan["base"]["cameras"])==6 and plan==original
    assert verify_supplemental_render_plan_v8(s,plan,arrays)==s
    no_head=build_supplemental_render_plan_v8(**args)
    assert len(no_head["identity"]["cameras"])==32
    assert no_head["identity"]["head_status"]=="WITHHELD_NO_REVIEWED_HEAD"
    names=[c["view"] for c in s["identity"]["cameras"]]
    hits={n:[0] for n in list(VIEWS)+names}
    hits["random_00"]=[1];hits["random_01"]=[1];hits["random_02"]=[2]
    cost={n:10 for n in names};cost["random_00"]=20
    select=dict(**args,supplemental=s,level=0,visible_face_rows=hits,
        estimated_bytes=cost,max_bytes=150,min_random_area_gain=.001)
    r=select_supplemental_views_v8(**select)
    assert set(r["selected_views"][-2:])=={"random_01","random_02"}
    assert r["estimated_total_bytes"]==150
    assert r["selected_face_area_fraction"]==pytest.approx(1.)
    assert not r["teacher_admission"] and not r["visibility_qualified"]
    with pytest.raises(ValueError,match="FIXED_BUDGET_HOLD"):
        select_supplemental_views_v8(**dict(select,max_bytes=129))
    with pytest.raises(ValueError,match="FACE_ADDRESS"):
        select_supplemental_views_v8(**dict(select,visible_face_rows=dict(hits,random_00=[9])))
    bad=copy.deepcopy(s);bad["identity"]["cameras"][0]["origin"][0]+=1
    with pytest.raises(ValueError,match="PLAN_DRIFT"):
        verify_supplemental_render_plan_v8(bad,plan,arrays)


def test_compact_membership_review_pins_unknown_and_level_evidence_to_f05():
    from models.rss_vnext.factory_reference_layer_bank_v1 import (
        compile_native_membership_ranges_v8,digest_json)
    kw=fixture();kw.pop("max_level")
    faces=kw["arrays"]["faces"].tolist()
    args=dict(faces=faces,source_asset_sha256=kw["source_asset_sha256"],
        ordered_faces_sha256=digest_json(faces),membership_ranges=[
            [0,1,2,2,"e"*64],[1,2,0,1,"f"*64]],
        level_review_sha256=["1"*64,"2"*64,"3"*64])
    candidate=compile_native_membership_ranges_v8(**args)
    assert candidate["membership_bounds"]==[[2,2],[0,1],[0,2]]
    assert not candidate["teacher_admission"]
    kw.update(membership_bounds=candidate["membership_bounds"],membership_only=True,
        level_reviewed=candidate["level_reviewed"],membership_review_candidate=candidate)
    plan=build_reference_render_plan_v1(**kw)
    assert plan["base"]["selection"]["level_valid"]==[True,False,False]
    assert verify_reference_render_plan_v1(plan,kw["arrays"])==plan
    bad=copy.deepcopy(plan)
    bad["base"]["membership_review_candidate"]["membership_ranges"][0][-1]="4"*64
    with pytest.raises(ValueError,match="PLAN_DRIFT"):
        verify_reference_render_plan_v1(bad,kw["arrays"])
    with pytest.raises(ValueError,match="RANGE_OVERLAP"):
        compile_native_membership_ranges_v8(**dict(args,membership_ranges=[
            [0,2,2,2,"e"*64],[1,3,0,0,"f"*64]]))
    with pytest.raises(ValueError,match="SOURCE_DRIFT"):
        compile_native_membership_ranges_v8(**dict(args,ordered_faces_sha256="0"*64))
    with pytest.raises(ValueError,match="MEMBERSHIP_REVIEW_DRIFT"):
        build_reference_render_plan_v1(**dict(kw,membership_bounds=[[2,2]]*3))

def test_neutral_slr_visibility_uses_verified_native_membership_and_same_target():
    from tools.truth_foundry.native_neutral_pose_v8 import measure_neutral_slr_visibility_v8
    from tools.truth_foundry.native_reference_ray_bank_v8 import measure_rectangular_ray_bank_v8
    kw=fixture();kw.pop("max_level");kw["membership_bounds"]=[[2,2],[0,0],[1,2]]
    x=np.array([[-.2,-.2,0],[.2,-.2,0],[0,.2,0]])
    kw["arrays"]["reference_vertices_source_world"]=np.concatenate([x,x+[0,0,2],x-[0,0,1]])
    plan=build_reference_render_plan_v1(**kw);a=kw["arrays"]
    bank=measure_rectangular_ray_bank_v8(a["reference_vertices_source_world"],a["faces"],
        np.arange(3),plan["base"]["cameras"][0],height=512,width=288,
        max_pairs=1000000,max_hits=1000000,tie_epsilon=1e-9)
    ids=bank["face_ids"];alpha=np.ones(len(ids))
    out=measure_neutral_slr_visibility_v8(plan=plan,arrays=a,view_index=0,bank=bank,
        standalone_alpha=alpha,hit_alpha_known=np.ones(len(ids),bool),pixel_valid=np.ones((512,288),bool),
        region_masks={"target":np.array([True,False,False]),"removed":np.array([False,True,False])})
    d=out["comparisons"][0]
    assert d["full_same_target"]["regions"]["target"]["conditional_visible_fraction"]==0
    assert d["retained"]["regions"]["target"]["conditional_visible_fraction"]==1
    assert d["retained"]["regions"]["removed"]["conditional_visible_fraction"] is None
    assert out["comparisons"][1]["status"]=="WITHHELD_NATIVE_FACE_LEVEL"
    assert not out["teacher_admission"] and not out["independent_removal_render_measured"]


def test_square_plan_covers_full_actor_including_removed_attachment():
    from models.rss_vnext.reference_framing_policy_v8 import SQUARE_INPUT_POLICY
    kw=fixture();kw["framing_policy"]=SQUARE_INPUT_POLICY
    kw["arrays"]["reference_vertices_source_world"]=np.arange(27,dtype=np.float64).reshape(9,3)/100
    for c in kw["cameras"]:c["ortho_width"]=c["ortho_height"]=2.
    plan=build_reference_render_plan_v1(**kw)
    assert (plan["base"]["height"],plan["base"]["width"])==(512,512)
    assert verify_reference_render_plan_v1(plan,kw["arrays"])==plan
    # Face 1 is absent from peeled levels but cannot leave full-actor framing.
    kw["arrays"]["reference_vertices_source_world"][3,0]=1.1
    with pytest.raises(ValueError,match="FULL_ACTOR_FRUSTUM_HOLD"):
        build_reference_render_plan_v1(**kw)


def test_f05_explicit_anatomical_camera_round_trip_keeps_source_plan():
    import torch
    from types import SimpleNamespace
    from tools.truth_foundry.native_reference_render_geometry_v1 import build_reference_render_geometry_candidate_v1
    from tools.truth_foundry.native_observation_camera_transport_v1 import transport_observation_cameras_v1
    from models.rss_vnext.material_canonical_frame_v1 import AnatomicalFrameV1
    kw=fixture();a=kw["arrays"];R=np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
    o=np.array([3.,-8.,2.]);scale=2.
    frame=AnatomicalFrameV1(torch.from_numpy(o),torch.from_numpy(R),scale,(0,1,2),"a"*64)
    calls=[]
    geometry=SimpleNamespace(frame=frame,reference_program_sha256=kw["reference_program_sha256"],
        observed_reference_xyz=torch.from_numpy(a["reference_vertices_source_world"]),
        evaluate=lambda w,s:calls.append((w,s)))
    witness=SimpleNamespace(faces=torch.from_numpy(a["faces"]),source_asset_sha256=kw["source_asset_sha256"])
    source_kw={k:v for k,v in kw.items() if k not in ("arrays","source_asset_sha256","reference_program_sha256")}
    args=dict(geometry=geometry,witness=witness,skin=None,source_arrays=a,**source_kw)
    p0,a0=build_reference_render_geometry_candidate_v1(**args)
    ac=transport_observation_cameras_v1(kw["cameras"],o,R,scale)
    p1,a1=build_reference_render_geometry_candidate_v1(**dict(args,cameras=ac,camera_coordinate_space="ANATOMICAL_REFERENCE_V1"))
    assert p0==p1 and verify_reference_render_plan_v1(p1,a1)==p1
    assert len(calls)==2 and np.array_equal(a0["reference_vertices_source_world"],a1["reference_vertices_source_world"])
    with pytest.raises(ValueError,match="OBSERVATION_CAMERA_SPACE_HOLD"):
        build_reference_render_geometry_candidate_v1(**dict(args,camera_coordinate_space="GUESSED"))
