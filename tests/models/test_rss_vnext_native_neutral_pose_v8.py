import numpy as np
import pytest
from tools.truth_foundry.native_neutral_pose_v8 import measure_native_neutral_pose_v8 as measure, measure_neutral_ray_region_support_v8 as ray

def fixture():
    x=np.zeros((19,3));m=np.zeros(19,bool)
    x[[0,2,4,6,7,8,13,14,15]]=[[0,0,0],[0,1,0],[0,2,0],[-1,1,0],[-2,1,0],[-2,0,0],[-.2,0,0],[-.2,-1,0],[-.2,-2,0]]
    m[[0,2,4,6,7,8,13,14,15]]=True
    return x,m,np.array([0.,1.,0.])

def test_angles_and_unknown():
    a=measure(*fixture());assert a['chord_angle_to_source_up_deg']['torso']==0
    assert a['chord_bend_deg']['elbow_l']==90 and a['chord_bend_deg']['knee_l']==0
    assert a['chord_bend_deg']['elbow_r'] is None and not a['foot_orientation_measured']

def test_similarity_and_independent_up():
    x,m,u=fixture();r=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
    a=measure(x,m,u);b=measure(3*x@r.T+4,m,r@u)
    assert a['chord_bend_deg']==b['chord_bend_deg']
    assert a['chord_angle_to_source_up_deg']==b['chord_angle_to_source_up_deg']
    assert measure(x@r.T,m,u)['chord_angle_to_source_up_deg']['torso']==90

def test_degenerate_and_invalid():
    x,m,u=fixture();x[7]=x[6];assert measure(x,m,u)['chord_bend_deg']['elbow_l'] is None
    with pytest.raises(ValueError,match='DOMAIN'):measure(x,m,u*2)

def test_ray_unknown_retained_and_not_double_counted():
    b=dict(height=1,width=4,indptr=np.array([0,2,4,5,5]),face_ids=np.array([0,0,1,0,0]))
    o=np.array([[0,1,-1,-1]]);m=np.array([True,False])
    a=ray(b,o,m);assert a['opportunity_pixels']==3 and a['opaque_region_owner_pixels']==1
    assert a['unknown_opportunity_pixels']==1 and a['opaque_other_owner_pixels']==1
    assert a['conservative_opaque_support_fraction']==1/3
    assert ray(b,o,np.array([False,False]))['conservative_opaque_support_fraction'] is None
    with pytest.raises(ValueError,match='OWNER_DRIFT'):ray(b,np.array([[0,0,-1,-1]]),m)


def test_surface_hit_union_uses_native_area_and_keeps_unknown_regions():
    from tools.truth_foundry.native_neutral_pose_v8 import measure_neutral_surface_hit_support_v8 as support
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[2,0,0],[0,2,0]],float)
    f=np.array([[0,1,2],[0,3,4],[0,0,0]])
    owners=np.array([[[0,0,-1]],[[1,0,1]]])
    masks={"arm":np.array([False,True,False]),"unknown":np.array([False,False,False]),
        "degenerate":np.array([False,False,True])}
    a=support(v,f,[0,1,2],owners,masks)
    assert a["regions"]["full_selected"]["front_face_area_hit_fraction"]==pytest.approx(.2)
    assert a["regions"]["full_selected"]["bank_face_area_hit_fraction"]==1
    assert a["regions"]["arm"]["front_face_area_hit_fraction"]==0
    assert a["regions"]["arm"]["bank_face_area_hit_fraction"]==1
    assert a["regions"]["unknown"]["bank_face_area_hit_fraction"] is None
    assert a["regions"]["degenerate"]["bank_face_area_hit_fraction"] is None
    assert not a["physical_surface_visibility_measured"] and not a["teacher_admission"]
    with pytest.raises(ValueError,match="OWNER_DRIFT"):support(v,f,[0],owners,masks)
    with pytest.raises(ValueError,match="REGION_DOMAIN"):support(v,f,[0,1,2],owners,{"arm":np.array([0,1,0])})

def test_native_neutral_posture_screen_separates_failure_unknown_and_candidate():
    from tools.truth_foundry.native_neutral_pose_v8 import evaluate_native_neutral_posture_v8,SCHEMA
    limits=dict(torso_max_deg=20,elbow_max_deg=45,knee_max_deg=45)
    row=dict(schema=SCHEMA,chord_angle_to_source_up_deg={"torso":4.},
             chord_bend_deg=dict(elbow_l=7.,elbow_r=8.,knee_l=21.,knee_r=20.))
    result=evaluate_native_neutral_posture_v8(row,limits)
    assert result["status"]=="POSTURE_CANDIDATE_PASS"
    assert not result["full_neutral_eligibility"] and not result["teacher_admission"]
    row["chord_bend_deg"]["elbow_l"]=None
    assert evaluate_native_neutral_posture_v8(row,limits)["status"]=="POSTURE_UNKNOWN"
    row["chord_angle_to_source_up_deg"]["torso"]=107.
    assert evaluate_native_neutral_posture_v8(row,limits)["status"]=="POSTURE_HOLD"

def test_alpha_visibility_unknown_and_same_region_opportunity():
    from tools.truth_foundry.native_neutral_pose_v8 import measure_neutral_alpha_region_support_v8 as m
    b=dict(height=1,width=5,indptr=np.array([0,2,4,6,8,8]),face_ids=np.array([0,1,0,1,1,1,0,1]),depth=np.array([1,2,1,2,1,2,1,1.]),depth_tie=np.zeros((1,5),bool),parallel_uncertain=np.array([[False,False,False,False,True]]))
    a=np.array([.5,1,1,1,.5,.5,.1,.9]);k=np.ones(8,bool);k[2]=False
    args=dict(standalone_alpha=a,hit_alpha_known=k,pixel_valid=np.ones((1,5),bool),
              region_masks={'target':np.array([False,True]),'all':np.array([True,True]),'empty':np.array([False,False])})
    r=m(b,**args);t=r['regions']['target']
    assert t['known_opportunity_alpha']==pytest.approx(1.75)
    assert t['known_visible_alpha']==pytest.approx(1.25)
    assert t['conditional_visible_fraction']==pytest.approx(1.25/1.75)
    assert t['unknown_possible_pixels']==3
    assert t['conservative_visible_fraction_bounds']==pytest.approx([1.25/4.75,4.25/4.75])
    assert r['regions']['all']['conditional_visible_fraction']==1
    assert r['regions']['empty']['conservative_visible_fraction_bounds'] is None
    assert not r['source_transmittance_qualified'] and not r['teacher_admission']
    u=m(b,**dict(args,pixel_valid=np.zeros((1,5),bool)))['regions']['target']
    assert u['conditional_visible_fraction'] is None and u['conservative_visible_fraction_bounds']==[0,1]
    b['depth'][0]=3
    with pytest.raises(ValueError,match='DEPTH_ORDER'):m(b,**args)
    b['depth'][0]=1;a[0]=2
    with pytest.raises(ValueError,match='DOMAIN'):m(b,**args)
