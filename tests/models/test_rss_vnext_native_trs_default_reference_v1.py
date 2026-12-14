import copy
import numpy as np
import pytest
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.material_canonical_frame_v1 import CanonicalProfileV1,SCALE_EDGES
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from tools.truth_foundry.native_trs_supervision_candidate_v1 import bind_native_trs_default_reference_candidate_v1


def test_default_reference_owner_preserves_native_graph_with_missing_head():
    p=CanonicalProfileV1.provisional_a()
    # Role positions are independent of the source affine action axes.
    # Nonzero root translation and a non-identity anatomical frame.
    # Reframing must rotate the ROOT translation as well as its rotation.
    theta=.47
    frame_r=np.array([[np.cos(theta),0,np.sin(theta)],[0,1.,0],
                      [-np.sin(theta),0,np.cos(theta)]])
    x=(p.xyz.numpy()*2)@frame_r.T+np.array([.2,.3,.4])
    j=len(x);w=np.tile(np.eye(4),(3,j,1,1));w[:,:,:3,3]=x
    # Parent-local anisotropic scale, followed by a non-axis-aligned
    # child rotation, produces world shear. Retain the original graph.
    ang=.31;R=np.array([[np.cos(ang),-np.sin(ang),0],
                         [np.sin(ang),np.cos(ang),0],[0,0,1.]])
    A=np.diag([1.2,.9,1.1])
    w[:,0,:3,:3]=A
    w[:,1:,:3,:3]=A@R
    w[1,12,:3,3]+=[.04,.02,.01]
    w[2,12,:3,3]+=[-.03,.01,.02]
    ib=np.linalg.inv(w[0]);ib[:,3]=[0,0,0,1]
    v=np.array([[.1,.2,.3],[.5,.2,.3],[.1,.7,.3]])
    col=np.array([0,12,4],np.int64)
    # Select the palette axis first; separated NumPy advanced indices
    # otherwise move the vertex axis ahead of the state axis.
    actions=(w@ib)[:,col]
    y=np.einsum("snij,nj->sni",actions[:,:,:3,:3],v)+actions[:,:,:3,3]
    assert y.shape==(3,3,3)
    a=dict(default_world_raw=w[0].copy(),parent_ids=np.array(p.parents,np.int64),
        palette_node_ids=np.arange(j,dtype=np.int64),inverse_bind=ib,
        bind_vertices=v,faces=np.array([[0,1,2]],np.int64),
        native_vertex_rows=np.arange(3,dtype=np.int64),native_face_ids=np.array([0],np.int64),
        primitive_owner=np.array([0],np.int64),indptr=np.arange(4,dtype=np.int64),
        columns=col,weights=np.ones(3,np.float64),support=np.ones(3,bool),
        material_ids=np.array([0],np.int64),
        triangle_uv_gltf=np.array([[[0.,0.],[1.,0.],[0.,1.]]],np.float32),
        triangle_uv_valid=np.ones(1,bool))
    i=dict(schema="BUSTED.NativeSourceSceneCandidate.v8",source_asset_sha256="a"*64,
        arrays={k:array_digest_v1(v) for k,v in a.items()},dependencies={},
        primitive_records=[dict(skin=0,vertex_start=0,vertex_count=3,attributes={})])
    raw=dict(identity=i,arrays=a,candidate_sha256=digest_json(i),teacher_admission=False)
    evaluator="b"*64
    state=dict(source_candidate_sha256=raw["candidate_sha256"],
        default_world_sha256=array_digest_v1(w[0]),default_xyz_sha256=array_digest_v1(y[0]),
        independent_evaluator_sha256=evaluator)
    roles=list(range(j));roles[4]=None
    review=dict(schema="BUSTED.NativeTRSDefaultReferenceReviewCandidate.v1",
        source_candidate_sha256=raw["candidate_sha256"],
        reference_selection=dict(policy="SOURCE_NATIVE_REFERENCE_V1",
            state_kind="SOURCE_DECLARED_DEFAULT",source_state_evidence_sha256=digest_json(state)),
        role_nodes=roles,role_evidence_sha256=["c"*64 if n is not None else None for n in roles],
        scale_edge_valid=[True]*len(SCALE_EDGES),scale_edge_evidence_sha256=["d"*64]*len(SCALE_EDGES),
        visual_evidence_sha256="e"*64,calibration_only_review=None)
    def run(review,pin=None):
        return bind_native_trs_default_reference_candidate_v1(raw,source_worlds=w,
            independent_xyz=y,state_ids=("default","clip:0","clip:1"),independent_evaluator_sha256=evaluator,
            review=review,expected_review_sha256=pin or digest_json(review))
    out=run(review);b=out["binder"];z=b["arrays"]
    assert out["frame_evidence"]["axis_role_nodes"][4] is None
    assert len(z["node_ids"])==j and 4 in z["node_ids"]
    assert b["identity"]["frame_scale"]==pytest.approx(2.)
    np.testing.assert_allclose(b["identity"]["frame_rotation"],frame_r,atol=1e-12)
    np.testing.assert_allclose(z["reference_xyz"],(y[0]-x[0])@frame_r/2.,atol=1e-12)
    # The selected anatomical chart has a nonzero, rotated root translation;
    # never apply the world rotation only to root orientation.
    root=np.flatnonzero(z["parents"]==-1)
    assert len(root)==1
    np.testing.assert_allclose(z["translation"][0,root[0]],frame_r.T@x[0]/2.,atol=1e-12)

    assert b["identity"]["sampled_replay_within_existing_reference_tolerance"]
    assert b["identity"]["frame_review_sha256"]==digest_json(out["frame_evidence"])
    assert not out["teacher_admission"] and not b["identity"]["reference_frame_qualified"]
    np.testing.assert_array_equal(z["faces"],a["faces"])
    np.testing.assert_array_equal(z["weights"],a["weights"])
    # An authored reference is selected by its exact state ID. Keep the
    # original F00 default and all motion rows in their original order.
    from tools.truth_foundry.native_trs_supervision_candidate_v1 import bind_native_trs_supervision_candidate_v1
    from tools.truth_foundry.native_trs_record_v1 import read_native_trs_record_v1
    kw=dict(source_worlds=w,independent_xyz=y,state_ids=("default","clip:0","clip:1"),
        frame_origin=b["identity"]["frame_origin"],frame_rotation=b["identity"]["frame_rotation"],
        frame_scale=b["identity"]["frame_scale"],frame_review_sha256="a"*64,
        independent_evaluator_sha256=evaluator,reference_state_id="clip:0")
    with pytest.raises(ValueError,match="REFERENCE_STATE_ADDRESS_HOLD"):
        bind_native_trs_supervision_candidate_v1(raw,**kw)
    selected=bind_native_trs_supervision_candidate_v1(raw,**kw,
        reference_state_evidence_sha256="f"*64)
    si=selected["identity"];sa=selected["arrays"]
    assert si["schema"]=="BUSTED.NativeTRSSupervisionCandidate.v2"
    assert si["state_ids"]==["default","clip:0","clip:1"] and si["reference_state_index"]==1
    np.testing.assert_array_equal(sa["reference_xyz"],sa["posed_xyz"][1])
    assert not np.array_equal(sa["reference_xyz"],sa["posed_xyz"][0])
    assert si["sampled_replay_within_existing_reference_tolerance"]
    np.testing.assert_array_equal(sa["faces"],z["faces"])
    np.testing.assert_array_equal(sa["weights"],z["weights"])
    rec=read_native_trs_record_v1(si,sa,expected_candidate_sha256=selected["candidate_sha256"])
    assert rec.reference_state_id=="clip:0" and rec.reference_state_index==1
    assert rec.motion_state_ids==("clip:1",)
    np.testing.assert_array_equal(rec.authored_targets(("clip:1",))["posed_xyz"].numpy(),sa["posed_xyz"][2:3])
    target=rec.reference_targets()
    for k in ("translation","rotation6d","logscale"):
        np.testing.assert_array_equal(target["reference_pose"][k].numpy(),sa[k][1])
    np.testing.assert_array_equal(target["reference_xyz"].numpy(),sa["posed_xyz"][1])
    for invalid in ("default","clip:0"):
        with pytest.raises(ValueError,match="AUTHORED_STATE_ADDRESS"):
            rec.authored_targets((invalid,))
    for field,value in (("reference_state_index",0),("reference_state_id","default"),
                        ("reference_state_evidence_sha256","bad")):
        changed={**si,field:value}
        with pytest.raises(ValueError,match="REFERENCE_STATE_ADDRESS"):
            read_native_trs_record_v1(changed,sa,expected_candidate_sha256=digest_json(changed))
    wrong=copy.deepcopy(si);wrong["schema"]="BUSTED.NativeTRSSupervisionCandidate.v1"
    with pytest.raises(ValueError,match="REFERENCE_STATE_ADDRESS"):
        read_native_trs_record_v1(wrong,sa,expected_candidate_sha256=digest_json(wrong))
    legacy=read_native_trs_record_v1(b["identity"],z,expected_candidate_sha256=b["candidate_sha256"])
    assert legacy.reference_state_id=="default" and legacy.motion_state_ids==("clip:0","clip:1")
    np.testing.assert_array_equal(legacy.authored_targets(("clip:0",))["posed_xyz"].numpy(),z["posed_xyz"][1:2])
    # Exact selected-state -> existing F05 plan, including source-world
    # camera transport, withheld membership levels and original UVs.
    from tools.truth_foundry.native_reference_render_geometry_v1 import build_native_trs_reference_render_geometry_candidate_v1
    from tools.truth_foundry.native_reference_render_plan_v1 import VIEWS,verify_reference_render_plan_v1
    from models.rss_vnext.reference_framing_policy_v8 import SQUARE_INPUT_POLICY
    from models.rss_vnext.factory_reference_layer_bank_v1 import compile_native_membership_ranges_v8
    m=compile_native_membership_ranges_v8(faces=a["faces"].tolist(),source_asset_sha256=i["source_asset_sha256"],
        ordered_faces_sha256=digest_json(a["faces"].tolist()),membership_ranges=[],
        level_review_sha256=["b"*64,None,None])
    cams=[]
    for name,angle in zip(VIEWS,(0.,.7,1.57,3.14,4.71,5.6)):
        r=np.array([np.cos(angle),0.,np.sin(angle)]);u=np.array([0.,1.,0.]);back=np.cross(r,u)
        cams.append(dict(view=name,origin=(10*back).tolist(),right=r.tolist(),up=u.tolist(),
            forward=(-back).tolist(),ortho_width=8.,ortho_height=8.,clip_start=.1,clip_end=20.))
    render_args=dict(raw_candidate=raw,record=legacy,binder_identity=b["identity"],
        frame_evidence=out["frame_evidence"],independent_reference_world=w[0],
        independent_reference_xyz=y[0],independent_evaluator_sha256=evaluator,
        cameras=cams,resolution=512,membership_review_candidate=m,
        renderer_sha256="a"*64,framing_policy=SQUARE_INPUT_POLICY)
    rendered=build_native_trs_reference_render_geometry_candidate_v1(**render_args)
    verify_reference_render_plan_v1(rendered["plan"],rendered["arrays"])
    np.testing.assert_array_equal(rendered["arrays"]["reference_vertices_source_world"],y[0])
    np.testing.assert_array_equal(rendered["arrays"]["triangle_uv"],a["triangle_uv_gltf"])
    assert [x["status"] for x in rendered["plan"]["jobs"]]==[
        "RENDER_CANDIDATE","WITHHELD_NATIVE_FACE_LEVEL","WITHHELD_NATIVE_FACE_LEVEL"]
    assert not rendered["teacher_admission"]
    for ca,cs in zip(cams,rendered["plan"]["base"]["cameras"]):
        qa=(z["reference_xyz"]-np.asarray(ca["origin"]))@np.asarray(ca["right"])/ca["ortho_width"]
        qs=(y[0]-np.asarray(cs["origin"]))@np.asarray(cs["right"])/cs["ortho_width"]
        np.testing.assert_allclose(qa,qs,atol=1e-12)
    with pytest.raises(ValueError,match="EXACT_SOURCE_STATE_HOLD"):
        build_native_trs_reference_render_geometry_candidate_v1(**{**render_args,
            "independent_reference_xyz":y[0]+1e-12})
    state=dict(out["frame_evidence"]["source_state"],selected_source_state_id="clip:0",
        selected_source_state_index=1,selected_world_sha256=array_digest_v1(w[1]),
        selected_xyz_sha256=array_digest_v1(y[1]),teacher_admission=False)
    fe=dict(out["frame_evidence"],schema="BUSTED.NativeTRSAuthoredFrameCandidateDiagnostic.v1",
        source_state=state)
    sel=bind_native_trs_supervision_candidate_v1(raw,**{**kw,"frame_review_sha256":digest_json(fe)},
        reference_state_evidence_sha256=digest_json(state))
    rec2=read_native_trs_record_v1(sel["identity"],sel["arrays"],expected_candidate_sha256=sel["candidate_sha256"])
    arg2={**render_args,"record":rec2,"binder_identity":sel["identity"],"frame_evidence":fe,
        "independent_reference_world":w[1],"independent_reference_xyz":y[1]}
    r2=build_native_trs_reference_render_geometry_candidate_v1(**arg2)
    np.testing.assert_array_equal(r2["arrays"]["reference_vertices_source_world"],y[1])
    assert r2["plan"]["base"]["native_reference_selection"]["selection"]["state_kind"]=="SOURCE_DERIVED_REVIEWED_REFERENCE"
    with pytest.raises(ValueError,match="EXACT_SOURCE_STATE_HOLD"):
        build_native_trs_reference_render_geometry_candidate_v1(**{**arg2,
            "independent_reference_world":w[0],"independent_reference_xyz":y[0]})
    bad=copy.deepcopy(review);bad["role_nodes"][4]=3
    with pytest.raises(ValueError,match="REFERENCE_REVIEW_PIN_HOLD"):
        run(bad,digest_json(review))
    bad["role_evidence_sha256"][4]="f"*64
    with pytest.raises(ValueError,match="ROLE_MAPPING_DOMAIN"):
        run(bad)
    bad=copy.deepcopy(review);bad["scale_edge_valid"]=[False]*len(SCALE_EDGES)
    bad["scale_edge_evidence_sha256"]=[None]*len(SCALE_EDGES)
    with pytest.raises(ValueError,match="SCALE_SUPPORT_HOLD"):
        run(bad)
