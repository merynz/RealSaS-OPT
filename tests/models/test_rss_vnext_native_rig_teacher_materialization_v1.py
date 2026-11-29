"""Native rig address and codec scaffold regression, no real source admission."""
import numpy as np
import pytest
import torch
from tools.truth_foundry.native_rig_teacher_materialization_v1 import measure_native_rig_v1
from models.rss_vnext import RSSvNextConfig,RSSvNextUnifiedCharacterModel,RSSvNextPatchEncoderForTests
from models.rss_vnext.premesh_axis_training_v1 import build_native_axis_codec_scaffold_v1
from dataclasses import replace


def fixture():
    # Deliberately noncausal node row order and different skin palette order.
    # Native helper 20 is not removed despite zero direct skin support.
    nodes=np.array([30,10,20,99])
    parents=np.array([20,99,10,-1])
    local=np.tile(np.eye(4),(4,1,1))
    local[0,0,3]=.1;local[1,1,3]=.2;local[2,0,3]=.4
    world=local.copy()
    world[1]=world[3]@local[1];world[2]=world[1]@local[2];world[0]=world[2]@local[0]
    decisions=[dict(node=int(k),parent=int(p),state="RETAIN",role_candidate=None)
        for k,p in zip(nodes[:3],parents[:3])]
    return dict(node_ids=nodes,parent_ids=parents,local=local,world=world,
        source_to_canonical=np.eye(4),palette_nodes=np.array([30,10,20]),
        joint_decisions=decisions,anchor_decisions=[dict(role="root",node=10,ancestry_evidence_pass=True)],
        role_names=("root",),role_parents=(-1,))


def test_native_rig_addresses_and_scaffold_preserve_all_joints():
    args=fixture()
    a,r=measure_native_rig_v1(**args)
    assert a["native_node_ids"].tolist()==[10,20,30]
    assert a["parent_joint_index"].tolist()==[-1,0,1]
    assert a["palette_order_to_joint_index"].tolist()==[2,0,1]
    assert r["root_count"]==1 and r["anchor_ancestry_holds"]==[]
    assert r["skipped_nonpalette_ancestry"]=={"10":[99]}
    assert not r["axis_program_admitted"] and not a["joint_role_teacher_mask"].any()
    cfg=replace(RSSvNextConfig.tiny_for_test(),hybrid_scoped_fields_v3=True,
        constructed_total_views=0,component_signed_field_enabled=False,
        skin_decoder_mode="POINT_QUERY_CROSS_ATTENTION")
    model=RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim))
    surf=dict(native_palette_nodes=np.array([30,10,20]),
        native_skin_palette_order=np.array([[.2,.8,0],[.6,.4,0]],np.float32))
    seq,w,meta=build_native_axis_codec_scaffold_v1(model=model,rig_arrays=a,surface_arrays=surf)
    assert torch.allclose(w[0],torch.tensor([[.8,0,.2],[.4,0,.6]]))
    assert meta["joint_count"]==3 and meta["skin_codes_are_unqualified_placeholders"]
    assert not meta["axis_ce_admitted"]
    # Outlying helper must block conversion, not be clipped or deleted.
    a["joint_xyz"][1,0]=1.1
    with pytest.raises(ValueError,match="COORDINATE_RANGE_HOLD"):
        build_native_axis_codec_scaffold_v1(model=model,rig_arrays=a,surface_arrays=surf)


def test_native_affine_transform_retained_and_outside_coordinate_marked():
    args=fixture()
    args["local"][2,0,0]=2.
    args["local"][2,0,3]=1.1
    args["world"][2]=args["world"][1]@args["local"][2]
    args["world"][0]=args["world"][2]@args["local"][0]
    a,r=measure_native_rig_v1(**args)
    assert r["nonuniform_affine_nodes"]==[20,30]
    assert r["outside_coordinate_domain"]==[20,30]
    assert np.array_equal(a["joint_world_gltf"][1],args["world"][2])
    assert np.all(a["joint_coord_indices_candidate"][1:]==-1)
    assert not r["teacher_admission"]


def test_extended_coordinate_candidate_preserves_helper_and_quantization_resolution():
    from dataclasses import asdict
    from models.rss_vnext.inference_checkpoint_v1 import _load_config
    cfg=replace(RSSvNextConfig.tiny_for_test(),hybrid_scoped_fields_v3=True,
        constructed_total_views=0,component_signed_field_enabled=False,
        skin_decoder_mode="POINT_QUERY_CROSS_ATTENTION")
    policy="EXTENDED_5_4_320_CANDIDATE_V1"
    with pytest.raises(ValueError,match="AXIS_COORDINATE_POLICY"):
        replace(cfg,hybrid_scoped_fields_v3=False,axis_coordinate_policy=policy).validate()
    old=asdict(cfg);old.pop("axis_coordinate_policy")
    assert _load_config(old).axis_coordinate_policy=="UNIT_256_V1"
    extended=replace(cfg,axis_coordinate_policy=policy)
    model=RSSvNextUnifiedCharacterModel(extended,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim))
    ac=model.axis.config
    assert (ac.coord_min,ac.coord_max,ac.coord_bins)==(-1.25,1.25,320)
    assert (ac.coord_max-ac.coord_min)/(ac.coord_bins-1)<=2/255
    assert model.anchor_face_correspondence.coord_bins==320
    assert model.open_pin_vertex.coord_bins==320
    a,r=measure_native_rig_v1(**fixture())
    a["joint_xyz"][1,0]=1.1
    surf=dict(native_palette_nodes=np.array([30,10,20]),
        native_skin_palette_order=np.array([[.2,.8,0],[.6,.4,0]],np.float32))
    seq,w,meta=build_native_axis_codec_scaffold_v1(model=model,rig_arrays=a,surface_arrays=surf)
    from models.axis.rig_program_model_v6 import RigTokenKindV6
    q=seq.coord_indices[0,seq.kind_ids[0]==int(RigTokenKindV6.JOINT)].float()
    restored=ac.coord_min+q/(ac.coord_bins-1)*(ac.coord_max-ac.coord_min)
    assert restored[1,0]>1
    assert torch.max(torch.abs(restored-torch.from_numpy(a["joint_xyz"])))<=(ac.coord_max-ac.coord_min)/(2*(ac.coord_bins-1))+1e-6
    assert meta["joint_count"]==3 and not meta["axis_ce_admitted"]
    assert _load_config(asdict(extended)).axis_config().coord_bins==320
    a["joint_xyz"][1,0]=1.3
    with pytest.raises(ValueError,match="COORDINATE_RANGE_HOLD"):
        build_native_axis_codec_scaffold_v1(model=model,rig_arrays=a,surface_arrays=surf)


def test_nonuniform_bind_world_does_not_imply_nonrigid_pose_motion():
    from tools.truth_foundry.native_rigid_bind_pose_review_v1 import compare_rigid_bind_replay_v1
    x=np.array([[.1,.2,0.],[.3,.4,0.]])
    W=np.diag([2.,1.,1.,1.])[None]
    R=np.array([[0.,-1,0,0],[1.,0,0,.2],[0,0,1,0],[0,0,0,1.]])
    P=(R@W)[None]
    gt=(x@R[:3,:3].T+R[:3,3])[None]
    out=compare_rigid_bind_replay_v1(source_xyz=x,rest_xyz=x,
        weights=np.ones((2,1)),joint_indices=np.zeros((2,1),np.int64),
        inverse_bind=np.linalg.inv(W),bind_world=W,posed_world=P,expected_posed=gt)
    assert all(a.max()<1e-12 for a in out.values())
    # Equal-weight distinct inverse-bind points have the same common rest,
    # but rotating only one joint introduces a measurable LBS residual.
    W=np.tile(np.eye(4),(2,1,1));ib=W.copy()
    ib[0,0,3]=.1;ib[1,0,3]=-.1
    P=W[None].copy();P[0,0]=R
    exact=.5*((x+np.array([.1,0,0]))@R[:3,:3].T+R[:3,3]+x-np.array([.1,0,0]))
    out=compare_rigid_bind_replay_v1(source_xyz=x,rest_xyz=x,
        weights=np.full((2,2),.5),joint_indices=np.tile([0,1],(2,1)),
        inverse_bind=ib,bind_world=W,posed_world=P,expected_posed=exact[None])
    assert out["native_replay_abs_error"].max()<1e-12
    assert out["relative_singular_deviation"].max()<1e-12
    assert out["per_influence_rigid_error"].max()<1e-12
    assert out["bind_point_deviation"].max()>.09
    assert out["common_rigid_error"].max()>.06
    assert np.allclose(out["common_rigid_error"],out["common_affine_error"])
