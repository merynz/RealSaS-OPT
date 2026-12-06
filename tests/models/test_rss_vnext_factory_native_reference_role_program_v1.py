import numpy as np
import pytest
import torch
from models.rss_vnext.material_canonical_frame_v1 import CanonicalProfileV1,SCALE_EDGES
from tools.truth_foundry.native_reference_role_program_v1 import compile_reviewed_reference_pose_v1


def fixture():
    p=CanonicalProfileV1.provisional_a()
    world=np.repeat(np.eye(4)[None],20,axis=0)
    world[:19,:3,3]=p.xyz.numpy()
    world[7,:3,3]=world[6,:3,3]+[-.25,0,0]
    world[8,:3,3]=world[7,:3,3]+[-.2,0,0]
    world[19,:3,3]=world[2,:3,3]+[0,0,.4]
    parents=[*p.parents,2]
    local=world.copy()
    for i,parent in enumerate(parents):
        if parent>=0: local[i]=np.linalg.inv(world[parent])@world[i]
    edges=[dict(mode="UNKNOWN",evidence=None) for _ in range(18)]
    for i in (7,8):
        edges[i-1]=dict(mode="AIM",evidence="reviewed test swing",twist_rad=0.,max_angle_rad=2.)
    return dict(scene=dict(node_ids=list(range(20)),parent_ids=parents,source_local=local,
        independent_default_world=world,palette_node_ids=list(range(20)),source_asset_sha256="a"*64),
        role_nodes=list(range(19)),role_evidence=["test mapping"]*19,
        scale_edge_valid=[True]*len(SCALE_EDGES),body_edges=edges,
        auxiliary_decisions=[dict(mode="PRESERVE_LOCAL",node=19,host=2,evidence="test host")])


def test_reviewed_role_recipe_profile_and_aux_local_preservation():
    kw=fixture();out=compile_reviewed_reference_pose_v1(**kw)
    assert out["role_position_valid"].sum()==19
    assert out["role_direction_valid"].sum()==2
    assert torch.max(out["role_direction_residual"])<1e-10
    np.testing.assert_array_equal(out["replay"]["local"][19],kw["scene"]["source_local"][19])
    assert out["scene_program_inputs"]["profile_sha256"]==CanonicalProfileV1.provisional_a().sha256()
    assert not out["teacher_admission"]
    kw["role_evidence"][0]="different review"
    assert compile_reviewed_reference_pose_v1(**kw)["replay"]["program_sha256"]!=out["replay"]["program_sha256"]


def test_reviewed_role_recipe_rejects_wrong_ancestry_and_aux_host():
    kw=fixture();kw["role_nodes"][7],kw["role_nodes"][11]=kw["role_nodes"][11],kw["role_nodes"][7]
    with pytest.raises(ValueError,match="MAPPING_ANCESTRY"):
        compile_reviewed_reference_pose_v1(**kw)
    kw=fixture();kw["auxiliary_decisions"][0]["host"]=8
    with pytest.raises(ValueError,match="AUX_REFERENCE_HOST"):
        compile_reviewed_reference_pose_v1(**kw)
    kw=fixture();kw["auxiliary_decisions"][0]["node"]=7
    with pytest.raises(ValueError,match="AUX_REFERENCE_HOST"):
        compile_reviewed_reference_pose_v1(**kw)


def test_reviewed_role_recipe_unknown_direction_not_negative():
    kw=fixture();kw["role_nodes"][8]=None;kw["role_evidence"][8]=None
    kw["body_edges"][7]=dict(mode="UNKNOWN",evidence=None)
    out=compile_reviewed_reference_pose_v1(**kw)
    assert not out["role_position_valid"][8]
    assert not out["role_direction_valid"][7]
    assert out["role_direction_valid"].sum()==1


def test_scale_path_review_distinguishes_native_rigid_chord_and_reference_chord():
    kw=fixture()
    out=compile_reviewed_reference_pose_v1(**kw)
    by={x["edge_id"]:x for x in out["scale_path_diagnostics"]}
    assert not by[0]["conditional_rigid_chord"] # pelvis -> lumbar -> chest
    assert by[2]["conditional_rigid_chord"] # hip siblings in same parent frame
    assert by[3]["conditional_rigid_chord"] # shoulder to elbow
    kw["scale_edge_review"]=[dict(edge_id=i,mode=(
        "CONDITIONAL_RIGID_CHORD" if d["conditional_rigid_chord"] else "REVIEWED_REFERENCE_CHORD"),
        evidence_sha256="b"*64) for i,d in by.items()]
    checked=compile_reviewed_reference_pose_v1(**kw)
    assert checked["frame"].sha256()==out["frame"].sha256()
    assert checked["replay"]["program_sha256"]!=out["replay"]["program_sha256"]
    assert all(abs(d["reference_chord_delta_anatomical"])<1e-6 for d in checked["scale_path_diagnostics"]
               if d["review"]["mode"]=="CONDITIONAL_RIGID_CHORD")
    kw["scale_edge_review"][0]["mode"]="CONDITIONAL_RIGID_CHORD"
    with pytest.raises(ValueError,match="SCALE_EDGE_RIGID_PATH_HOLD"):
        compile_reviewed_reference_pose_v1(**kw)
    kw["scale_edge_review"].pop(0)
    with pytest.raises(ValueError,match="SCALE_EDGE_REVIEW_COVERAGE"):
        compile_reviewed_reference_pose_v1(**kw)


def test_shared_role_aim_is_one_reviewed_rotation_not_sequential_twist():
    kw=fixture()
    p=CanonicalProfileV1.provisional_a()
    # Pelvis has three children. Use two noncollinear compatible directions;
    # no individual twist decision is present.
    kw["body_edges"]=[dict(mode="UNKNOWN",evidence=None) for _ in range(18)]
    for i in (13,16):
        kw["body_edges"][i-1]=dict(mode="AIM_GROUP",evidence="shared hip review",max_angle_rad=2.)
    out=compile_reviewed_reference_pose_v1(**kw)
    assert out["role_direction_valid"].sum()==2
    assert len(out["scene_program_inputs"]["edits"])==1
    assert out["scene_program_inputs"]["edits"][0]["kind"]=="aim_group"
    assert out["role_direction_residual"].max()<1e-10
    kw["body_edges"][15]=dict(mode="AIM",evidence="individual twist",twist_rad=0.,max_angle_rad=2.)
    with pytest.raises(ValueError,match="SHARED_AIM_MODE_HOLD"):
        compile_reviewed_reference_pose_v1(**kw)


def test_detached_calibration_landmark_preserved_without_axis_role_or_fk_claim():
    from tools.truth_foundry.native_reference_role_program_v1 import derive_reviewed_axis_role_subset_v8
    kw=fixture();scene=kw["scene"];scene["parent_ids"][8]=-1
    scene["source_local"][8]=scene["independent_default_world"][8]
    with pytest.raises(ValueError,match="MAPPING_ANCESTRY"):
        compile_reviewed_reference_pose_v1(**kw)
    kw["calibration_only_review"]=[dict(role_id=8,node=8,reason="NATIVE_ANCESTRY_CONFLICT",evidence_sha256="b"*64)]
    subset=derive_reviewed_axis_role_subset_v8(scene,kw["role_nodes"],kw["calibration_only_review"])
    assert subset["axis_role_nodes"][8] is None
    assert 8 in subset["anatomical_body_path"]
    with pytest.raises(ValueError,match="CALIBRATION_CHORD_REVIEW_REQUIRED"):
        compile_reviewed_reference_pose_v1(**kw)
    kw["scale_edge_valid"][4]=False
    with pytest.raises(ValueError,match="CALIBRATION_DIRECTION_HOLD"):
        compile_reviewed_reference_pose_v1(**kw)
    kw["body_edges"][7]=dict(mode="UNKNOWN",evidence=None)
    out=compile_reviewed_reference_pose_v1(**kw)
    assert out["role_position_valid"][8] and not out["role_direction_valid"][7]
    assert out["review"]["axis_role_nodes"][8] is None
    assert out["review"]["reference_scope"]=="PARTIAL_FK_REFERENCE_NOT_FULL_A_POSE"
    np.testing.assert_array_equal(out["replay"]["local"][8],scene["source_local"][8])
    assert not out["teacher_admission"]
    kw["calibration_only_review"].append(dict(role_id=6,node=6,reason="NATIVE_ANCESTRY_CONFLICT",evidence_sha256="c"*64))
    # 6 participates in detached wrist conflict, but masking an unrelated
    # landmark must be rejected.
    kw["calibration_only_review"].append(dict(role_id=12,node=12,reason="NATIVE_ANCESTRY_CONFLICT",evidence_sha256="c"*64))
    with pytest.raises(ValueError,match="UNSUPPORTED_EXCLUSION"):
        compile_reviewed_reference_pose_v1(**kw)
