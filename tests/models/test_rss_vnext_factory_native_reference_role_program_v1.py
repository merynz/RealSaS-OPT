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
