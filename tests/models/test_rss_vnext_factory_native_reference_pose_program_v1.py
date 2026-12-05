import numpy as np
import pytest
from tools.truth_foundry.native_reference_pose_program_v1 import evaluate_native_reference_pose_v1


def fixture():
    # Noncausal source rows, nonpalette parent, and an independent root.
    local=np.repeat(np.eye(4)[None],4,axis=0)
    local[0,0,3]=1
    world=local.copy()
    return dict(node_ids=[90,10,40,200],parent_ids=[40,-1,10,-1],
        source_local=local,independent_default_world=world,palette_node_ids=[90,10],
        edits=[dict(kind='aim',node=10,descendant=90,direction=[0,1,0],twist_rad=0.,
                    max_angle_rad=2.,evidence='test convention')],
        source_asset_sha256='a'*64,profile_sha256='b'*64,frame_sha256='c'*64)


def test_native_scene_reference_preserves_palette_and_source():
    kw=fixture(); original=kw['source_local'].copy()
    out=evaluate_native_reference_pose_v1(**kw)
    np.testing.assert_allclose(out['palette_global'][0,:3,3],[0,1,0],atol=1e-12)
    np.testing.assert_allclose(out['world'][3],np.eye(4))
    np.testing.assert_array_equal(kw['source_local'],original)
    assert out['program_sha256']==evaluate_native_reference_pose_v1(**kw)['program_sha256']
    assert not out['teacher_admission']
    kw['palette_node_ids'].reverse()
    reverse=evaluate_native_reference_pose_v1(**kw)
    np.testing.assert_array_equal(reverse['palette_global'],out['palette_global'][::-1])
    assert reverse['program_sha256']!=out['program_sha256']


def test_native_scene_reference_fails_closed():
    kw=fixture();kw['independent_default_world'][0,1,3]=1
    with pytest.raises(ValueError,match='DEFAULT_REPLAY_HOLD'):
        evaluate_native_reference_pose_v1(**kw)
    kw=fixture();kw['edits'][0]['max_angle_rad']=.1
    with pytest.raises(ValueError,match='DECLARED_ANGLE_HOLD'):
        evaluate_native_reference_pose_v1(**kw)
    kw=fixture();kw['edits'][0]['direction']=[-1,0,0]
    with pytest.raises(ValueError,match='ANTIPARALLEL_TWIST_HOLD'):
        evaluate_native_reference_pose_v1(**kw)
    kw=fixture();kw['parent_ids'][1]=90
    with pytest.raises(ValueError,match='SCENE_CYCLE'):
        evaluate_native_reference_pose_v1(**kw)
    kw=fixture();kw['edits'][0]['descendant']=200
    with pytest.raises(ValueError,match='DESCENDANT_ADDRESS'):
        evaluate_native_reference_pose_v1(**kw)


def group_fixture():
    kw=fixture()
    kw['node_ids']=[10,20,30,40];kw['parent_ids']=[-1,10,10,10]
    local=np.repeat(np.eye(4)[None],4,axis=0)
    local[1:,:3,3]=np.eye(3)
    kw['source_local']=local;kw['independent_default_world']=local.copy()
    kw['palette_node_ids']=[10,20,30,40]
    kw['edits']=[dict(kind='aim_group',node=10,descendants=[20,30,40],
        directions=[[0,1,0],[-1,0,0],[0,0,1]],max_angle_rad=2.,evidence='reviewed group')]
    return kw


def test_group_rotation_preserves_all_native_offsets_and_rejects_conflict():
    kw=group_fixture();out=evaluate_native_reference_pose_v1(**kw)
    np.testing.assert_allclose(out['world'][1:,:3,3],kw['edits'][0]['directions'],atol=1e-12)
    np.testing.assert_array_equal(out['local'][1:],kw['source_local'][1:])
    assert len(out['realized'])==1
    kw['edits'][0]['directions'][1]=[1,1,0]
    with pytest.raises(ValueError,match='GROUP_GRAM_HOLD'):
        evaluate_native_reference_pose_v1(**kw)
    kw=group_fixture();kw['edits'][0]['directions'][2]=[0,0,-1]
    with pytest.raises(ValueError,match='GROUP_PROPER_ROTATION_HOLD'):
        evaluate_native_reference_pose_v1(**kw)
    kw=group_fixture();kw['edits'].append(dict(kind='rotate',node=10,axis=[0,0,1],
        angle_rad=.2,max_angle_rad=1.,evidence='later conflicting edit'))
    with pytest.raises(ValueError,match='FINAL_DIRECTION_HOLD'):
        evaluate_native_reference_pose_v1(**kw)


def test_group_underdetermined_twist_not_invented():
    kw=group_fixture()
    kw['source_local'][2,:3,3]=[2,0,0]
    kw['independent_default_world']=kw['source_local'].copy()
    kw['edits'][0].update(descendants=[20,30],directions=[[0,1,0],[0,1,0]])
    with pytest.raises(ValueError,match='GROUP_TWIST_UNDERDETERMINED'):
        evaluate_native_reference_pose_v1(**kw)
