import numpy as np
import pytest
from copy import deepcopy
from tools.truth_foundry.blender_effective_skin_v8 import effective_blender_skin_v8

def fixture():
    I=np.eye(4).tolist()
    m=dict(key="m",name="mesh",type="MESH",matrix_world=I,vertex_groups=["joint"],
        shape_keys=[],modifiers=[dict(type="ARMATURE",object="rig",use_vertex_groups=True,
        use_bone_envelopes=False,use_deform_preserve_volume=False,vertex_group="",invert_vertex_group=False)])
    a=dict(key="a",name="rig",type="ARMATURE",matrix_world=I,bones=[dict(name="joint",deform=True,rest_matrix=I)],
        pose_bones=[dict(name="joint",matrix=I)])
    r=dict(numeric_extraction_complete=True,teacher_admission=False,state_kind="REST_POSE",objects=[m,a])
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2]])
    arrays={"m_"+k:v for k,v in dict(local_xyz=x,triangles=f,triangle_polygon=np.array([0]),
        triangle_loops=f,weight_indptr=np.arange(4),weight_group=np.zeros(3,dtype=int),
        weight_values=np.array([.5,2.,.7]),evaluated_world_xyz=x,evaluated_triangles=f).items()}
    p=deepcopy(r);p["state_kind"]="CURRENT_FRAME";mat=np.eye(4);mat[2,3]=2
    p["objects"][1]["pose_bones"][0]["matrix"]=mat.tolist()
    pa=dict(arrays,m_evaluated_world_xyz=x+[0,0,2])
    return dict(rest_report=r,rest_arrays=arrays,pose_report=p,pose_arrays=pa,mesh_key="m",armature_key="a")

def test_raw_and_effective_skin_are_distinct_and_replay_both_states():
    q=fixture();out=effective_blender_skin_v8(**q)
    assert np.array_equal(out["arrays"]["raw_group_weights"],[.5,2.,.7])
    assert np.array_equal(out["arrays"]["effective_weights"],np.ones(3))
    assert out["rest_replay"]["max_l2"]==out["pose_replay"]["max_l2"]==0
    assert not out["teacher_admission"]
    q["pose_arrays"]["m_evaluated_world_xyz"]+=.01
    with pytest.raises(ValueError,match="EFFECTIVE_LBS_REPLAY_HOLD"):effective_blender_skin_v8(**q)

def test_no_fake_skin_or_unsupported_modifier():
    q=fixture();q["rest_arrays"]["m_weight_values"][0]=0
    with pytest.raises(ValueError,match="UNSUPPORTED_VERTEX_HOLD"):effective_blender_skin_v8(**q)
    q=fixture();q["rest_report"]["objects"][0]["modifiers"][0]["use_deform_preserve_volume"]=True
    q["pose_report"]["objects"][0]["modifiers"][0]["use_deform_preserve_volume"]=True
    with pytest.raises(ValueError,match="ARMATURE_MODE_HOLD"):effective_blender_skin_v8(**q)
