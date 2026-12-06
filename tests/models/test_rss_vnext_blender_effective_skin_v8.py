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


def test_blender_raw_scene_candidate_uses_existing_default_binder(tmp_path):
    import json
    from hashlib import sha256
    from tools.truth_foundry.blender_native_scene_v8 import read_blender_native_scene_v8
    from tools.truth_foundry.native_source_scene_v8 import verify_native_source_review_v8
    q=fixture();paths={};pins={}
    for k in ("rest","pose"):
        r=q[k+"_report"];r["axis"]="BLENDER_Z_UP";r["unit_scale"]=1.
        r["objects"][1]["bones"][0]["parent"]=None
        r["objects"][0]["parent_type"]="OBJECT"
        r["objects"][0]["parent"]="rig"
        r["objects"][1]["parent"]=None
        a=q[k+"_arrays"];a["m_triangle_uv"]=np.zeros((1,3,2),np.float64)
        p=tmp_path/(k+".json");p.write_text(json.dumps(r));paths[k+"_report"]=p
        p=tmp_path/(k+".npz");np.savez(p,**a);paths[k+"_npz"]=p
    pins={k:sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}
    source=tmp_path/"source.blend";source.write_bytes(b"fixture source only")
    result=read_blender_native_scene_v8(source,source_sha256=sha256(source.read_bytes()).hexdigest(),
        manifest_sha256="a"*64,actor_key="a",family_key="f",split="TRAIN",rights_review_sha256="b"*64,
        rest_report_path=paths["rest_report"],rest_npz_path=paths["rest_npz"],
        pose_report_path=paths["pose_report"],pose_npz_path=paths["pose_npz"],evidence_pins=pins,
        mesh_key="m",armature_key="a",source_extractor_sha256="c"*64)
    c=result["raw_candidate"]
    assert result["scene_binding"]["default_lbs_max_l2"]==0
    assert c["arrays"]["palette_node_ids"].tolist()==[1]
    assert c["arrays"]["parent_ids"].tolist()==[-1,0]
    assert c["arrays"]["raw_group_weights"].tolist()==[.5,2.,.7]
    assert c["arrays"]["weights"].tolist()==[1.,1.,1.]
    assert not result["teacher_admission"]
    row={k:c["identity"][k] for k in ("source_asset_sha256","dependencies","manifest_sha256","actor_key","family_key","split","rights_review_sha256")}
    row.update(source_rights_independently_verified=True,noai_exclusion_independently_verified=True,family_split_independently_reviewed=True)
    with pytest.raises(ValueError,match="EXTERNAL_F00_REVIEW_REQUIRED"):verify_native_source_review_v8(c,registry={"a":row})
