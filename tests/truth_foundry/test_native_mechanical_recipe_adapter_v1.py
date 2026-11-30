import numpy as np
import pytest
from tools.truth_foundry.native_rig_teacher_materialization_v1 import adapt_native_mechanical_recipe_v1

def test_group_recipe_retains_joint_frames_without_anchor_invention():
    ids=np.array([0,1,2,3,4,5]); parents=np.array([-1,0,1,2,2,0]); palette=np.array([1,2,3,4])
    recipe=dict(body_role_candidates={"torso":[1,2],"arm_L":[3]},auxiliary_role_candidates={"twist":[3,4]})
    decisions,anchors,report=adapt_native_mechanical_recipe_v1(recipe,ids,parents,palette)
    assert len(decisions)==4 and anchors==[]
    assert decisions[2]["role_candidate"] is None
    assert report["source_role_groups"]["auxiliary_role_candidates"]["twist"]==[3,4]
    assert not report["group_to_anchor_inference"] and not report["role_anchor_supervision"]

def test_palette_abstention_and_parent_drift():
    ids=np.array([0,1,2]); parents=np.array([-1,0,1]); palette=np.array([1,2])
    recipe=dict(body_roles={"torso":[1,2]},palette_roles=[dict(node=1,parent=0,role="torso"),dict(node=2,parent=1,role="HOLD_UNRESOLVED")],typed_role_abstentions=[dict(node=2,parent=1)])
    decisions,anchors,_=adapt_native_mechanical_recipe_v1(recipe,ids,parents,palette)
    assert anchors==[] and decisions[1]["role_candidate"] is None
    assert decisions[1]["state"]=="SOURCE_ROLE_UNRESOLVED"
    recipe["palette_roles"][1]["parent"]=0
    with pytest.raises(ValueError,match="PALETTE_ROW_DRIFT"):
        adapt_native_mechanical_recipe_v1(recipe,ids,parents,palette)

def test_legacy_exact_anchors_unchanged():
    recipe={"joint_decisions":[{"node":1,"parent":0}],"anchor_decisions":[{"node":1,"role":"pelvis"}]}
    a,b,r=adapt_native_mechanical_recipe_v1(recipe,np.array([0,1]),np.array([-1,0]),np.array([1]))
    assert a==recipe["joint_decisions"] and b==recipe["anchor_decisions"]
    assert r["source_recipe_layout"]=="EXACT_LEGACY_JOINT_ANCHOR_RECIPE"
