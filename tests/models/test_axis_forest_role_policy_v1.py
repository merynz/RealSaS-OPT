import pytest
import torch
from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6
from models.rss_vnext.axis_dynamic_body_role_grammar_v2 import source_body_path_mask_v2,candidate_dynamic_body_roles_v2

def test_forest_role_tree_is_distinct_from_physical_forest():
    p=torch.tensor([-1,0,-1,2,-1,4])
    r=torch.tensor([0,1,-1,-1,-1,-1])
    mask=source_body_path_mask_v2(joint_parents=p,joint_roles=r,role_parents=(-1,0),allow_forest=True)
    assert mask.tolist()==[True,True,False,False,False,False]
    with pytest.raises(ValueError,match="PHYSICAL_TREE"):
        source_body_path_mask_v2(joint_parents=p,joint_roles=r,role_parents=(-1,0))
    with pytest.raises(ValueError,match="CROSS_ROOT"):
        source_body_path_mask_v2(joint_parents=p,joint_roles=torch.tensor([0,-1,1,-1,-1,-1]),role_parents=(-1,0),allow_forest=True)
    assert candidate_dynamic_body_roles_v2(role_parents=(-1,0,1),joint_parents=(-1,0,-1),joint_roles=(0,1,-1),new_parent=2,allow_forest=True)==(-1,)
    assert candidate_dynamic_body_roles_v2(role_parents=(-1,0,1),joint_parents=(-1,0,-1),joint_roles=(0,1,-1),new_parent=1,allow_forest=True)==(-1,2)

def test_forest_config_explicit_and_legacy_serialization_unchanged():
    legacy=AXISRigProgramConfigV6(scene_dim=8)
    forest=AXISRigProgramConfigV6(scene_dim=8,root_policy="NATIVE_FOREST_V1")
    assert "root_policy" not in legacy.to_dict()
    assert AXISRigProgramConfigV6.from_dict(forest.to_dict())==forest
