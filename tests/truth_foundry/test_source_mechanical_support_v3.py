import numpy as np
import pytest
from tools.truth_foundry.source_mechanical_support_v3 import role_groups, project_support


def test_connected_same_role_groups_not_geometric_components():
    ids = np.array([0,1,2,3,4,5])
    parents = np.array([-1,0,1,0,3,0])
    recipe = {"joint_decisions":[dict(node=i,parent=int(parents[i]),state="AUX_CANDIDATE",
              role_candidate="wing",teacher_mask=False) for i in (1,2,3,4)]}
    roots, groups = role_groups(recipe, ids, parents)
    assert roots == {1:1,2:1,3:3,4:3}
    assert [g["native_joint_nodes"] for g in groups] == [[1,2],[3,4]]
    surface = dict(native_face_ids=np.array([99,42,7]),skin_support_known=np.array([True,True,False]),
                   skin_support_indptr=np.array([0,3,4,4]),skin_support_node=np.array([2,3,5,4]),
                   skin_support_mass=np.array([.25,.5,.25,1.]))
    a = project_support(surface, roots, groups)
    np.testing.assert_array_equal(a["native_face_ids"],[99,42,7])
    np.testing.assert_array_equal(a["group_indptr"],[0,2,3,3])
    np.testing.assert_array_equal(a["group_root_node"],[1,3,3])
    np.testing.assert_allclose(a["group_mass"],[.25,.5,1.])
    np.testing.assert_allclose(a["unclassified_mass"],[.25,0,0])
    assert not a["teacher_mask"].any() and not a["support_known"][-1]


def test_parent_drift_and_cycles_refuse():
    ids=np.array([0,1])
    recipe={"joint_decisions":[dict(node=1,parent=-1,state="AUX_CANDIDATE",role_candidate="wing",teacher_mask=False)]}
    with pytest.raises(ValueError,match="MECH_JOINT_DECISION_ADDRESS"):
        role_groups(recipe,ids,np.array([-1,0]))
    with pytest.raises(ValueError,match="MECH_NATIVE_PARENT_GRAPH"):
        role_groups(recipe,ids,np.array([1,0]))


def test_unknown_and_duplicate_support_refuse():
    a=dict(native_face_ids=np.array([1]),skin_support_known=np.array([False]),
           skin_support_indptr=np.array([0,2]),skin_support_node=np.array([1,1]),
           skin_support_mass=np.array([.5,.5]))
    with pytest.raises(ValueError,match="MECH_UNKNOWN_SUPPORT"):
        project_support(a,{},[])
    a["skin_support_known"][:]=True
    with pytest.raises(ValueError,match="MECH_DUPLICATE_JOINT"):
        project_support(a,{},[])
