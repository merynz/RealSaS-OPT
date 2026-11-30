import numpy as np
from tools.truth_foundry.first97_admission_inventory_v1 import rig_abi_preflight_v1

def test_rig_abi_holds_capacity_and_root_without_losing_source():
    n=1207
    a=dict(native_node_ids=np.arange(n),parent_joint_index=np.arange(n)-1,
        joint_xyz=np.zeros((n,3)),joint_rotation_candidate=np.tile([1,0,0,0,1,0],(n,1)),
        joint_rotation_numeric_valid=np.ones(n,bool),joint_role_teacher_mask=np.zeros(n,bool))
    a["parent_joint_index"][500]=-1
    a["joint_xyz"][0,0]=1.01
    policy=dict(max_pointer_entities=1024,max_sequence_length=4096,skin_tokens_per_joint=4,coord_min=-1.,coord_max=1.)
    r=rig_abi_preflight_v1(a,**policy)
    assert r["state"]=="HOLD" and r["required_sequence"]==7250 and r["roots"]==2
    assert set(r["reasons"])=={"POINTER_CAPACITY","SEQUENCE_CAPACITY","SINGLE_ROOT_PARENT_DOMAIN","COORDINATE_DOMAIN"}
    assert len(a["native_node_ids"])==1207 and not r["teacher_admission"]
