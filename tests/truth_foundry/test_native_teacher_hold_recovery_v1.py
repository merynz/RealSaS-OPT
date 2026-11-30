import numpy as np
from tools.truth_foundry.native_rig_teacher_materialization_v1 import measure_native_rig_v1

def test_explicit_missing_anchor_is_not_numeric_rig_failure():
    nodes=np.array([0,1])
    local=np.repeat(np.eye(4)[None],2,axis=0)
    local[1,1,3]=.5
    a,r=measure_native_rig_v1(node_ids=nodes,parent_ids=np.array([-1,0]),
        local=local,world=local,source_to_canonical=np.eye(4),palette_nodes=nodes,
        joint_decisions=[dict(node=0,parent=-1,state="KNOWN"),dict(node=1,parent=0,state="KNOWN")],
        anchor_decisions=[dict(role="pelvis",node=0,ancestry_evidence_pass=True),
                          dict(role="head",node=None,ancestry_evidence_pass=False)],
        role_names=("pelvis","head"),role_parents=(-1,0))
    assert r["joint_count"]==2 and r["source_anchor_abstentions"][0]["node"] is None
    assert r["anchor_ancestry_holds"]==["head:MISSING"]
    assert a["joint_role_anchor_candidate"].tolist()==[0,-1]
    assert not a["joint_role_teacher_mask"].any()
    assert r["teacher_admission"] is False
