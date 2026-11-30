import numpy as np
from tools.truth_foundry.scoped_field_teacher_materialization_v1 import measure_scoped_targets_v1
from tools.truth_foundry.native_scope_udf_replay_v1 import replay_pairs_v1

def test_degenerate_union_is_diagnostic_only_and_replayable():
    v=np.array([[0.,0.,0.],[.5,0.,0.],[.25,0.,0.],[.1,.1,.1],[.4,.1,.1],[.1,.4,.1]],np.float32)
    f=np.array([[0,1,2],[3,4,5]],np.int64)
    ids=np.array([0,1],np.int64)
    a,r=measure_scoped_targets_v1(v,f,ids,ids,np.array([-1,-1],np.int64))
    assert r['degenerate_diagnostic_scope_ids']==[0]
    assert r['rows'][0]['surface_supervision_candidate'] is False
    assert r['rows'][1]['surface_supervision_candidate'] is True
    assert not a['sdf_mask'].any()
    assert replay_pairs_v1(v,f,ids,a)['all_unsigned_pairs_replayed']
    assert r['teacher_admission'] is False
