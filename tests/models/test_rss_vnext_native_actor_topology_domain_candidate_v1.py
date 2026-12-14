import numpy as np
import pytest
from tools.truth_foundry.native_actor_topology_domain_candidate_v1 import actor_topology_domain_v1


def test_reversible_induced_incidence():
    f=np.array([[0,2,4],[1,3,5],[0,4,6],[4,6,7]],np.int64)
    d=actor_topology_domain_v1(f,8,np.array([0,2],np.int64))
    assert d['native_vertex_rows'].tolist()==[0,2,4,6]
    np.testing.assert_array_equal(d['native_vertex_rows'][d['faces']],f[[0,2]])
    assert d['source_to_actor_face'].tolist()==[0,-1,1,-1]
    assert len(d['edges'])==5
    assert len(np.unique(d['face_component_ids']))==1
    assert not d['teacher_admission']


def test_invalid_selection():
    f=np.array([[0,1,2],[1,2,3]],np.int64)
    for ids in ([1,0],[0,0],[-1],[2],[]):
        with pytest.raises(ValueError,match='TOPOLOGY_DOMAIN'):
            actor_topology_domain_v1(f,4,np.array(ids,np.int64))
