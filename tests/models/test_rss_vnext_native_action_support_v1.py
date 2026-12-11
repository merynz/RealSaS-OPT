"""Source action support does not imply semantic or attachment identity."""
import numpy as np
import pytest
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from tools.truth_foundry.native_action_support_v1 import measure_native_action_support_v1


def _raw(**changes):
    a = dict(parent_ids=np.array([-1,0,1]), palette_node_ids=np.array([2,0,1]),
             bind_vertices=np.zeros((6,3)), faces=np.array([[0,1,2],[3,4,5]]),
             indptr=np.array([0,1,2,3,4,6,7]), columns=np.array([0,0,2,1,0,1,1]),
             weights=np.array([1.,1.,1.,1.,1e-12,1.-1e-12,1.]))
    a.update(changes)
    identity=dict(schema='BUSTED.NativeSourceSceneCandidate.v8',
                  arrays={k:array_digest_v1(v) for k,v in a.items()})
    return dict(identity=identity, arrays=a, candidate_sha256=digest_json(identity),
                teacher_admission=False)


def test_exact_positive_support_and_palette_addressing():
    r=measure_native_action_support_v1(_raw(),source_node=1)
    assert r['descendants'].tolist()==[False,True,True]
    assert r['exclusive_face_ids'].tolist()==[0]
    assert r['affected_face_ids'].tolist()==[0,1]
    assert r['vertex_translation_mass'].tolist()==[1.,1.,1.,0.,1e-12,0.]
    assert not r['attachment_qualified'] and not r['legal_dof_qualified']
    assert not r['teacher_admission']


def test_cycle_and_foreign_node_rejected():
    with pytest.raises(ValueError,match='CYCLE'):
        measure_native_action_support_v1(_raw(parent_ids=np.array([1,0,1])),source_node=1)
    with pytest.raises(ValueError,match='GRAPH'):
        measure_native_action_support_v1(_raw(),source_node=3)


def test_zero_weight_is_not_positive_support():
    with pytest.raises(ValueError,match='CSR'):
        measure_native_action_support_v1(_raw(weights=np.array([1.,1.,1.,1.,0.,1.,1.])),source_node=1)
