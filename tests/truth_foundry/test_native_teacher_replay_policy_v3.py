import hashlib
import json
import numpy as np
import pytest
from tools.truth_foundry.native_teacher_replay_v3 import replay,INPUTS


def make_source(root,primitive_policy):
    g=dict(vertices_reference_yup=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]),
           triangles=np.array([[0,1,2]]),native_face_ids=np.array([10]),selected_face_ids=np.array([10]),
           native_node_ids=np.array([7]),indexed_component=np.array([2]),
           slr_candidate=np.array([1]),scope_candidate=np.array([0]))
    np.savez(root/'NATIVE_GEOMETRY.npz',**g)
    if primitive_policy:
        p=dict(p_slr_candidate=np.array([1]),p_scope_candidate=np.array([0]),p_trainer_mask=np.array([False]))
    else:
        p={k:g[k] for k in ('native_face_ids','triangles','slr_candidate')}
    np.savez(root/'MANUAL_FACE_POLICY.npz',**p)
    np.savez(root/'NATIVE_SKIN.npz',p_joint_native_nodes=np.full((3,1),7),p_weight_normalized=np.ones((3,1)),
             p_joint_skin_local=np.zeros((3,1),dtype=int),p_palette_native_nodes=np.array([7]))
    (root/'ADDRESS_TABLE.json').write_text(json.dumps([dict(vertex_start=0,vertex_count=3,face_start=0,face_count=1,skin=0,prefix='p')]))
    np.savez(root/'SURFACE_FIELD.npz',surface_face=np.array([10]),surface_barycentric=np.array([[.5,.25,.25]]),
             surface_xyz=np.array([[.25,.25,0.]]),surface_slr_candidate=np.array([1]),surface_indexed_component=np.array([99]))
    receipt=dict(schema='BUSTED.First97NativeFoundryReceipt.v1' if primitive_policy else 'BUSTED.First97NativeFoundryReceipt.v2',
                 teacher_admission=False,model_batch_bound=False,vertices=3,faces=1,selected_faces=1,
                 files={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in INPUTS})
    (root/'RECEIPT.json').write_text(json.dumps(receipt))
    return receipt


@pytest.mark.parametrize('primitive_policy',[True,False])
def test_replay_preserves_both_component_namespaces_without_using_them_for_skin(tmp_path,primitive_policy):
    make_source(tmp_path,primitive_policy)
    x,r=replay(tmp_path)
    assert x['sample_indexed_shell'].tolist()==[2]
    assert x['sample_stored_component_label'].tolist()==[99]
    assert x['sample_component_label_disagreement'].tolist()==[True]
    assert r['stored_component_disagreement_samples']==1
    assert x['sample_skin_native_node'].tolist()==[7]
    np.testing.assert_allclose(x['sample_skin_weight'],[1.])
    assert not r['teacher_admission'] and not r['component_label_identity_admission']


def test_primitive_policy_drift_not_ignored(tmp_path):
    r=make_source(tmp_path,True)
    p=tmp_path/'MANUAL_FACE_POLICY.npz'
    np.savez(p,p_slr_candidate=np.array([2]),p_scope_candidate=np.array([0]),p_trainer_mask=np.array([False]))
    r['files'][p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path/'RECEIPT.json').write_text(json.dumps(r))
    with pytest.raises(ValueError,match='PRIMITIVE_POLICY_DRIFT'):
        replay(tmp_path)
