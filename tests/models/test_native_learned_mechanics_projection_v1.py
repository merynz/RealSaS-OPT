import numpy as np
import pytest
from tools.truth_foundry.native_learned_mechanics_projection_v1 import remap_mechanical_actions_v1

def test_mechanical_address_transport_preserves_unknown_and_rejects_removed():
    m=np.array([0,1,-1,2],np.int64)
    assert remap_mechanical_actions_v1(m,np.array([-1,3,0,1],np.int64)).tolist()==[-1,2,0,1]
    with pytest.raises(ValueError,match="REFERENCE_OMITTED_HOLD"):
        remap_mechanical_actions_v1(m,np.array([2],np.int64))
    with pytest.raises(ValueError,match="REFERENCE_ADDRESS"):
        remap_mechanical_actions_v1(m,np.array([4],np.int64))


def test_projection_combines_root_rigid_and_moving_unused_leaf(monkeypatch):
    import json, hashlib
    from types import SimpleNamespace
    from tools.truth_foundry import native_learned_mechanics_projection_v1 as owner
    from tools.truth_foundry.native_trs_supervision_candidate_v1 import _replay
    # Root 0, deform 1, independently moving rigid object 2, unused
    # moving endpoint 3. Include slight native coefficient-sum error.
    p=(-1,0,1,1);nodes=(10,11,12,13)
    t=np.zeros((2,4,3),np.float64)
    t[:,1,1]=.3;t[:,2,0]=2.;t[1,0]=[.3,.2,-.1]
    t[1,2,1]=.15;t[1,3,2]=.4
    r=np.broadcast_to(np.array([1.,0.,0.,0.,1.,0.]),(2,4,6)).copy()
    r[1,2]=[0.,1.,0.,-1.,0.,0.]
    s=np.zeros_like(t);s[1,0]=np.log([1.1,.9,1.2])
    pose=dict(translation=t,rotation6d=r,logscale=s)
    W=owner._worlds(p,pose);B=np.linalg.inv(W[0])
    x=np.array([[0.,.3,0.],[.2,.3,0.],[.1,.4,0.]])
    cols=np.array([1,2,2],np.int64);weights=np.array([1.,1.,1.-1e-7])
    ip=np.arange(4,dtype=np.int64);offset=np.array([.2,.1,.3])
    y=np.stack([_replay(x,np.arange(3),cols,weights,w@B,offset) for w in W])
    z=dict(**pose,bind_vertices=x,inverse_bind=B,columns=cols,weights=weights,
        indptr=ip,reference_xyz=y[0],posed_xyz=y,output_origin_offset=offset,
        node_ids=np.array(nodes,np.int64))
    rec=SimpleNamespace(parents=p,node_ids=nodes,reference_state_index=0,
        reference_state_id="default",state_ids=("default","motion"),
        candidate_sha256="a"*64,source_candidate_sha256="b"*64)
    raw=dict(dynamic_rigid_node_chart_candidate=dict(records=[dict(node=12)]))
    monkeypatch.setattr(owner,"verify_native_trs_source_join_v1",lambda *_:(None,raw,z,None))
    review=dict(binder_sha256=rec.candidate_sha256,source_mutated=False,
        qualified_for_removal=False,training_admission=False,original_actions=4,
        unsupported_leaf_rows=[3],retained_action_rows=[0,1,2],
        rigid_chart_rows=[dict(action=2)],review_rows=[])
    b=json.dumps(review).encode();pin=hashlib.sha256(b).hexdigest()
    out=owner.prepare_native_learned_mechanics_projection_v1(None,rec,review_bytes=b,
        expected_review_byte_sha256=pin,protected_action_rows=[1,2])
    a=out["arrays"];ident=out["identity"]
    assert a["source_to_learned"].tolist()==[0,1,2,-1]
    assert a["action_kind"].tolist()==[1,0,2]
    assert np.array_equal(a["nondeform_translation"],t[:,3:4])
    assert np.array_equal(a["source_root_translation"],t[:,0])
    assert np.array_equal(a["weights"],weights)
    assert np.array_equal(a["translation"][:,0],np.broadcast_to(t[0,0],(2,3)))
    assert np.array_equal(a["posed_xyz"][0],y[0])
    assert ident["max_source_vertex_l2"]<1e-12
    assert ident["max_skin_matrix_abs"]<1e-12
    assert not ident["training_admission"]
    with pytest.raises(ValueError,match="PROTECTED_LEAF_HOLD"):
        owner.prepare_native_learned_mechanics_projection_v1(None,rec,review_bytes=b,
            expected_review_byte_sha256=pin,protected_action_rows=[3])
    with pytest.raises(ValueError,match="REVIEW_PIN"):
        owner.prepare_native_learned_mechanics_projection_v1(None,rec,review_bytes=b+b" ",
            expected_review_byte_sha256=pin,protected_action_rows=[])
    control=dict(control_candidate_mask=np.array([False,True,False,False]),
        parent_control_frame_6d=np.zeros((4,6)))
    channels=owner.project_verified_action_channels_v1(out,
        role_ids=np.array([-1,0,-1,-1],np.int64),
        role_known=np.array([False,True,False,False]),
        parent_control_arrays=control,attachment_arrays=dict(
            held_carrier_action=np.array([2,-1],np.int64),
            source_face_pairs=np.array([[0,1],[2,3]],np.int64),
            barycentric=np.zeros((2,2,3)),
            held_carrier_local_gap=np.zeros((2,2,3))))
    assert channels["role_ids"].tolist()==[-1,0,-1]
    assert channels["attachment_address_candidate"]["held_carrier_action"].tolist()==[2,-1]
    assert not channels["source_world_trial_targets_transported"]

    # A reference-only actor may have no qualified control or attachment.
    # No synthetic mask/basis/negative label is returned in that case.
    unknown=owner.project_verified_action_channels_v1(out,
        role_ids=np.array([-1,0,-1,-1],np.int64),
        role_known=np.array([False,True,False,False]),
        parent_control_arrays=None,attachment_arrays={})
    assert unknown["role_ids"].tolist()==[-1,0,-1]
    assert unknown["parent_control_arrays"]=={}
    assert unknown["attachment_address_candidate"]=={}
    assert not unknown["training_admission"]
    with pytest.raises(ValueError,match="CONTROL_DOMAIN"):
        owner.project_verified_action_channels_v1(out,
            role_ids=np.array([-1,0,-1,-1],np.int64),
            role_known=np.array([False,True,False,False]),
            parent_control_arrays={},attachment_arrays={})
