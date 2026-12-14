import numpy as np
import pytest
from tools.truth_foundry.native_bind_frame_transport_v8 import (measure_constant_bind_frame_transport_v8 as measure,
    transport_bind_local_point_v8 as point, transport_bind_local_operator_v8 as operator)


def fixture():
    b = np.eye(4)[None]; b[0,0,0]=1.000007; b[0,0,3]=2
    return b,np.linalg.inv(b)


def test_constant_bind_gauge_preserves_action_and_rigid_reference():
    b,ib=fixture(); r=measure(ib,b[None]); assert r['report']['bind_gram_max_abs']<1e-12
    assert r['report']['states'][0]['frame_outside_existing_rigid_tolerance']==0
    np.testing.assert_allclose(r['worlds']@r['inverse_bind'],b[None]@ib,atol=1e-12)
    assert not r['report']['teacher_admission']


def test_affine_motion_not_repaired_by_constant_gauge():
    b,ib=fixture(); w=b.copy();w[0,1,1]=.9
    r=measure(ib,np.stack([b,w]));assert r['report']['states'][1]['action_outside_existing_rigid_tolerance']==1
    assert r['report']['states'][1]['frame_outside_existing_rigid_tolerance']==1


def test_point_world_position_preserved():
    b,ib=fixture();r=measure(ib,b[None]);p=np.array([[.4,.2,.3]])
    q=point(r['gauge'],p);np.testing.assert_allclose((b[:,:3,:3]@p[...,None])[...,0]+b[:,:3,3],
        (r['worlds'][0,:,:3,:3]@q[...,None])[...,0]+r['worlds'][0,:,:3,3],atol=1e-12)


def test_noncommuting_operator_keeps_metric_not_euclidean_rotation():
    b,ib=fixture();d=measure(ib,b[None])['gauge'];a=np.eye(4)[None];a[0,:2,:2]=[[0,-1],[1,0]]
    q=operator(d,a);assert q['euclidean_gram_error'][0]>1e-5
    assert q['transported_metric_error'][0]<1e-12
    assert not q['authored_operator_qualified']


def test_reflection_and_bad_addresses_rejected():
    b,ib=fixture();b[0,0,0]=-1
    with pytest.raises(ValueError,match='AFFINE_HOLD'):measure(ib,b[None])
    with pytest.raises(ValueError,match='ADDRESS_HOLD'):measure(ib,np.repeat(np.eye(4)[None,None],2,axis=1))


def test_source_gauge_diagnostic_pins_full_world_and_does_not_mutate_candidate():
    from tools.truth_foundry.native_source_gauge_v8 import audit_native_bind_frame_gauge_v8
    from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
    from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
    b,ib=fixture();world=np.concatenate([np.eye(4)[None],b],axis=0)
    arrays=dict(default_world_raw=world,inverse_bind=ib,palette_node_ids=np.array([1],dtype=np.int64))
    identity=dict(schema="BUSTED.NativeSourceSceneCandidate.v8",source_asset_sha256="a"*64,
                  arrays={k:array_digest_v1(v) for k,v in arrays.items()})
    c=dict(identity=identity,arrays=arrays,candidate_sha256=digest_json(identity),teacher_admission=False)
    result=audit_native_bind_frame_gauge_v8(c,state_worlds=world[None],state_ids=("default",))
    assert result["identity"]["source_candidate_sha256"]==c["candidate_sha256"]
    assert not result["teacher_admission"]
    assert c["identity"]==identity and np.array_equal(c["arrays"]["default_world_raw"],world)
    balanced=audit_native_bind_frame_gauge_v8(c,state_worlds=world[None],state_ids=("default",),
                                             basis_policy="SAMPLED_BALANCED")
    assert balanced["identity"]["source_candidate_sha256"]==c["candidate_sha256"]
    assert balanced["identity"]["report"]["policy"]=="SAMPLED_CONSTANT_BALANCED_BASIS_V1"
    assert balanced["identity"]["report"]["all_sampled_frames_within_tolerance"]
    assert not balanced["teacher_admission"]
    assert not balanced["identity"]["report"]["continuous_time_qualified"]
    assert c["identity"]==identity and np.array_equal(c["arrays"]["default_world_raw"],world)
    np.testing.assert_allclose(balanced["measured"]["worlds"]@balanced["measured"]["inverse_bind"],
                               world[None,1:]@ib,atol=1e-12)
    with pytest.raises(ValueError,match="BASIS_POLICY_HOLD"):
        audit_native_bind_frame_gauge_v8(c,state_worlds=world[None],state_ids=("default",),basis_policy="INVALID")
    with pytest.raises(ValueError,match="DEFAULT_STATE_DRIFT"):
        audit_native_bind_frame_gauge_v8(c,state_worlds=np.tile(np.eye(4),(1,2,1,1)),state_ids=("default",))

def test_source_unit_action_separates_common_scale_without_erasing_affine():
    from tools.truth_foundry.native_bind_frame_transport_v8 import measure_source_unit_action_v8
    ib=np.repeat(np.eye(4)[None],2,axis=0)
    t=np.diag([.2,.2,.2,1.])
    w=np.repeat(t[None,None],2,axis=1)
    w[0,1,1,1]*=.9
    r=measure_source_unit_action_v8(ib,w,t)
    assert r["rigid_action_support"].tolist()==[[True,False]]
    np.testing.assert_allclose(r["normalized_actions"][0,0],np.eye(4),atol=1e-12)
    assert r["raw_gram_error"].min()>.9
    assert not r["teacher_admission"]
    # Unit conversion preserves point actions when the input is scaled.
    x=np.array([.4,.2,.3,1.])
    np.testing.assert_allclose(r["normalized_actions"]@(t@x), (w@ib)@x,atol=1e-12)
    with pytest.raises(ValueError,match="SIMILARITY_HOLD"):
        measure_source_unit_action_v8(ib,w,np.diag([.2,.3,.2,1.]))
