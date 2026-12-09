import numpy as np
import pytest
from tools.truth_foundry.native_reference_selection_v8 import (POLICY, validate_native_reference_selection_v8,
    native_reference_selection_fields_v8, require_native_reference_selection_v8)


def fixture(kind="SOURCE_BIND_REST"):
    selection = dict(policy=POLICY, state_kind=kind, source_state_evidence_sha256="a"*64)
    program = dict(schema="BUSTED.NativeReferencePoseProgram.v1", source_asset_sha256="b"*64,
        source_local_sha256="c"*64, default_world_sha256="d"*64, profile_sha256="e"*64,
        frame_sha256="f"*64, review_sha256="1"*64, edits=[], node_ids=[0,1], parent_ids=[-1,0], palette_node_ids=[1])
    w=np.eye(4)[None]; w[0,0,3]=2; b=np.linalg.inv(w)
    return selection,program,w,b


def test_bind_rest_and_default_distinct():
    s,p,w,b=fixture();f,d=native_reference_selection_fields_v8(s,p,w,b);assert d["bind_action_max_abs"]==0
    assert not d["teacher_admission"]
    w[0,0,3]+=1
    with pytest.raises(ValueError,match="NOT_BIND_REST"):native_reference_selection_fields_v8(s,p,w,b)
    s["state_kind"]="SOURCE_DECLARED_DEFAULT"
    _,d=native_reference_selection_fields_v8(s,p,w,b);assert d["bind_action_max_abs"]==1


def test_pose_edit_rejected():
    s,p,w,b=fixture();p["edits"]=[{"kind":"aim"}]
    with pytest.raises(ValueError,match="REPOSING_HOLD"):native_reference_selection_fields_v8(s,p,w,b)


def test_old_label_and_extra_fields_rejected():
    s,*_=fixture();s["state_kind"]="A_POSE"
    with pytest.raises(ValueError,match="SELECTION_DOMAIN"):validate_native_reference_selection_v8(s,[])
    s["state_kind"]="SOURCE_BIND_REST";s["qualified"]=True
    with pytest.raises(ValueError,match="SELECTION_DOMAIN"):validate_native_reference_selection_v8(s,[])


def test_state_stable_across_palette_order():
    s,p,w,b=fixture();p["palette_node_ids"]=[0,1];w=np.repeat(w,2,axis=0);b=np.repeat(b,2,axis=0)
    a,_=native_reference_selection_fields_v8(s,p,w,b);p["palette_node_ids"]=[1,0]
    c,_=native_reference_selection_fields_v8(s,p,w[::-1],b[::-1]);assert a["reference_state_sha256"]==c["reference_state_sha256"]
    assert a["reference_program_sha256"]!=c["reference_program_sha256"]


def test_external_review_required_and_state_drift_rejected():
    s,p,w,b=fixture();f,_=native_reference_selection_fields_v8(s,p,w,b);manifest="2"*64
    with pytest.raises(ValueError,match="NOT_ADMITTED"):require_native_reference_selection_v8(f,manifest=manifest,registry={})
    key="factory_native_reference_selection:"+f["source_asset_sha256"]
    row=dict(f,dataset_manifest_sha256=manifest,native_reference_independently_qualified=True,
        stable_actor_reference_independently_verified=True,source_state_kind_independently_verified=True)
    assert len(require_native_reference_selection_v8(f,manifest=manifest,registry={key:row}))==64
    p["default_world_sha256"]="3"*64;g,_=native_reference_selection_fields_v8(s,p,w,b)
    with pytest.raises(ValueError,match="NOT_ADMITTED"):require_native_reference_selection_v8(g,manifest=manifest,registry={key:row})


def test_nonaffine_rejected():
    s,p,w,b=fixture();w[0,3,3]=2
    with pytest.raises(ValueError,match="MATRIX_DOMAIN"):native_reference_selection_fields_v8(s,p,w,b)

def test_bind_state_candidate_keeps_native_forest_and_distinguishes_authority():
    from tools.truth_foundry.native_reference_selection_v8 import derive_native_bind_reference_candidate_v8 as recover
    l=np.repeat(np.eye(4)[None],4,axis=0);l[2,1,3]=.5;l[3,0,3]=1.
    p=np.array([-1,0,1,2]);j=np.array([3,1]);b=np.repeat(np.eye(4)[None],2,axis=0);b[0,2,3]=-3;b[1,1,3]=-2
    c=np.diag([.2,.2,.2,1.]);before=l.copy();o=recover(l,p,j,b,c,alignment_evidence_sha256='a'*64)
    np.testing.assert_array_equal(l,before);np.testing.assert_array_equal(o['local'][[0,2]],l[[0,2]])
    np.testing.assert_allclose(o['world'][j]@b,np.broadcast_to(c,(2,4,4)),atol=1e-12)
    assert not o['teacher_admission'] and not o['report']['independent_engine_replay']
    for n in range(1,4):np.testing.assert_allclose(o['world'][p[n]]@o['local'][n],o['world'][n],atol=1e-12)
    with pytest.raises(ValueError,match='ALIGNMENT_HOLD'):recover(l,p,j,b,np.diag([.2,.3,.2,1]),alignment_evidence_sha256='a'*64)
    with pytest.raises(ValueError,match='CYCLE'):recover(l,np.array([-1,2,1,2]),j,b,c,alignment_evidence_sha256='a'*64)
    with pytest.raises(ValueError,match='INPUT_HOLD'):recover(l,p,j,b,c,alignment_evidence_sha256='not a pin')


def test_bind_state_candidate_never_erases_affine_local_residual():
    from tools.truth_foundry.native_reference_selection_v8 import derive_native_bind_reference_candidate_v8 as recover
    l=np.repeat(np.eye(4)[None],2,axis=0);p=np.array([-1,0]);j=np.array([1])
    b=np.eye(4)[None];b[0,0,1]=.01
    o=recover(l,p,j,b,np.eye(4),alignment_evidence_sha256='a'*64)
    assert o['report']['local_trs_outside_1e5']==1
    np.testing.assert_allclose(o['world'][j]@b,np.eye(4)[None],atol=1e-12)
    assert not o['report']['full_neutral_eligibility']

def test_bind_recovery_preserves_unsupported_palette_locals_and_replays_supported_descendants():
    from tools.truth_foundry.native_reference_selection_v8 import derive_native_bind_reference_candidate_v8 as recover
    l=np.repeat(np.eye(4)[None],4,axis=0);l[1,0,3]=2;l[2,1,3]=1;l[3,2,3]=3
    p=np.array([-1,0,1,2]);j=np.array([1,3]);b=np.repeat(np.eye(4)[None],2,axis=0)
    b[1,2,3]=-4
    out=recover(l,p,j,b,np.eye(4),alignment_evidence_sha256='a'*64,
                palette_skin_support=np.array([False,True]))
    np.testing.assert_array_equal(out['local'][[0,1,2]],l[[0,1,2]])
    np.testing.assert_allclose(out['world'][3]@b[1],np.eye(4),atol=1e-12)
    assert out['report']['supported_skin_action_max_abs']<1e-12
    assert out['report']['skin_action_max_abs']>0
    assert out['report']['unsupported_palette_count']==1
    assert not out['report']['full_neutral_eligibility'] and not out['teacher_admission']
    for invalid in (np.array([0,1]),np.array([False,False]),np.array([True])):
        with pytest.raises(ValueError,match='SUPPORT_HOLD'):
            recover(l,p,j,b,np.eye(4),alignment_evidence_sha256='a'*64,palette_skin_support=invalid)
