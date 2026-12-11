import copy
import numpy as np
import pytest
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.busted_humanoid_taxonomy_v2 import ROLE_NAMES_V2
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from tools.truth_foundry.native_axis_frame_motion_candidate_v1 import (
    observed_rotation_lines_v1,prepare_native_axis_frame_motion_candidate_v1)


def rotation(axis,angle):
    a=np.asarray(axis,np.float64);a/=np.linalg.norm(a)
    x,y,z=a;K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    R=np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)
    return np.r_[R[:,0],R[:,1]]


def test_signless_pi_and_static_and_multiaxis():
    zero=rotation([0,0,1],0)
    rows=np.tile(zero,(5,3,1))
    for k,a in enumerate([0,.2,-.4,np.pi,-np.pi]):
        rows[k,0]=rotation([0,0,1],a)
    for k,a in enumerate(([1,0,0],[0,1,0],[0,0,1]),1):
        rows[k,1]=rotation(a,.3)
    q=observed_rotation_lines_v1(rows,0)
    np.testing.assert_allclose(q["sampled_rotation_spectrum"][0],[1,0,0],atol=1e-12)
    np.testing.assert_allclose(q["dominant_parent_line_projector"][0],np.diag([0,0,1]),atol=1e-12)
    np.testing.assert_allclose(q["sampled_rotation_spectrum"][1],[1/3]*3,atol=1e-12)
    assert q["dominant_line_defined"].tolist()==[True,False,False]
    assert not q["rotation_active"][:,2].any()
    assert not q["dominant_parent_line_projector"][2].any()
    assert q["rotation_angle_rad"][3,0]==pytest.approx(np.pi)


def synthetic_binding():
    # Self-contained synthetic receipt fixture; never source/admission evidence.
    j=3;n=4
    z=dict(bind_parameters=np.zeros((j,15)),primitive_owner=np.zeros(1,np.int64),
        bind_vertices=np.eye(3),indptr=np.arange(4,dtype=np.int64),
        columns=np.arange(3,dtype=np.int64),parents=np.array([-1,0,1],np.int64),
        node_ids=np.array([10,11,12],np.int64),native_vertex_rows=np.arange(3,dtype=np.int64),
        posed_xyz=np.zeros((n,3,3)),reference_xyz=np.zeros((3,3)),
        translation=np.tile([[0.,0.,0.],[0.,1.,0.],[1.,0.,0.]],(n,1,1)),
        native_face_ids=np.arange(1,dtype=np.int64),
        rotation6d=np.tile(rotation([0,0,1],0),(n,j,1)),faces=np.array([[0,1,2]],np.int64),
        replay_error=np.zeros((n,2)),node_scale=np.ones(j),input_scale=np.array(1.),
        weights=np.ones(3),output_origin_offset=np.zeros(3),logscale=np.zeros((n,j,3)),
        inverse_bind=np.tile(np.eye(4),(j,1,1)))
    for t,a in enumerate([0,.2,.4,.6]):z["rotation6d"][t,1]=rotation([0,0,1],a)
    b=dict(schema="BUSTED.NativeTRSSupervisionCandidate.v1",teacher_admission=False,
        sampled_replay_within_existing_reference_tolerance=True,
        source_candidate_sha256="a"*64,state_ids=["default","s1","s2","s3"],
        source_graph=dict(axis_nodes=[10,11,12],axis_parents=[-1,0,1]),
        arrays={k:array_digest_v1(v) for k,v in z.items()})
    s=dict(schema="BUSTED.NativeTRSStructuralBindingCandidate.v1",teacher_admission=False,
        training_admission=False,source_candidate_sha256="a"*64,binder_sha256=digest_json(b))
    sub=dict(axis_role_nodes=[None]*19);sub["axis_role_nodes"][6:9]=[10,11,12]
    ids=np.array([6,7,8],np.int64)
    r=dict(schema="BUSTED.NativeAxisPositiveRoleBindingCandidate.v1",teacher_admission=False,
        source_candidate_sha256="a"*64,binder_sha256=digest_json(b),
        structural_binding_sha256=digest_json(s),role_subset_sha256=digest_json(sub),
        axis_role_names=list(ROLE_NAMES_V2),semantic_frame_qualified=False,legal_dof_qualified=False,
        reference_state_id="default",role_ids_sha256=array_digest_v1(ids),
        role_known_sha256=array_digest_v1(ids>=0),positive_role_count=3,
        frame_payload_sha256=array_digest_v1(np.zeros((j,6),np.float32)),
        frame_known_sha256=array_digest_v1(np.zeros(j,np.bool_)))
    return dict(binder_identity=b,arrays=z,expected_binder_sha256=digest_json(b),
        structural_identity=s,expected_structural_sha256=digest_json(s),
        role_identity=r,expected_role_sha256=digest_json(r),role_subset=sub)


def test_frame_candidate_is_separate_from_native_teacher_and_legal_dof():
    kw=synthetic_binding()
    v=prepare_native_axis_frame_motion_candidate_v1(**kw)
    i=v["identity"];a=v["arrays"]
    assert i["hinge_rows"][0]["status"]=="CORROBORATED_HINGE_FRAME_CANDIDATE"
    assert a["anatomical_hinge_frame_candidate_mask"].tolist()==[False,True,False]
    np.testing.assert_allclose(a["anatomical_hinge_frame_6d"][1],[0,0,-1,0,1,0],atol=1e-12)
    assert not any(i[k] for k in ("axis_frame_teacher_qualified","legal_dof_qualified","teacher_admission","training_admission"))
    assert i["hinge_rows"][1]["status"]=="WITHHELD_ROLE_LANDMARK"
    bad=copy.deepcopy(kw);bad["arrays"]["rotation6d"][1,1]=rotation([1,0,0],.2)
    with pytest.raises(ValueError,match="ARRAY_PIN"):
        prepare_native_axis_frame_motion_candidate_v1(**bad)
    bad=copy.deepcopy(kw);bad["role_subset"]["axis_role_nodes"][7]=12
    with pytest.raises(ValueError,match="LINEAGE"):
        prepare_native_axis_frame_motion_candidate_v1(**bad)
