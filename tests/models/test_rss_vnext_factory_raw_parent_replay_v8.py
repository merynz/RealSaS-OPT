"""Raw actor parent drift is rejected before building any model state."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from tools.truth_foundry.native_source_scene_v8 import bind_native_source_scene_v8,replay_raw_actor_parents_v8
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json


def fixture():
    x=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32)
    a=dict(bind_vertices=x,faces=np.array([[0,1,2]],np.int64),source_local=np.eye(4)[None].repeat(2,axis=0),
        default_world_raw=np.eye(4)[None].repeat(2,axis=0),parent_ids=np.array([-1,0],np.int64),
        palette_node_ids=np.array([1,0],np.int64),inverse_bind=np.eye(4)[None].repeat(2,axis=0),
        indptr=np.array([0,1,2,4],np.int64),columns=np.array([0,1,0,1],np.int64),
        weights=np.array([1,1,.25,.75],np.float64),support=np.ones(3,bool))
    ident=dict(schema="BUSTED.NativeSourceSceneCandidate.v8",source_asset_sha256="a"*64,
        arrays={k:array_digest_v1(v) for k,v in a.items()})
    raw=dict(identity=ident,candidate_sha256=digest_json(ident),arrays=a,teacher_admission=False)
    scene=bind_native_source_scene_v8(raw,independent_default_world=a["default_world_raw"],
        independent_default_xyz=x,independent_evaluator_sha256="b"*64)
    w=SimpleNamespace(source_asset_sha256="a"*64,vertices=torch.from_numpy(x.copy()),faces=torch.from_numpy(a["faces"].copy()))
    teacher=SimpleNamespace(source_face_witness=w,native_skin=torch.tensor([[0.,1.],[1.,0.],[.75,.25]]),
        native_skin_joint_order_sha256=digest_json([0,1]),receipt_sha256=lambda:"c"*64)
    r=dict(schema="BUSTED.RawNativeTeacherCandidate.v8",source_candidate_sha256=raw["candidate_sha256"],
        teacher_sha256="c"*64,source_palette=[1,0],axis_nodes=[0,1],source_parent_nodes=[0,-1],
        raw_csr_weights_sha256=array_digest_v1(a["weights"]),fp32_csr_weights_sha256=array_digest_v1(a["weights"].astype(np.float32)))
    m=dict(source_palette=[1,0],axis_nodes=[0,1],source_parent_nodes=[0,-1],
        indptr=torch.from_numpy(a["indptr"].copy()),columns=torch.from_numpy(a["columns"].copy()),
        weights=torch.from_numpy(a["weights"].astype(np.float32)))
    tc=dict(teacher=teacher,receipt=r,candidate_sha256=digest_json(r),mechanics_inputs=m,
        inverse_bind_axis=a["inverse_bind"].copy(),teacher_admission=False)
    return raw,tc,scene


def test_raw_parent_replay_and_inverse_bind_drift():
    raw,tc,scene=fixture()
    replay=replay_raw_actor_parents_v8(raw,tc,scene)
    assert replay["default_xyz_sha256"]==scene["default_xyz_sha256"]
    tc["inverse_bind_axis"][0,0,3]=1
    with pytest.raises(ValueError,match="INVERSE_BIND_DRIFT"):
        replay_raw_actor_parents_v8(raw,tc,scene)


def test_scene_local_and_independent_xyz_drift_hold():
    raw,tc,scene=fixture()
    scene["scene"]["source_local"]=scene["scene"]["source_local"].copy()
    scene["scene"]["source_local"][0,0,3]=.1
    with pytest.raises(ValueError,match="SCENE_DRIFT"):
        replay_raw_actor_parents_v8(raw,tc,scene)
    raw,tc,scene=fixture()
    scene["independent_default_xyz"][0,0]=.1
    with pytest.raises(ValueError,match="INDEPENDENT_DEFAULT_LBS_HOLD"):
        replay_raw_actor_parents_v8(raw,tc,scene)


def test_csr_drift_is_not_covered_by_teacher_hash_alone():
    raw,tc,scene=fixture();tc["mechanics_inputs"]["weights"][0]=.5
    with pytest.raises(ValueError,match="CSR_DRIFT"):
        replay_raw_actor_parents_v8(raw,tc,scene)
