import hashlib
import io
import json
from types import SimpleNamespace
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from tools.truth_foundry.native_projected_f16_runtime_replay_v1 import (
    verify_projected_f16_runtime_replay_v1)


def _case(delta=0.,parent=-1,role=-1):
    a=dict(reference_joints=np.array([[.25+delta,0.,0.]]),
           parents=np.array([parent],np.int64),weights=np.ones(1))
    p=dict(array_sha256={k:array_digest_v1(v) for k,v in a.items()},
           max_skin_matrix_abs=0.,max_source_vertex_l2=0.)
    g=dict(source_surface_abs_max=.5,source_joint_abs_max=.25+delta,
           mechanical_joint_abs_max=.25+delta,quantization_max_abs=.001,
           quantization_max_l2=.001,expansion=1)
    i=dict(projection_sha256=digest_json(p),mechanical_grid_sha256=digest_json(g),
           reference_joints_sha256=array_digest_v1(a["reference_joints"]),
           sequence_sha256="a"*64,skin_sha256="b"*64)
    ch=dict(role_ids=np.array([role],np.int64),role_known=np.array([role>=0]),
            parent_control_arrays={},attachment_address_candidate={})
    return dict(identity=i,binding_sha256=digest_json(i),
                projection=dict(identity=p,binding_sha256=digest_json(p),arrays=a),
                mechanical_grid=g,sequence=SimpleNamespace(pointer_a=torch.tensor([parent])),
                channels=ch)


def _retained(o):
    def js(v):return json.dumps(v).encode()
    def npz(**kw):
        b=io.BytesIO();np.savez(b,**kw);return b.getvalue()
    f={"PROJECTED_F16.json":js(o["identity"]),
       "PROJECTION_IDENTITY.json":js(o["projection"]["identity"]),
       "MECHANICAL_GRID.json":js(o["mechanical_grid"]),
       "PROJECTED_ARRAYS.npz":npz(**o["projection"]["arrays"]),
       "AXIS_SEQUENCE.npz":npz(pointer_a=o["sequence"].pointer_a.numpy()),
       "ACTION_CHANNELS.npz":npz(role_ids=o["channels"]["role_ids"],role_known=o["channels"]["role_known"])}
    d=dict(status="PASS_PROJECTED_BINDING_CANDIDATE_ONLY",source_split="VAL",
           training_admission=False,projected_binding_sha256=o["binding_sha256"],
           projection_sha256=o["projection"]["binding_sha256"],
           files={k:hashlib.sha256(v).hexdigest() for k,v in f.items()})
    return d,f


def test_runtime_replay_permits_only_small_derived_numeric_drift():
    d,f=_retained(_case())
    replay=lambda c:verify_projected_f16_runtime_replay_v1(c,delivery=d,file_bytes=f)
    assert replay(_case())["passed"]
    r=replay(_case(1e-13))
    assert r["passed"] and r["retained_binding_sha256"]!=r["runtime_binding_sha256"]
    assert not r["measurements"]["ARRAY:reference_joints"]["exact"]
    assert not replay(_case(1e-5))["passed"]
    assert not replay(_case(parent=0))["passed"]
    assert not replay(_case(role=1))["passed"]
    f["PROJECTED_F16.json"]+=b" "
    assert not replay(_case())["passed"]


def test_source_profile_replay_only_allows_grid_measurement_roundoff():
    from copy import deepcopy
    from tools.truth_foundry.native_projected_f16_runtime_replay_v1 import verify_source_f16_runtime_profile_v1
    g=dict(source_surface_abs_max=.94,source_joint_abs_max=1.8,
        mechanical_joint_abs_max=.9,quantization_max_abs=.005,
        quantization_max_l2=.008,expansion=2,outside_source_joint_rows=[44,45])
    old=dict(source_purpose=dict(split="VAL"),model_executed=False,
        teacher_admission=False,training_admission=False,review_sha256="a"*64,
        channels=dict(axis="b"*64),mechanical_grid_binding=g,
        mechanical_grid_binding_sha256=digest_json(g))
    pin=digest_json(old)
    def verify(new):
        new["mechanical_grid_binding_sha256"]=digest_json(new["mechanical_grid_binding"])
        return verify_source_f16_runtime_profile_v1(
            dict(profile=new,profile_sha256=digest_json(new)),
            retained_profile=old,expected_profile_sha256=pin)
    new=deepcopy(old);new["mechanical_grid_binding"]["quantization_max_l2"]+=1e-15
    assert verify(new)["passed"]
    new["mechanical_grid_binding"]["quantization_max_l2"]+=1e-5
    assert not verify(new)["passed"]
    new=deepcopy(old);new["review_sha256"]="c"*64
    assert not verify(new)["passed"]
    new=deepcopy(old);new["mechanical_grid_binding"]["outside_source_joint_rows"]=[45]
    assert not verify(new)["passed"]
