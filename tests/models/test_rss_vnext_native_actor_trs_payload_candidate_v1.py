import numpy as np
import pytest
import torch
from tools.truth_foundry.native_actor_topology_domain_candidate_v1 import actor_topology_domain_v1
from tools.truth_foundry.native_actor_trs_payload_candidate_v1 import _samples,_slice_reference
from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceGeometryCandidateV1


def test_scope_sample_and_motion_address_replay():
    f=np.array([[0,1,2],[3,4,5],[0,2,6]],np.int64)
    d=actor_topology_domain_v1(f,7,np.array([0,2],np.int64))
    d["domain_sha256"]="a"*64
    sf=np.array([2,1,0,2,1],np.int64)
    b=np.tile(np.array([.25,.25,.5],np.float32),(5,1))
    m=np.array([True,True,False,True,True])
    rows,ids,beta,mask,pin=_samples(d,sf,b,m)
    assert rows.tolist()==[0,2,3] and ids.tolist()==[1,0,1]
    assert mask.tolist()==[True,False,True]
    np.testing.assert_array_equal(d["native_face_ids"][ids],sf[rows])
    t=dict(bind_xyz=torch.arange(21,dtype=torch.float64).reshape(7,3),
        reference_xyz=torch.arange(21,dtype=torch.float64).reshape(7,3)+1,
        skin=torch.ones(7,2)/2,reference_pose={"translation":torch.zeros(2,3)},
        reference_joints=torch.zeros(2,3),faces=torch.tensor(f))
    out=_slice_reference(t,d,torch.device("cpu"))
    assert out["bind_xyz"].shape==(4,3) and out["skin"].shape==(4,2)
    assert out["reference_joints"] is t["reference_joints"]
    torch.testing.assert_close(out["reference_pose"]["reference_xyz"],t["reference_xyz"][[0,1,2,6]])
    assert t["bind_xyz"].shape==(7,3)
    with pytest.raises(ValueError,match="ACTOR_SAMPLE_HOLD"):
        _samples(d,sf,b,np.zeros(5,bool))


def test_witness_digest_cannot_silently_relabel_scope():
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    args=(x,torch.tensor([[0,1,2]]),torch.tensor([0]),torch.tensor([0]),
        torch.tensor([[.25,.25,.5]]),"a"*64,"b"*64)
    full=NativeFaceGeometryCandidateV1(*args)
    scoped=NativeFaceGeometryCandidateV1(*args,"c"*64)
    assert full.receipt_sha256()!=scoped.receipt_sha256()
    torch.testing.assert_close(full.replay_geometry_v1()[0],scoped.replay_geometry_v1()[0])
    with pytest.raises(ValueError,match="GEOMETRY_CANDIDATE_DOMAIN"):
        NativeFaceGeometryCandidateV1(*args,"bad").replay_geometry_v1()
