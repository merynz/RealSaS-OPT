"""Engineering witnesses of exact free address/typed bank join, not actor quality."""
from hashlib import sha256
from io import BytesIO
import json
import numpy as np
import pytest
import torch

from models.rss_vnext.native_dual_coupled_stationary_v1 import (
    audit_free_native_dual_addresses_v1, _load_coupled, _limits,
)
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.native_capacity_profile_v8 import make_busted_native_capacity_config_v8
from models.rss_vnext.unified_character_model import RSSvNextSkinCoupler


def _addresses():
    # Distinct native row, record slot, and free causal joint orders.
    t=dict(xyz=torch.randn(4,3),pivots=torch.randn(4,3),
        faces=torch.tensor([[0,1,2],[0,2,3]]),parents=torch.tensor([-1,-1,0,1]))
    a=dict(cells=torch.tensor([[3,2,-1],[3,2,-1]]),surface_codes=torch.randn(2,8),
        articulation=torch.randn(1,4,12),record_offsets=torch.tensor([0,2,4]),
        flat_to_native=torch.tensor([2,0,3,1]),oriented_faces=torch.tensor([[0,1,3],[0,2,1]]))
    g=dict(native_parents=(-1,-1,0,1),order=(0,2,1,3),causal_parents=(-1,0,-1,2))
    return a,t,g


def test_exact_native_address_join_distinguishes_wrong_graph_and_winding():
    a,t,g=_addresses()
    def audit(**kwargs):
        return audit_free_native_dual_addresses_v1(a,t,**{
            **dict(free_offsets=a["record_offsets"],free_faces=a["oriented_faces"],graph_identity=g),
            **kwargs})
    vi,ji,p=audit()
    assert vi.tolist()==[2,0,3,1]
    assert ji.tolist()==[0,2,1,3] and p==(-1,0,-1,2)
    with pytest.raises(ValueError,match="FREE_COUNT_HOLD"):
        audit(free_offsets=torch.tensor([0,1,4]))
    with pytest.raises(ValueError,match="FREE_FACE_HOLD"):
        audit(free_faces=a["oriented_faces"][:,[0,2,1]])
    with pytest.raises(ValueError,match="FREE_GRAPH_HOLD"):
        audit(graph_identity={**g,"native_parents":(-1,-1,1,0)})
    with pytest.raises(ValueError,match="FREE_PARENT_ORDER"):
        audit(graph_identity={**g,"causal_parents":(-1,0,-1,0)})
    with pytest.raises(ValueError,match="FREE_JOINT_PERMUTATION"):
        audit(graph_identity={**g,"order":(0,2,2,3)})
    with pytest.raises(ValueError,match="SOURCE_FACE_JOIN"):
        audit_free_native_dual_addresses_v1({**a,"oriented_faces":a["oriented_faces"][:,[0,2,1]]},t,
            free_offsets=a["record_offsets"],free_faces=a["oriented_faces"],graph_identity=g)


def test_coupled_archive_bytes_and_tensor_identity_are_independent():
    a,t,_=_addresses()
    header=dict(schema="test",checkpoint_sha256="a"*64)
    manifest={**header,"tensor_sha256":{k:tensor_sha256_v1(x) for k,x in a.items()}}
    def pack(arrays):
        b=BytesIO()
        np.savez(b,manifest=np.frombuffer(json.dumps(manifest).encode(),dtype=np.uint8),
                 **{k:x.numpy() for k,x in arrays.items()})
        return b.getvalue()
    b=pack(a)
    def load(raw,digest):
        return _load_coupled(raw,trusted_target_sha256=digest,expected_manifest=header,t=t)
    good=load(b,sha256(b).hexdigest())
    assert all(torch.equal(good[k],x) for k,x in a.items())
    tampered=pack({**a,"surface_codes":a["surface_codes"]+1})
    with pytest.raises(ValueError,match="ARCHIVE_PIN"):
        load(tampered,sha256(b).hexdigest())
    with pytest.raises(ValueError,match="MANIFEST_PIN"):
        load(tampered,sha256(tampered).hexdigest())
    with pytest.raises(ValueError,match="LIMIT_POLICY"):
        _limits(dict(max_vertex_error=.01,max_pivot_error=.01,max_skin_abs_error=.01,max_skin_tv_error=2))


def test_actual_mira_replay_with_both_address_permutations():
    # This is an algebraic replay witness, not a learned free-graph result.
    torch.manual_seed(1346)
    a,t,g=_addresses()
    vi,ji,parents=audit_free_native_dual_addresses_v1(a,t,
        free_offsets=a["record_offsets"],free_faces=a["oriented_faces"],graph_identity=g)
    cfg=make_busted_native_capacity_config_v8(native_dual_skin=True)
    mira=RSSvNextSkinCoupler(cfg).eval().requires_grad_(False)
    xyz,piv=t["xyz"],t["pivots"]
    h=torch.randn(4,cfg.iris.local_feature_dim)
    j=torch.randn(4,cfg.control_hidden_dim)
    fsq=torch.randint(len(mira.codebook),(4,4))
    zv,zj=torch.randn(4,16),torch.randn(4,16)
    with torch.no_grad():
        w=mira.decode_native_dual_skin_v1(h,xyz,j,piv,tuple(t["parents"].tolist()),fsq,zv,zj)
        after=mira.decode_native_dual_skin_v1(h[vi],xyz[vi],j[ji],piv[ji],parents,fsq[ji],zv[vi],zj[ji])
    assert torch.equal(after>0,w[vi][:,ji]>0)
    assert torch.allclose(after,w[vi][:,ji],atol=5e-5,rtol=0)


def test_mutable_training_result_cannot_seal_coupled_target(monkeypatch):
    from models.rss_vnext import native_dual_coupled_stationary_v1 as owner
    monkeypatch.setattr(owner,"_frozen_pin",lambda model:{"frozen_native_state_sha256":"f"*64})
    with pytest.raises(ValueError,match="STATIONARY_CAPTURE_PIN"):
        owner.seal_native_dual_coupled_target_v1(object(),diagnostic_result={},
            snapshot_bytes=b"",trusted_snapshot_sha256="a"*64,
            trusted_checkpoint_sha256="b"*64,expected_identity={},max_weights=20)
