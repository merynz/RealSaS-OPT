"""CPU engineering witnesses of actual owner transport; not a real actor run."""
from hashlib import sha256
from io import BytesIO
import numpy as np
import pytest
import torch

from models.rss_vnext.native_capacity_profile_v8 import make_busted_native_capacity_config_v8
from models.rss_vnext.unified_character_model import RSSvNextSkinCoupler
from models.rss_vnext.mira_native_dual_snapshot_v1 import (
    IDENTITY_FIELDS, FIELDS, seal_native_dual_snapshot_v1,
    read_native_dual_snapshot_v1, native_dual_decoder_state_sha256_v1,
)
from compiler.rss_vnext.core.rss_vnext_discrete_skin_replay_v1 import (
    replay_rss_vnext_native_dual_skin_snapshot_v1,
)
from compiler.realsas_compiler_core.types import QualificationError


def _digest(b):
    return sha256(b).hexdigest()


@pytest.fixture
def native_fit():
    torch.manual_seed(1345)
    cfg=make_busted_native_capacity_config_v8(native_dual_skin=True)
    mira=RSSvNextSkinCoupler(cfg).eval().requires_grad_(False)
    v,j=7,3
    x=torch.randn(1,v,3)
    h=torch.randn(1,v,cfg.iris.local_feature_dim)
    joint=torch.randn(1,j,cfg.control_hidden_dim)
    piv=torch.randn(j,3)
    parents=(-1,0,1)
    source=torch.tensor([[1.,0.,0.],[.4,.6,0.],[0.,1.,0.],[0.,.25,.75],
                         [0.,0.,1.],[.5,0.,.5],[.2,.3,.5]])
    weights,indices=source.topk(j,dim=-1)
    with torch.no_grad():
        fit=mira.native_dual_fit_v1(h,x,joint,piv,parents,source,indices,weights,torch.ones(1,v))
    identity={k:_digest(k.encode()) for k in IDENTITY_FIELDS}
    t=dict(context=h[0],xyz=x[0],joint_hidden=joint[0],pivots=piv,
        token_ids=fit["token_ids"][0],vertex_latent=fit["vertex_latent"],
        joint_latent=fit["joint_latent"],parents=torch.tensor(parents),
        faces=torch.tensor([[0,1,2],[1,2,3],[3,4,5],[0,5,6]]),
        vertex_rows=torch.tensor([17,3,52,8,21,1,9]),joint_rows=torch.arange(j),
        face_rows=torch.tensor([19,3,2,6]))
    result=dict(skin=fit["skin"],native_dual_snapshot_inputs=dict(identity=identity,tensors=t))
    checkpoint=_digest(b"test checkpoint")
    raw=seal_native_dual_snapshot_v1(mira,diagnostic_result=result,
        checkpoint_sha256=checkpoint,max_weights=v*j)
    pins=dict(trusted_snapshot_sha256=_digest(raw),trusted_checkpoint_sha256=checkpoint,
              expected_identity=identity,max_weights=v*j)
    return mira,result,raw,pins


def test_persistent_fit_replay_source_free_and_exact_support(native_fit,monkeypatch):
    mira,fit,raw,pins=native_fit
    manifest,t=read_native_dual_snapshot_v1(raw,**pins)
    assert set(t)==FIELDS
    assert set(t.keys()).isdisjoint({"skin","weights","target","source_skin"})
    assert manifest["decoder_state_sha256"]==native_dual_decoder_state_sha256_v1(mira)
    assert t["vertex_rows"].tolist()==[17,3,52,8,21,1,9]
    assert t["vertex_latent"].shape==(7,16) and t["joint_latent"].shape==(3,16)
    def forbidden(*a,**k):
        raise AssertionError("source encoder called")
    monkeypatch.setattr(mira,"native_dual_fit_v1",forbidden)
    monkeypatch.setattr(mira.native_dual_relation,"fit",forbidden)
    receipt,skin=replay_rss_vnext_native_dual_skin_snapshot_v1(decoder=mira,snapshot_bytes=raw,**pins)
    assert torch.equal(skin>0,fit["skin"][0]>0)
    assert torch.allclose(skin,fit["skin"][0],atol=5e-5,rtol=0)
    assert receipt["exact_fit_support"] and not receipt["skin_admission"]
    assert not receipt["generated_latents"] and not receipt["compiler_admission"]


def test_archive_pins_address_tamper_decoder_and_pair_budget(native_fit):
    mira,fit,raw,pins=native_fit
    def replay(b=raw,**overrides):
        return replay_rss_vnext_native_dual_skin_snapshot_v1(
            decoder=mira,snapshot_bytes=b,**{**pins,**overrides})
    with pytest.raises(QualificationError,match="ARCHIVE_PIN"):
        replay(raw+b"x")
    with pytest.raises(QualificationError,match="MANIFEST_PIN"):
        replay(trusted_checkpoint_sha256="0"*64)
    with pytest.raises(QualificationError,match="MANIFEST_PIN"):
        replay(expected_identity={**pins["expected_identity"],"sequence_sha256":"0"*64})
    with pytest.raises(QualificationError,match="PAIR_BUDGET"):
        replay(max_weights=20)
    # Even a rehashed archive cannot silently reorder the indexed latent rows
    # relative to its manifest.
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        a={k:z[k].copy() for k in z.files}
    a["vertex_latent"]=a["vertex_latent"][::-1].copy()
    buf=BytesIO()
    np.savez(buf,**a)
    b=buf.getvalue()
    with pytest.raises(QualificationError,match="TENSOR_DRIFT"):
        replay(b,trusted_snapshot_sha256=_digest(b))
    with torch.no_grad():
        next(mira.native_dual_relation.parameters()).add_(.01)
    with pytest.raises(QualificationError,match="DECODER_STATE_DRIFT"):
        replay()
