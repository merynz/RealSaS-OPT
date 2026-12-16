"""Explicit free-chart MIRA proposal consumer, not a learned latent producer."""
from dataclasses import dataclass
from hashlib import sha256
import json
import torch
from .native_face_layer_truth_v1 import tensor_sha256_v1
from .mira_native_dual_snapshot_v1 import native_dual_decoder_state_sha256_v1

SCHEMA="RealSaS.RSSvNext.NativeDualFreeChartProposal.v1"
CHART_FIELDS=("context","xyz","faces","joint_hidden","pivots","parents","joint_order")
CODE_FIELDS=("token_ids","vertex_latent","joint_latent")


def _digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _pin(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def free_chart_sha256_v1(chart,*,max_weights):
    if (type(chart) is not dict or set(chart)!=set(CHART_FIELDS)|{"adapter_sha256"}
            or not _pin(chart["adapter_sha256"]) or type(max_weights) is not int or max_weights<1
            or any(not isinstance(chart[k],torch.Tensor) for k in CHART_FIELDS)):
        raise ValueError("MIRA_FREE_CHART_FIELDS")
    xyz,piv=chart["xyz"],chart["pivots"]
    if xyz.ndim!=2 or piv.ndim!=2:
        raise ValueError("MIRA_FREE_CHART_SHAPE")
    v,j=len(xyz),len(piv)
    if not v or not j or v*j>max_weights:
        raise ValueError("MIRA_FREE_CHART_PAIR_BUDGET")
    f,h,b,p,o=(chart[k] for k in ("faces","context","joint_hidden","parents","joint_order"))
    if (xyz.shape!=(v,3) or piv.shape!=(j,3) or h.ndim!=2 or h.shape[0]!=v
            or b.ndim!=2 or b.shape[0]!=j or f.ndim!=2 or f.shape[1]!=3 or not len(f)
            or p.shape!=(j,) or o.shape!=(j,)
            or any(chart[k].device!=xyz.device for k in CHART_FIELDS)
            or any(chart[k].dtype!=torch.float32 or not bool(torch.isfinite(chart[k]).all())
                for k in ("context","xyz","joint_hidden","pivots"))
            or any(chart[k].dtype!=torch.long for k in ("faces","parents","joint_order"))
            or bool(((f<0)|(f>=v)).any()) or sorted(o.tolist())!=list(range(j))
            or any(not -1<=x<i for i,x in enumerate(p.tolist()))):
        raise ValueError("MIRA_FREE_CHART_ADDRESS")
    return _digest({"adapter_sha256":chart["adapter_sha256"],
                    **{k:tensor_sha256_v1(chart[k]) for k in CHART_FIELDS}})


@dataclass(frozen=True)
class NativeDualFreeChartProposalV1:
    chart_sha256:str
    checkpoint_sha256:str
    decoder_state_sha256:str
    token_ids:torch.Tensor
    vertex_latent:torch.Tensor
    joint_latent:torch.Tensor

    def sha256(self):
        return _digest(dict(schema=SCHEMA,chart_sha256=self.chart_sha256,
            checkpoint_sha256=self.checkpoint_sha256,decoder_state_sha256=self.decoder_state_sha256,
            **{k:tensor_sha256_v1(getattr(self,k)) for k in CODE_FIELDS}))


def bind_native_dual_free_chart_proposal_v1(mira,chart,*,checkpoint_sha256,
        token_ids,vertex_latent,joint_latent,max_weights):
    """Attach externally proposed codes to one precise generated chart.

    No source W or source ordinal is an input. The caller provides the codes;
    no assertion that FLOW, image conditioning or a learned producer made them.
    """
    if not _pin(checkpoint_sha256):
        raise ValueError("MIRA_FREE_PROPOSAL_CHECKPOINT")
    proposal=NativeDualFreeChartProposalV1(free_chart_sha256_v1(chart,max_weights=max_weights),
        checkpoint_sha256,native_dual_decoder_state_sha256_v1(mira),
        token_ids.detach().clone(),vertex_latent.detach().clone(),joint_latent.detach().clone())
    _validate_codes(mira,chart,proposal)
    return proposal


def _validate_codes(mira,chart,proposal):
    v,j=len(chart["xyz"]),len(chart["pivots"])
    ids,zv,zj=(getattr(proposal,k) for k in CODE_FIELDS)
    if (ids.shape!=(j,4) or ids.dtype!=torch.long or bool(((ids<0)|(ids>=len(mira.codebook))).any())
            or zv.shape!=(v,16) or zj.shape!=(j,16)
            or any(x.dtype!=torch.float32 or not bool(torch.isfinite(x).all()) for x in (zv,zj))
            or any(x.device!=chart["xyz"].device for x in (ids,zv,zj))):
        raise ValueError("MIRA_FREE_PROPOSAL_CODE_DOMAIN")


@torch.no_grad()
def decode_native_dual_free_chart_proposal_v1(mira,chart,proposal,*,trusted_checkpoint_sha256,max_weights):
    if (type(proposal) is not NativeDualFreeChartProposalV1 or not _pin(trusted_checkpoint_sha256)
            or proposal.checkpoint_sha256!=trusted_checkpoint_sha256
            or proposal.decoder_state_sha256!=native_dual_decoder_state_sha256_v1(mira)
            or proposal.chart_sha256!=free_chart_sha256_v1(chart,max_weights=max_weights)):
        raise ValueError("MIRA_FREE_PROPOSAL_PIN_DRIFT")
    _validate_codes(mira,chart,proposal)
    skin=mira.decode_native_dual_skin_v1(chart["context"],chart["xyz"],chart["joint_hidden"],
        chart["pivots"],tuple(chart["parents"].tolist()),proposal.token_ids,
        proposal.vertex_latent,proposal.joint_latent)
    if (skin.shape!=(len(chart["xyz"]),len(chart["pivots"])) or not bool(torch.isfinite(skin).all())
            or bool((skin<0).any()) or bool(((skin>0).sum(-1)>12).any())
            or not bool(torch.allclose(skin.sum(-1),torch.ones_like(skin[:,0]),atol=1e-6,rtol=0))):
        raise ValueError("MIRA_FREE_PROPOSAL_SKIN_DOMAIN")
    return skin
