"""Opt-in MARS physical-target bridge into the unchanged V181 residual codec.

Addresses in this lane name raw articulation rows and decoded material rows.
The caller predicts physical quantities in the generated base extent frame.
No source actor, oracle graph, fitting step or repair is consulted here.
"""
from __future__ import annotations
import torch
from .experts.axis.native_graph_first_candidate_v1 import native_graph_order_v1
from .native_addressed_residual_v181 import encode_residual_v181,axis_order181

FIELDS = {"bind_xyz", "bind_parameters", "translation", "rotation6d", "logscale",
          "output_origin_offset", "support_count", "support_raw", "support_weight"}

def _require(ok, reason):
    if not ok:
        raise ValueError("MARS_PHYSICAL_LANE_" + reason)

def explicit_parent_logits_v1(raw_z, parents, *, allow_forest=False):
    n=len(raw_z)
    _require(type(parents) in (tuple,list) and len(parents)==n and
             native_graph_order_v1(tuple(parents),allow_forest=allow_forest) is not None,
             "GRAPH")
    a=raw_z.new_full((n,n+1),-16.).float()
    i=torch.arange(n,device=raw_z.device)
    a[i,i]=-torch.inf
    a[i,torch.tensor([n if x==-1 else x for x in parents],device=raw_z.device)]=16.
    return a

def _extent(base):
    xyz=base["out"].xyz[0]
    s=(xyz.amax(0)-xyz.amin(0)).norm()
    _require(bool(torch.isfinite(s)) and bool(s>1e-5),"EXTENT")
    return s

def _tensor(x,shape,dtype,device,key):
    _require(isinstance(x,torch.Tensor) and x.shape==shape and x.dtype==dtype
             and x.device==device and bool(torch.isfinite(x).all()),key)
    return x

@torch.no_grad()
def materialize_physical_targets_v1(base,lane):
    """Validate sparse K4 support, reorder raw actions, realize physical units."""
    _require(type(lane) is dict and set(lane)==FIELDS,"FIELDS")
    n,j=base["skin"].shape
    dev=base["skin"].device
    order=axis_order181(base)
    extent=_extent(base)
    def f(name,shape):return _tensor(lane[name],shape,torch.float32,dev,name.upper())
    b=f("bind_parameters",(j,15))[order]
    r=f("rotation6d",(j,6))[order]
    # Reject invalid 6d bases before conversion; no invisible projection from collapse.
    for v in (b[:,3:9],r):
        a,q=v.split(3,-1);u=torch.nn.functional.normalize(a,dim=-1)
        orth=q-(u*q).sum(-1,keepdim=True)*u
        _require(bool((a.norm(dim=-1)>1e-5).all()) and
                 bool((orth.norm(dim=-1)>1e-5).all()),"ROTATION")
    count=_tensor(lane["support_count"],(n,),torch.long,dev,"COUNT")
    raw=_tensor(lane["support_raw"],(n,4),torch.long,dev,"RAW")
    w=f("support_weight",(n,4))
    active=torch.arange(4,device=dev)[None]<count[:,None]
    _require(bool(((count>=1)&(count<=4)&(count<=j)).all()),"COUNT_RANGE")
    _require(bool((((raw>=0)&(raw<j))|~active).all()) and
             bool(((raw==0)|active).all()),"RAW_RANGE")
    duplicate=(raw[:,:,None]==raw[:,None,:])&active[:,:,None]&active[:,None,:]
    _require(not bool((duplicate&~torch.eye(4,device=dev,dtype=torch.bool)[None]).any()),"RAW_DUPLICATE")
    _require(bool(((w>0)==active).all()) and bool((w>=0).all()) and
             torch.allclose(w.sum(-1),torch.ones_like(w[:,0]),atol=1e-6,rtol=0),"SIMPLEX")
    inv=torch.empty_like(order);inv[order]=torch.arange(j,device=dev)
    skin=torch.zeros_like(base["skin"]).scatter_add_(1,inv[raw],w)
    pose=dict(translation=f("translation",(j,3))[order]*extent,
              rotation6d=r,logscale=f("logscale",(j,3))[order],
              output_origin_offset=f("output_origin_offset",(3,))*extent)
    return dict(bind_xyz=f("bind_xyz",(n,3))*extent,
                bind_parameters=torch.cat((b[:,:3]*extent,b[:,3:]),-1),
                pose=pose,skin=skin)

@torch.no_grad()
def physical_lane_from_targets_v1(base, targets):
    """Teacher/evaluation only. No source identity is placed in the lane."""
    n,j=base["skin"].shape;order=axis_order181(base);s=_extent(base)
    w=targets["skin"];p=targets["pose"];b=targets["bind_parameters"]
    _require(w.shape==(n,j) and bool(torch.isfinite(w).all()) and bool((w>=0).all())
             and torch.allclose(w.sum(-1),torch.ones_like(w[:,0]),atol=1e-6,rtol=0),"TARGET_SIMPLEX")
    count=(w>0).sum(-1).long()
    _require(bool(((count>=1)&(count<=4)).all()),"TARGET_SUPPORT_K4")
    values,local=w.topk(4,dim=-1)
    active=torch.arange(4,device=w.device)[None]<count[:,None]
    raw=torch.where(active,order[local],0)
    inv=torch.empty_like(order);inv[order]=torch.arange(j,device=order.device)
    return dict(bind_xyz=targets["bind_xyz"].float()/s,
                bind_parameters=torch.cat((b[:,:3]/s,b[:,3:]),-1)[inv].float(),
                translation=(p["translation"][inv]/s).float(),rotation6d=p["rotation6d"][inv].float(),
                logscale=p["logscale"][inv].float(),output_origin_offset=(p["output_origin_offset"]/s).float(),
                support_count=count,support_raw=raw,support_weight=torch.where(active,values,0.).float())

@torch.no_grad()
def encode_physical_lane_v1(base,codec,lane):
    """Bridge only: convert predicted physical lane into context-correct V181 residual."""
    return encode_residual_v181(base,codec,materialize_physical_targets_v1(base,lane))

@torch.no_grad()
def decode_physical_lane_v1(model,codec,payload,lane,*,explicit_parents,expected_pins,limits):
    """Real opt-in expert replay, no historical residual or source packet."""
    from .native_addressed_codec_v181 import native_addressed_codec_pins_v181,decode_native_addressed_base_v181
    from .native_addressed_residual_v181 import decode_residual_v181
    _require(explicit_parents is not None and native_addressed_codec_pins_v181(model,codec)==expected_pins,"POLICY")
    base=decode_native_addressed_base_v181(model,payload,explicit_parents=explicit_parents,**limits)
    ext=encode_physical_lane_v1(base,codec,lane)
    d=decode_residual_v181(base,codec,ext)
    return {**d,"faces":base["faces"],"record_offsets":base["offsets"],"residual":ext,
            "compiler_admission":False,"training_admission":False,"generated_from_image":False}
