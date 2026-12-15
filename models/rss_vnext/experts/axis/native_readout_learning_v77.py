"""V77 actual linear-head learning candidate; no actor-specific weights.

Full native loss differentiates through these heads into upstream owners.
Only their parameter updates use the detached, current direct design.
"""
import math
from .native_post_graph_role_v81 import ROLE_HEAD,POLICY_V81
import torch
from torch import nn

POLICY="V77_DIRECT_DAMPED_STATELESS_SGD_V1"
ETA=.25
DAMP=1.e-6
HEADS=("axis.native_local_trs_head","axis.native_origin_head",
       "tessa.material_domain.record_bind_relation.joint")


def native_readout_heads_v77(model):
    heads=tuple(model.get_submodule(n) for n in HEADS)
    if any(type(h) is not nn.Linear or h.bias is None for h in heads):
        raise ValueError("V77_ACTUAL_LINEAR_HEAD_REQUIRED")
    if tuple(h.out_features for h in heads)!=(12,3,15):
        raise ValueError("V77_READOUT_WIDTH_DRIFT")
    return heads


def native_readout_inputs_v77(model,joint_h,bind_h,pivots,pose_target,bind_target):
    """Fit-only target assembly, on the actual forward's indexed joint domain."""
    heads=native_readout_heads_v77(model)
    j=len(joint_h)
    if (joint_h.shape!=(j,heads[0].in_features) or not j
            or joint_h.shape[1]!=heads[1].in_features
            or bind_h.shape!=(j,heads[2].in_features) or pivots.shape!=(j,3)
            or bind_target.shape!=(j,15)
            or any(pose_target[k].shape!=(j,d) for k,d in
                   (("translation",3),("rotation6d",6),("logscale",3)))
            or pose_target["output_origin_offset"].shape!=(3,)):
        raise ValueError("V77_DIRECT_TARGET_ADDRESS")
    def source_fp32(x):
        # Exact same FP32 chart used by actual mechanics losses. The CPU
        # projection may preserve FP64 source arrays; do not reject those or
        # accidentally perform pivot subtraction in a different precision.
        if (not x.is_floating_point() or x.dtype not in (torch.float32,torch.float64)
                or x.device!=joint_h.device or not bool(torch.isfinite(x).all())):
            raise ValueError("V77_DIRECT_SOURCE_DOMAIN")
        y=x.detach().float()
        if not bool(torch.isfinite(y).all()):
            raise ValueError("V77_DIRECT_SOURCE_DOMAIN")
        return y
    pose=torch.cat([source_fp32(pose_target[k]) for k in ("translation","rotation6d","logscale")],-1)
    bind=source_fp32(bind_target)
    bind=torch.cat((bind[:,:3]-source_fp32(pivots),bind[:,3:]),-1)
    return tuple((x.detach(),y.detach()) for x,y in (
        (joint_h,pose),(joint_h.mean(0,keepdim=True),source_fp32(pose_target["output_origin_offset"])[None]),
        (bind_h,bind)))


def direct_damped_gradient_v77(head,features,target):
    """Actual autograd on the direct loss, no analytic target-to-weight solve."""
    if (type(head) is not nn.Linear or head.bias is None or
            features.ndim!=2 or not len(features) or features.shape[1]!=head.in_features
            or target.shape!=(len(features),head.out_features)
            or any(x.dtype!=torch.float32 or x.device!=head.weight.device
                   or not bool(torch.isfinite(x).all()) for x in (features,target,head.weight,head.bias))
            or not head.weight.requires_grad or not head.bias.requires_grad):
        raise ValueError("V77_FP32_DIRECT_DOMAIN")
    h=features.detach();t=target.detach()
    with torch.enable_grad(), torch.autocast(device_type=h.device.type,enabled=False):
        loss=.5*(head(h)-t).square().sum()
        gw,gb=torch.autograd.grad(loss,(head.weight,head.bias))
    with torch.no_grad():
        a=torch.cat((h.double(),torch.ones_like(h[:,:1],dtype=torch.float64)),dim=-1)
        _,s,vh=torch.linalg.svd(a,full_matrices=False)
        g=torch.cat((gw.T,gb[None]),dim=0).double()
        damp=DAMP*s[0].square()
        direction=vh.T@((vh@g)/(s.square()+damp)[:,None])
        dw=direction[:-1].T.to(gw).contiguous()
        db=direction[-1].to(gb).contiguous()
        if not bool(torch.isfinite(direction).all() and torch.isfinite(dw).all() and torch.isfinite(db).all()):
            raise ValueError("V77_NONFINITE_DIRECTION")
        report=dict(direct_half_sum_squared=float(loss.detach()),
            direct_gradient_norm=float(g.norm()),preconditioned_gradient_norm=float(direction.norm()),
            feature_rows=len(a),feature_columns=a.shape[1],damping=float(damp),
            largest_singular_value=float(s[0]),smallest_returned_singular_value=float(s[-1]))
    return dw,db,report


class NativeAxisV77AdamW(torch.optim.AdamW):
    """Disjoint parameter groups in one opt-in optimizer; fresh native stage.

    AdamW for ordinary parameters; V77 direct preconditioned plain SGD for
    six tensors (optionally eight with the V81 graph-first role head).
    No stale basis, head Adam moments or weight decay.
    """
    def __init__(self,model,*,lr=1.e-4,betas=(.9,.999),eps=1.e-8,weight_decay=.01,
                 post_graph_role_v81=False):
        if type(post_graph_role_v81) is not bool:
            raise ValueError("V81_POST_GRAPH_ROLE_POLICY")
        self.post_graph_role_v81=post_graph_role_v81
        self.heads=native_readout_heads_v77(model)
        self.head_names=HEADS
        if self.post_graph_role_v81:
            role=model.get_submodule(ROLE_HEAD)
            if (not getattr(model.axis.config,"factorized_native_graph",False)
                    or type(role) is not nn.Linear or role.bias is None
                    or role.in_features!=self.heads[0].in_features):
                raise ValueError("V81_POST_GRAPH_ROLE_OWNER_REQUIRED")
            self.heads+= (role,)
            self.head_names+= (ROLE_HEAD,)
        hp=tuple(p for h in self.heads for p in (h.weight,h.bias))
        ids={id(p) for p in hp}
        if len(ids)!=2*len(self.heads) or any(not p.requires_grad for p in hp):
            raise ValueError("V77_HEAD_SCOPE")
        other=[p for p in model.parameters() if p.requires_grad and id(p) not in ids]
        if not other:
            raise ValueError("V77_ORDINARY_SCOPE_EMPTY")
        super().__init__([{"params":other,"v77_readout":False},
            {"params":list(hp),"v77_readout":True,"lr":ETA,"weight_decay":0.,
             **({"role_readout_policy":POLICY_V81} if self.post_graph_role_v81 else {})}],
            lr=lr,betas=betas,eps=eps,weight_decay=weight_decay,foreach=False,fused=False)
        self._head_ids=tuple(id(p) for p in hp)
        self._prepared=None
        self.last_report=None

    def owns_readouts(self,model):
        expected=native_readout_heads_v77(model)
        if self.post_graph_role_v81:
            expected+=(model.get_submodule(ROLE_HEAD),)
            if not getattr(model.axis.config,"factorized_native_graph",False):
                return False
        return len(expected)==len(self.heads) and all(a is b for a,b in zip(self.heads,expected))

    def _groups_v77(self):
        if len(self.param_groups)!=2:
            raise ValueError("V77_GROUP_DRIFT")
        a,b=self.param_groups
        if (a.get("v77_readout") is not False or b.get("v77_readout") is not True
                or b["lr"]!=ETA or b["weight_decay"]!=0.
                or b.get("role_readout_policy")!=(POLICY_V81 if self.post_graph_role_v81 else None)
                or tuple(id(p) for p in b["params"])!=self._head_ids
                or any(id(p) in self._head_ids for p in a["params"])
                or any(p in self.state for p in b["params"])):
            raise ValueError("V77_GROUP_DRIFT")
        return a,b

    def ordinary_parameters(self):
        return tuple(self._groups_v77()[0]["params"])

    def zero_grad(self,set_to_none=True):
        self._prepared=None
        return super().zero_grad(set_to_none=set_to_none)

    def prepare_direct(self,inputs,*,role_inputs=None):
        _,b=self._groups_v77()
        self._prepared=None
        if not isinstance(inputs,tuple) or len(inputs)!=3:
            raise ValueError("V77_DIRECT_INPUTS_REQUIRED")
        if self.post_graph_role_v81:
            inputs=inputs+(role_inputs,)
        elif role_inputs is not None:
            raise ValueError("V81_POST_GRAPH_ROLE_POLICY")
        directions=[];report={}
        for name,head,design in zip(self.head_names,self.heads,inputs):
            raw=(head.weight.grad,head.bias.grad)
            if name==ROLE_HEAD and design is None:
                # No reviewed positive on this actor: no fake null target,
                # connected-zero gradient, momentum or decay update.
                if any(g is not None for g in raw):
                    raise ValueError("V81_UNREVIEWED_ROLE_GRADIENT")
                directions.extend((None,None))
                report[name]={"feature_rows":0,"status":"SKIP_NO_REVIEWED_POSITIVE"}
                continue
            if (not isinstance(design,tuple) or len(design)!=2
                    or any(g is None or not bool(torch.isfinite(g).all()) for g in raw)):
                raise ValueError("V77_FULL_NATIVE_GRADIENT_DISCONNECTED")
            dw,db,row=direct_damped_gradient_v77(head,*design)
            row["original_full_native_gradient_norm"]=math.hypot(*(float(g.detach().norm()) for g in raw))
            directions.extend((dw,db));report[name]=row
        for p,g in zip(b["params"],directions):
            p.grad=g
        self._prepared=(self._prepared_identity(b),report)

    @staticmethod
    def _prepared_identity(group):
        return tuple((p._version,None if p.grad is None else id(p.grad),
                      None if p.grad is None else p.grad._version) for p in group["params"])

    @torch.no_grad()
    def step(self,closure=None):
        a,b=self._groups_v77()
        if (closure is not None or self._prepared is None
                or self._prepared[0]!=self._prepared_identity(b)
                or any(p.grad is None for p in b["params"][:6])):
            raise ValueError("V77_FRESH_DIRECT_GRADIENT_REQUIRED")
        _,report=self._prepared
        self._prepared=None
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in b["params"]):
            raise ValueError("V77_DIRECT_GRADIENT_INVALID")
        new=[None if p.grad is None else p-ETA*p.grad for p in b["params"]]
        if any(p is not None and not bool(torch.isfinite(p).all()) for p in new):
            raise ValueError("V77_NONFINITE_UPDATE")
        groups=self.param_groups
        try:
            self.param_groups=[a]
            super().step()
        finally:
            self.param_groups=groups
        for p,value in zip(b["params"],new):
            if value is not None:
                p.copy_(value)
        self.last_report=report


