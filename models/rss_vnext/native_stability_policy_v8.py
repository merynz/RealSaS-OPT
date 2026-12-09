"""Explicit experimental native optimization policy; not source authority.

Keep the exact cycle value and forward mechanics. Bound its auxiliary
gradient by the primary supervision norm, per existing exact owner. Remove
only the opposing component against the aggregate primary direction.
No assertion that every individual primary loss improves under AdamW.
"""
from dataclasses import dataclass,asdict
from math import isfinite
import torch

@dataclass(frozen=True)
class NativeStabilityPolicyV8:
    warmup_steps:int=8
    ramp_steps:int=24
    max_cycle_ratio:float=.5
    basis_backward_floor:float=.25
    basis_vjp_mode:str="LEGACY_SURROGATE_V1"

    def identity(self):
        if (type(self.warmup_steps) is not int or self.warmup_steps<0
                or type(self.ramp_steps) is not int or self.ramp_steps<1
                or type(self.max_cycle_ratio) not in (int,float)
                or not isfinite(self.max_cycle_ratio) or not 0<self.max_cycle_ratio<=1
                or type(self.basis_backward_floor) not in (int,float)
                or not isfinite(self.basis_backward_floor) or not 0<self.basis_backward_floor<=1
                or self.basis_vjp_mode not in ("LEGACY_SURROGATE_V1","TANGENT_DAMPED_V2")):
            raise ValueError("NATIVE_STABILITY_POLICY_DOMAIN")
        fields=asdict(self)
        # Preserve the V5.6.1 checkpoint identity; V2 is a new policy.
        if self.basis_vjp_mode=="LEGACY_SURROGATE_V1":fields.pop("basis_vjp_mode")
        return dict(schema="BUSTED.NativeStabilityPolicy.v8",**fields,diagnostic_only=True)

    def ratio(self,step):
        self.identity()
        if type(step) is not int or step<0:raise ValueError("NATIVE_STABILITY_STEP_DOMAIN")
        return self.max_cycle_ratio*max(0.,min(1.,(step-self.warmup_steps+1)/self.ramp_steps))

def _bounded_normalize(x,floor):
    # Exact forward (same normalization as the existing basis owner).
    # Surrogate VJP with denominator floor. This is intentionally not the
    # true derivative near degeneracy. Direct FRAME supervision is untouched.
    norm=x.norm(dim=-1,keepdim=True)
    exact=torch.nn.functional.normalize(x,dim=-1,eps=1e-8)
    surrogate=x/norm.clamp_min(floor)
    return exact.detach()+(surrogate-surrogate.detach())

def _tangent_damped_normalize_v2(x,floor):
    # Scale the true normalization Jacobian, not the input denominator.
    # For ||x||>eps, J=(I-uu^T)/||x||. Detached scaling preserves its
    # radial null space and caps the local operator norm by 1/floor.
    exact=torch.nn.functional.normalize(x,dim=-1,eps=1e-8)
    scale=(x.detach().norm(dim=-1,keepdim=True)/floor).clamp(max=1.)
    return exact.detach()+(exact-exact.detach())*scale

def cycle_basis6d_v8(x,*,floor,mode="LEGACY_SURROGATE_V1"):
    if (x.shape[-1]!=6 or not bool(torch.isfinite(x).all())
            or type(floor) not in (float,int) or not 0<floor<=1):
        raise ValueError("NATIVE_CYCLE_BASIS_DOMAIN")
    if mode not in ("LEGACY_SURROGATE_V1","TANGENT_DAMPED_V2"):
        raise ValueError("NATIVE_CYCLE_BASIS_MODE")
    normalize=_bounded_normalize if mode=="LEGACY_SURROGATE_V1" else _tangent_damped_normalize_v2
    a,b=x.split(3,-1)
    u=normalize(a,floor)
    residual=b-(u*b).sum(-1,keepdim=True)*u
    v=normalize(residual,floor)
    r=torch.stack((u,v,torch.cross(u,v,dim=-1)),-1)
    # A truly degenerate frame is not repaired or accepted as SO(3).
    if not bool(torch.isfinite(r).all()):raise ValueError("NATIVE_CYCLE_BASIS_NONFINITE")
    return r

@torch.no_grad()
def basis_condition_v8(x):
    a,b=x.detach().float().split(3,-1)
    u=torch.nn.functional.normalize(a,dim=-1,eps=1e-8)
    n=a.norm(dim=-1);m=(b-(u*b).sum(-1,keepdim=True)*u).norm(dim=-1)
    def stats(t):return dict(min=float(t.min()),median=float(t.median()),max=float(t.max()))
    return dict(first_norm=stats(n),orthogonal_residual_norm=stats(m),
        near_degenerate_count=int(((n<1e-8)|(m<1e-8)).sum()))

def route_cycle_gradients_v8(named,primary,cycle,*,ratio):
    """One aggregate primary vs auxiliary gradient pair per exact owner.

    No full parameter-vector concatenation. A cycle-only owner receives no
    auxiliary update until a primary direction exists; reported explicitly.
    Projection and bound are before global clip and AdamW preconditioning.
    """
    from .training_gradient_interference_v1 import _exact_owner
    if not 0<=ratio<=1 or len(named)!=len(primary) or len(primary)!=len(cycle):
        raise ValueError("NATIVE_CYCLE_ROUTING_DOMAIN")
    groups={}
    for i,((name,p),a,b) in enumerate(zip(named,primary,cycle)):
        if any(g is not None and (g.shape!=p.shape or not bool(torch.isfinite(g).all())) for g in (a,b)):
            raise ValueError("NATIVE_CYCLE_GRADIENT_DOMAIN")
        groups.setdefault(_exact_owner(name),[]).append(i)
    out=list(primary);report={}
    def dot(a,b):
        if a is None or b is None:return 0.
        return float((a.reshape(-1)*b.reshape(-1)).sum(dtype=torch.float64))
    for owner,ids in groups.items():
        aa=sum(dot(primary[i],primary[i]) for i in ids)
        bb=sum(dot(cycle[i],cycle[i]) for i in ids)
        ab=sum(dot(primary[i],cycle[i]) for i in ids)
        proj=min(0.,ab/aa) if aa>0 else 0.
        # ||b - proj*a||^2 after removing adverse component.
        corrected=max(0.,bb-2*proj*ab+proj*proj*aa)
        scale=min(1.,ratio*(aa/corrected)**.5) if aa>0 and corrected>0 else 0.
        for i in ids:
            a,b=primary[i],cycle[i]
            if a is None and b is None:continue
            if scale==0.:
                out[i]=a
                continue
            if a is None:out[i]=b*scale
            elif b is None:out[i]=a*(1.-scale*proj)
            else:out[i]=a+b*scale-a*(scale*proj)
        report[owner]=dict(primary_norm=aa**.5,cycle_norm=bb**.5,
            cosine=ab/(aa*bb)**.5 if aa>0 and bb>0 else None,
            projection_coefficient=proj,cycle_scale=scale,
            routed_cycle_norm=scale*corrected**.5,
            cycle_only_suppressed=aa==0 and bb>0)
    return tuple(out),report

def native_stability_gradients_v8(named,result,weights,policy,step):
    policy.identity()
    terms=result["terms"]
    if "reference_cycle" not in terms:raise ValueError("NATIVE_STABILITY_CANONICAL_CYCLE_REQUIRED")
    params=tuple(p for _,p in named)
    primary=sum(getattr(weights,k)*v for k,v in terms.items() if k!="reference_cycle")
    cycle=weights.reference_cycle*terms["reference_cycle"]
    a=torch.autograd.grad(primary,params,retain_graph=True,allow_unused=True)
    b=torch.autograd.grad(cycle,params,allow_unused=True)
    grads,owners=route_cycle_gradients_v8(named,a,b,ratio=policy.ratio(step))
    return grads,dict(policy=policy.identity(),step=step,cycle_ratio=policy.ratio(step),
        primary_loss=float(primary.detach()),full_cycle_loss=float(cycle.detach()),owners=owners,
        objective_value_unchanged=True,optimizer_direction_modified=True)
