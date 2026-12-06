"""Nested render membership independent of physical SLR."""
import torch

def retained_render_mass_v8(logits,level):
    if (not isinstance(logits,torch.Tensor) or logits.ndim<1 or logits.shape[-1]!=3
            or not logits.is_floating_point() or not bool(torch.isfinite(logits).all())
            or type(level) is not int or not 0<=level<=2):
        raise ValueError("V8_RENDER_MEMBERSHIP_DOMAIN")
    if level==0:return torch.ones_like(logits[...,0],dtype=torch.float32)
    return logits.float().softmax(-1)[...,level:].sum(-1).clamp(0.,1.)


# Direct loss-side native surface evidence. H is spatial, not a material
# address space. Keep the native IDs in the receipt; do not teach mutually
# impossible point labels when two native faces share the same query XYZ.
from dataclasses import dataclass
from .native_face_layer_truth_v1 import tensor_sha256_v1

POINT_POLICY="NATIVE_REFERENCE_FACE_CENTROID_INTERVAL_AREA_V8_1"


@dataclass(frozen=True)
class MembershipPointTargetsV8:
    grid_xyz:torch.Tensor
    bounds:torch.Tensor
    area:torch.Tensor
    source_face_ids:torch.Tensor
    render_plan_sha256:str
    reference_program_sha256:str
    grid_adapter_sha256:str
    source_witness_sha256:str

    def validate(self):
        x,b,a,f=self.grid_xyz,self.bounds,self.area,self.source_face_ids
        n=len(x)
        if (x.shape!=(n,3) or x.dtype!=torch.float32 or not 0<n<=524288
            or b.shape!=(n,2) or b.dtype!=torch.long or a.shape!=(n,) or a.dtype!=torch.float64
            or f.shape!=(n,) or f.dtype!=torch.long
            or any(t.device!=x.device or t.requires_grad for t in (x,b,a,f))
            or not bool(torch.isfinite(x).all() and torch.isfinite(a).all())
            or bool((x.abs()>1).any() or (a<=0).any() or (f<0).any()
                    or (b<0).any() or (b>2).any() or (b[:,0]>b[:,1]).any())
            or (n>1 and not bool((f[1:]>f[:-1]).all()))
            or any(type(v) is not str or len(v)!=64 or any(c not in "0123456789abcdef" for c in v)
                   for v in (self.render_plan_sha256,self.reference_program_sha256,
                             self.grid_adapter_sha256,self.source_witness_sha256))):
            raise ValueError("V8_MEMBERSHIP_POINT_DOMAIN")
        return x,b,a,f

    def support(self):
        x,b,a,_=self.validate()
        # Compare the ACTUAL FP32 addresses supplied to IRIS. Intersect
        # interval constraints within each exact spatial collision group.
        # A contradiction withholds the group, not an arbitrary winning face.
        keys,inv=torch.unique(x,dim=0,return_inverse=True)
        lo=torch.zeros(len(keys),device=x.device,dtype=torch.long)
        hi=torch.full_like(lo,2)
        lo.scatter_reduce_(0,inv,b[:,0],reduce="amax",include_self=True)
        hi.scatter_reduce_(0,inv,b[:,1],reduce="amin",include_self=True)
        conflict=lo[inv]>hi[inv]
        known=(b[:,0]>0)|(b[:,1]<2)
        return known&~conflict,conflict

    def receipt_fields(self):
        x,b,a,f=self.validate()
        m,c=self.support()
        return dict(policy=POINT_POLICY,render_plan_sha256=self.render_plan_sha256,
            reference_program_sha256=self.reference_program_sha256,grid_adapter_sha256=self.grid_adapter_sha256,
            source_witness_sha256=self.source_witness_sha256,
            xyz_sha256=tensor_sha256_v1(x),bounds_sha256=tensor_sha256_v1(b),
            area_sha256=tensor_sha256_v1(a),face_ids_sha256=tensor_sha256_v1(f),
            support_sha256=tensor_sha256_v1(m),conflict_sha256=tensor_sha256_v1(c),
            reviewed_area_fraction=float(a[m].sum()/a.sum()),
            conflicting_area_fraction=float(a[c].sum()/a.sum()))


def interval_membership_nll_v8(logits,bounds):
    if (logits.ndim!=2 or logits.shape[-1]!=3 or bounds.shape!=(len(logits),2)
        or bounds.dtype!=torch.long or bounds.device!=logits.device
        or not logits.is_floating_point() or not bool(torch.isfinite(logits).all())
        or bool((bounds<0).any() or (bounds>2).any() or (bounds[:,0]>bounds[:,1]).any())):
        raise ValueError("V8_MEMBERSHIP_INTERVAL_DOMAIN")
    k=torch.arange(3,device=logits.device)
    allowed=(bounds[:,0,None]<=k)&(k<=bounds[:,1,None])
    z=logits.float()
    return torch.logsumexp(z,-1)-torch.logsumexp(z.masked_fill(~allowed,-torch.inf),-1)


def shared_h_membership_point_loss_v8(model,planes,target):
    if type(target) is not MembershipPointTargetsV8 or planes.shape[0]!=1:
        raise ValueError("V8_MEMBERSHIP_POINT_BATCH_DOMAIN")
    x,b,a,_=target.validate()
    m,_=target.support()
    if not bool(m.any()) or x.device!=planes.device:
        raise ValueError("V8_MEMBERSHIP_POINT_NO_SUPPORTED_AREA")
    x,b,a=x[m],b[m],a[m];a=a/a.sum()
    from torch.utils.checkpoint import checkpoint
    def chunk(p,q,bb,aa):
        h=model.iris.query(p,q[None])["H"]
        z=model.render_membership_head(h)[0]
        return (interval_membership_nll_v8(z,bb).double()*aa).sum()
    parts=[]
    for start in range(0,len(x),4096):
        stop=start+4096
        args=(planes,x[start:stop],b[start:stop],a[start:stop])
        parts.append(checkpoint(chunk,*args,use_reentrant=False) if torch.is_grad_enabled() else chunk(*args))
    return torch.stack(parts).sum().float()
