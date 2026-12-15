"""Opt-in actual MIRA native-fit candidate. No generated or product admission."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .native_joint_field_v123 import NativeJointFieldV123, decode_native_joint_field_v123
from .native_joint_extension_v125 import NativeJointExtensionV125
from .dual_skin_latent_v128 import DualSkinLatentV128


class NativeDualRelationV1(nn.Module):
    """V123+V125B+V128C, shared parameters, no source W at replay."""
    def __init__(self, vertex_dim, joint_dim, chunk=256):
        super().__init__()
        self.base=NativeJointFieldV123(vertex_dim,joint_dim,16,256)
        self.extension=NativeJointExtensionV125(vertex_dim,joint_dim,256)
        self.dual=DualSkinLatentV128(vertex_dim,joint_dim,16,16,64)
        self.chunk=chunk

    def _chart(self,h,xyz,j,piv,parents,codes):
        v,n=len(h),len(j)
        if (h.ndim!=2 or j.ndim!=2 or xyz.shape!=(v,3) or piv.shape!=(n,3)
                or codes.shape!=(n,4,4) or not v or not n or len(parents)!=n):
            raise ValueError("MIRA_NATIVE_DUAL_ADDRESS_DOMAIN")
        if any(t.dtype!=torch.float32 or t.device!=h.device or not bool(torch.isfinite(t).all())
               for t in (h,xyz,j,piv,codes)):
            raise ValueError("MIRA_NATIVE_DUAL_FP32_FINITE_DOMAIN_REQUIRED")
        if any(type(p) is not int or not -1<=p<i for i,p in enumerate(parents)):
            raise ValueError("MIRA_NATIVE_DUAL_NATIVE_PARENT_ORDER")
        center=(xyz.amin(0)+xyz.amax(0))/2
        diagonal=(xyz.amax(0)-xyz.amin(0)).norm()
        if not bool(diagonal>1e-10):
            raise ValueError("MIRA_NATIVE_DUAL_DEGENERATE_CHART")
        x=(xyz-center)/diagonal
        p=(piv-center)/diagonal
        par=p[torch.tensor([i if a==-1 else a for i,a in enumerate(parents)],device=h.device)]
        return x,p,par

    def _logits(self,h,x,j,p,par,codes,zv,zj):
        if (zv.shape!=(len(h),16) or zj.shape!=(len(j),16)
                or any(t.device!=h.device or t.dtype!=h.dtype or not bool(torch.isfinite(t).all()) for t in (zv,zj))):
            raise ValueError("MIRA_NATIVE_DUAL_LATENT_ADDRESS")
        def score(hh,xx,jj,pp,pa,cc,vv,zz):
            seg=pp-pa
            start=xx[:,None]-pa[None]
            t=((start*seg).sum(-1)/seg.square().sum(-1).clamp_min(1e-10)).clamp(0,1)
            dist=(start-t[...,None]*seg).norm(dim=-1)
            s,w=self.base(hh,xx,jj,pp,pa,cc)
            ds,dw=self.extension(hh,xx,jj,pp,pa,cc,jj,dist)
            vs,vw=self.dual.decode_latents(vv,zz)
            return s+ds+vs,w+dw+vw
        ss,ww=[],[]
        for st in range(0,len(h),self.chunk):
            sl=slice(st,st+self.chunk)
            args=(h[sl],x[sl],j,p,par,codes,zv[sl],zj)
            s,w=(checkpoint(score,*args,use_reentrant=False)
                 if self.training and torch.is_grad_enabled() else score(*args))
            ss.append(s);ww.append(w)
        return torch.cat(ss),torch.cat(ww)

    def replay(self,h,xyz,j,piv,parents,codes,zv,zj):
        x,p,par=self._chart(h,xyz,j,piv,parents,codes)
        s,w=self._logits(h,x,j,p,par,codes,zv,zj)
        return decode_native_joint_field_v123(s,w,cap=12)[0]

    def fit(self,h,xyz,j,piv,parents,codes,target,ids,quant):
        x,p,par=self._chart(h,xyz,j,piv,parents,codes)
        t=target.detach().float()
        if (t.shape!=(len(h),len(j)) or t.device!=h.device
                or not bool(torch.isfinite(t).all()) or bool((t<0).any())
                or not bool(torch.allclose(t.sum(-1),torch.ones_like(t[:,0]),atol=1e-6,rtol=0))
                or bool(((t>0).sum(-1)>12).any())):
            raise ValueError("MIRA_NATIVE_DUAL_SOURCE_SIMPLEX_REQUIRED")
        zj=self.dual.encode_joints(j,p,par,codes)
        zv=self.dual.encode_vertices(h,x,zj,t)
        s,w=self._logits(h,x,j,p,par,codes,zv,zj)
        logp=F.log_softmax(w.float()+F.logsigmoid(s.float()),dim=-1)
        q=logp.exp()
        hard,_,_=decode_native_joint_field_v123(s,w,cap=12)
        skin=hard.detach()+(q-q.detach())
        loss=native_dual_skin_objective_v1(s,w,t,logp,skin)
        return dict(skin=skin[None],dense=q[None],quantization=quant,
                    token_ids=ids,native_dual_loss=loss,
                    vertex_latent=zv,joint_latent=zj)


def native_dual_skin_objective_v1(s,w,t,logp,skin):
    """V133 non-mechanical objective; native trainer owns mechanics/quantization."""
    y=t>0
    cnt=y.sum(-1).clamp_min(1)
    pos=(F.relu(1-s).square()*y).sum(-1)/cnt
    neg=F.relu(1+s).square().masked_fill(y,0).topk(min(8,s.shape[1]),dim=-1).values.mean(-1)
    lr=torch.where(y,w-t.clamp_min(1e-30).log(),0.)
    lr=torch.where(y,lr-lr.sum(-1,keepdim=True)/cnt[:,None],0.)
    cond=w.masked_fill(~y,-torch.inf).softmax(-1)
    err=(cond-t).abs()
    multi=cnt>1
    den=multi.sum().clamp_min(1)
    mag=((lr.square().sum(-1)/cnt)*multi).sum()/den
    tv=err.sum(-1).mul(.5).sum()/den
    k=max(1,len(t)//10)
    tail=err.amax(-1).topk(k).values.mean()
    kl=(t*(t.clamp_min(1e-30).log()-logp)).sum(-1).mean()
    e=(skin-t).abs()
    return pos.mean()+neg.mean()+mag+.5*tv+.5*tail+.5*kl+e.sum(-1).mul(.5).mean()+.5*e.amax(-1).topk(k).values.mean()
