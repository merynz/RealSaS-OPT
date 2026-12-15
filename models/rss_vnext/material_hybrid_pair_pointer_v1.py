"""V65 Hybrid-256 unique oriented pair pointer, scoped to the native AE pilot.

Preserve V65 categorical owner length, rank grammar, disjoint local/global
mixture and multiplicity. The bank is predicted XYZ only. Exact stable kNN
uses a CPU spatial tree with a full-row tie fallback; global escape is never
distance-pruned. No source topology or count enters free emission.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .material_record_codec_v1 import MaterialOrientedPointerV1

POLICY="V65_HYBRID_256_UNIQUE_PAIR_MULTIPLICITY_V1"

class MaterialHybridPairPointerV1(MaterialOrientedPointerV1):
    neighbors=256
    budget=128
    max_score_elements=4194304
    max_local_elements=8388608
    multiplicity_weight=1.0
    policy=POLICY

    def __init__(self,width,*,component_balanced=False):
        super().__init__(width)
        if type(component_balanced) is not bool:
            raise ValueError("HYBRID_COMPONENT_BALANCE_POLICY")
        self.component_balanced=component_balanced
        if component_balanced:
            self.policy=POLICY+"__V70_SINGLE_FACE_COMPONENT_BALANCE"
        # Same active score owners as V65. Remove obsolete STOP and radix keys.
        del self.stop,self.record_key
        self.length=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.GELU(),nn.Linear(width,self.budget+1))
        self.gate=nn.Linear(width,1)
        self.relative=nn.Linear(width,4)
        self.repeat=nn.Sequential(nn.Linear(3*width,width),nn.GELU(),nn.Linear(width,self.budget))

    @classmethod
    def from_base(cls,base,*,component_balanced=False):
        if type(base) is not MaterialOrientedPointerV1:
            raise ValueError("HYBRID_BASE_POINTER_DOMAIN")
        p=cls(base.width,component_balanced=component_balanced)
        # Reuse the already initialized actual score modules, no historical checkpoint.
        for name in ("context","first","second","vertex_key","step_direction"):
            setattr(p,name,getattr(base,name))
        return p

    def predicted_counts(self,h):
        return self.length(h).argmax(-1)

    @staticmethod
    def rank(u,v,w,n):
        return (v-u-1)*(n-u-2)+(w-u-1)-(w>v).long()

    @staticmethod
    def maxrank(u,n):
        return (n-u-1)*(n-u-2)-1

    def limits(self,u,prev,remaining,n):
        lo=torch.where(prev[:,0]>=0,self.rank(u,prev[:,0],prev[:,1],n)+1,torch.zeros_like(u))
        return lo,self.maxrank(u,n)-(remaining-1)

    def legal(self,ids,u,lo,hi,n,first=None):
        if first is None:
            start=(ids-u[:,None]-1)*(n-u[:,None]-2)
            return (ids>u[:,None])&(ids<n)&(start<=hi[:,None])&(start+n-u[:,None]-3>=lo[:,None])
        rank=self.rank(u[:,None],first[:,None],ids,n)
        return (ids>u[:,None])&(ids<n)&(ids!=first[:,None])&(rank>=lo[:,None])&(rank<=hi[:,None])

    @torch.no_grad()
    def neighbor_bank(self,x):
        from scipy.spatial import cKDTree
        a=x.detach().cpu().double().numpy()
        if a.ndim!=2 or a.shape[1]!=3 or not len(a) or not np.isfinite(a).all():
            raise ValueError("HYBRID_KNN_DOMAIN")
        n=len(a);k=min(self.neighbors,n)
        tree=cKDTree(a)
        out=np.empty((n,k),np.int64)
        all_ids=np.arange(n,dtype=np.int64)
        for start in range(0,n,128):
            q=a[start:start+128]
            if k==n:
                candidates=np.broadcast_to(all_ids,(len(q),n))
                ties=np.zeros(len(q),bool)
            else:
                d,candidates=tree.query(q,k=k+1,eps=0,workers=1)
                # Preserve the original stable index ordering even at a tied
                # or numerically ambiguous kth boundary. No arbitrary top-k tie.
                ties=np.isclose(d[:,k-1],d[:,k],rtol=1e-12,atol=1e-14)
                candidates=candidates[:,:k]
            ds=((a[candidates]-q[:,None])**2).sum(-1)
            order=np.lexsort((candidates,ds),axis=-1)
            out[start:start+len(q)]=np.take_along_axis(candidates,order,axis=1)
            for i in np.flatnonzero(ties):
                d2=((a-q[i])**2).sum(-1)
                out[start+i]=np.lexsort((all_ids,d2))[:k]
        return torch.from_numpy(out).to(x.device)

    def _chunk(self,n,chunk):
        if n<1 or n>self.max_score_elements:
            raise ValueError("HYBRID_SINGLE_ROW_BUDGET_HOLD")
        return max(1,min(chunk,self.max_score_elements//n,
            self.max_local_elements//max(1,self.neighbors*self.width)))

    def score(self,q,u,lo,hi,h,x,key,bank,first=None,target=None):
        n=len(h);ids=torch.arange(n,device=h.device)[None]
        if len(u)*n>self.max_score_elements:
            raise ValueError("HYBRID_SCORE_BUDGET")
        local=bank[u];lv=self.legal(local,u,lo,hi,n,first)
        valid=self.legal(ids,u,lo,hi,n,first)
        gv=valid.clone();gv.scatter_(1,local,False)
        has_l=lv.any(-1);has_g=gv.any(-1)
        if not bool((has_l|has_g).all()):
            raise ValueError("PAIR_RANK_NO_LEGAL_HOLD")
        g=self.gate(q).squeeze(-1);both=has_l&has_g
        dl=(x[local]-x[u,None])/.25
        r=self.relative(q)
        local_logits=(q[:,None]*key[local]).sum(-1)/math.sqrt(self.width)+(r[:,:3,None]*dl.transpose(1,2)).sum(1)-F.softplus(r[:,3,None])*torch.log1p(dl.square().sum(-1))
        if target is None:
            use_l=has_l&(~has_g|(g>=0));out=torch.empty_like(u)
            if bool(use_l.any()):
                out[use_l]=local[use_l].gather(1,local_logits[use_l].masked_fill(~lv[use_l],-torch.inf).argmax(-1,keepdim=True)).squeeze(1)
            use_g=~use_l
            if bool(use_g.any()):
                out[use_g]=(q[use_g]@key.T/math.sqrt(self.width)).masked_fill(~gv[use_g],-torch.inf).argmax(-1)
            return out
        if not bool(valid.gather(1,target[:,None]).all()):
            raise ValueError("RANK_SOURCE_GRAMMAR")
        hit=(local==target[:,None])&lv;use_l=hit.any(-1);use_g=~use_l
        result=torch.where(both,F.binary_cross_entropy_with_logits(g,use_l.to(g.dtype),reduction="none"),torch.zeros_like(g))
        if bool(use_l.any()):
            result=result.index_add(0,torch.where(use_l)[0],F.cross_entropy(local_logits[use_l].masked_fill(~lv[use_l],-torch.inf),hit[use_l].long().argmax(-1),reduction="none"))
        if bool(use_g.any()):
            result=result.index_add(0,torch.where(use_g)[0],F.cross_entropy((q[use_g]@key.T/math.sqrt(self.width)).masked_fill(~gv[use_g],-torch.inf),target[use_g],reduction="none"))
        return result

    def events(self,t):
        f,mult=torch.unique_consecutive(t.face_addresses,dim=0,return_counts=True)
        u,v,w=f.unbind(-1);n=len(t.raw_vertex_ids)
        count=torch.bincount(u,minlength=n);offs=torch.cat((count.new_zeros(1),count.cumsum(0)))
        steps=torch.arange(len(f),device=f.device)-offs[u];prev=torch.full_like(f[:,1:],-1)
        if len(f)>1:
            prev[1:]=torch.where((u[1:]==u[:-1])[:,None],f[:-1,1:],prev[1:])
        rec=torch.searchsorted(t.record_offsets[1:],f.contiguous(),right=True);cross=(rec!=rec[:,:1]).any(-1)
        if not len(f) or bool((count>self.budget).any() or (mult>self.budget).any()):
            raise ValueError("SOURCE_EXCEEDS_EXPLICIT_POINTER_BUDGET_HOLD")
        return u,v,w,prev,steps,count,mult,cross

    @staticmethod
    def single_face_component_events_v70(t,u,v,w):
        """Loss-only mask: isolated raw indexed triangles, not spatial welds."""
        counts=torch.bincount(t.face_addresses.flatten(),minlength=len(t.raw_vertex_ids))
        return (counts[torch.stack((u,v,w),-1)]==1).all(-1)

    def native_loss(self,opened,t,chunk=128,bank=None):
        if not torch.equal(opened.offsets,t.record_offsets):
            raise ValueError("HYBRID_NATIVE_ADDRESS_DRIFT")
        h=opened.features;x=opened.xyz.to(h.dtype);key=self.vertex_key(h);n=len(h)
        if bank is None:bank=self.neighbor_bank(x)
        u,v,w,prev,steps,count,mult,cross=self.events(t);sums=[]
        single=(self.single_face_component_events_v70(t,u,v,w) if self.component_balanced
                else torch.zeros_like(cross))
        logits=self.length(h);hist=torch.bincount(count,minlength=self.budget+1).float();cw=hist.clamp_min(1).rsqrt().to(logits)
        count_loss=.5*(F.cross_entropy(logits,count)+F.cross_entropy(logits,count,weight=cw))
        for sl in torch.arange(len(u),device=h.device).split(self._chunk(n,chunk)):
            us=u[sl];vs=v[sl];ws=w[sl];ps=prev[sl];ss=steps[sl];cs=cross[sl];ms=mult[sl]
            lo,hi=self.limits(us,ps,count[us]-ss,n)
            isolated=single[sl]
            def block(h,x,key,us=us,vs=vs,ws=ws,ps=ps,ss=ss,cs=cs,ms=ms,lo=lo,hi=hi,isolated=isolated):
                c=self._context(h,us,ps,ss)
                a=self.score(self.first(c),us,lo,hi,h,x,key,bank,target=vs)
                b=self.score(self.second(torch.cat((c,h[vs]),-1)),us,lo,hi,h,x,key,bank,first=vs,target=ws)
                loss=a+b
                rep=F.cross_entropy(self.repeat(torch.cat((c,h[vs],h[ws]),-1)),ms-1,reduction="sum")
                return torch.stack((loss[~cs].sum(),loss[cs].sum(),rep,loss[isolated].sum()))
            sums.append(checkpoint(block,h,x,key,use_reentrant=False) if torch.is_grad_enabled() else block(h,x,key))
        total=torch.stack(sums).sum(0);out={"stop":count_loss,"multiplicity":total[2]/len(u)}
        if bool((~cross).any()):out["within"]=total[0]/(~cross).sum()
        if bool(cross.any()):out["cross"]=total[1]/cross.sum()
        if bool(single.any()):out["component_balance"]=.5*total[3]/single.sum()
        return out

    @torch.no_grad()
    def emit(self,opened,*,max_faces,max_steps_per_owner,chunk=128):
        h=opened.features;x=opened.xyz.to(h.dtype);n=len(h);key=self.vertex_key(h);bank=self.neighbor_bank(x)
        count=self.predicted_counts(h).clone();count[-2:]=0
        if bool((count>max_steps_per_owner).any()) or int(count.sum())>max_faces:
            raise ValueError("PAIR_COUNT_BUDGET_HOLD")
        capacity=(n-torch.arange(n,device=h.device)-1)*(n-torch.arange(n,device=h.device)-2)
        if bool((count>capacity).any()):raise ValueError("PAIR_UNIQUE_CAPACITY_HOLD")
        rows=[];total=0;emitted_per_owner=torch.zeros_like(count)
        for u in torch.arange(n,device=h.device).split(self._chunk(n,chunk)):
            prev=u.new_full((len(u),2),-1)
            for step in range(int(count[u].max())):
                active=count[u]>step;u=u[active];prev=prev[active]
                if not len(u):break
                lo,hi=self.limits(u,prev,count[u]-step,n)
                c=self._context(h,u,prev,u.new_full(u.shape,step))
                v=self.score(self.first(c),u,lo,hi,h,x,key,bank)
                w=self.score(self.second(torch.cat((c,h[v]),-1)),u,lo,hi,h,x,key,bank,first=v)
                rank=self.rank(u,v,w,n)
                if not bool(((v>u)&(w>u)&(v!=w)&(rank>=lo)&(rank<=hi)).all()):
                    raise ValueError("PAIR_EMISSION_GRAMMAR_HOLD")
                pair=torch.stack((u,v,w),-1)
                repeat=self.repeat(torch.cat((c,h[v],h[w]),-1)).argmax(-1)+1
                total+=int(repeat.sum());emitted_per_owner[u]+=repeat
                if total>max_faces or bool((emitted_per_owner[u]>max_steps_per_owner).any()):
                    raise ValueError("PAIR_MULTIPLICITY_BUDGET_HOLD")
                rows.append(pair.repeat_interleave(repeat,dim=0));prev=torch.stack((v,w),-1)
        return torch.cat(rows) if rows else torch.empty((0,3),device=h.device,dtype=torch.long)
