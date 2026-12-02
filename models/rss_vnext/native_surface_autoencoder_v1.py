from __future__ import annotations

"""Native vertex-set surface autoencoder and explicit topology construction.

Paper-derived independent implementation. No pretrained weights or unpublished
source imported. Reference defaults preserved; small profiles are test only.
Coordinates in the normalized [-1,1]^3 domain; caller owns physical frame.
One token per indexed vertex: coincident coordinates are never welded.
"""
from dataclasses import dataclass
from collections import defaultdict
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class NativeSurfaceConfig:
    width: int = 1024
    heads: int = 16
    latent: int = 32
    edge_dim: int = 16
    face_dim: int = 16
    graph_pairs: int = 6
    trunk_blocks: int = 12
    branch_blocks: int = 4
    voxel_resolution: int = 256
    surface_samples: int = 204800
    sinkhorn_steps: int = 10
    edge_chunk: int = 256
    mlp_ratio: int = 4
    fourier_bands: int = 10

    def __post_init__(self):
        if min(vars(self).values()) <= 0 or self.width % self.heads or self.width % 2:
            raise ValueError("NATIVE_SURFACE_CONFIG")


def fourier_xyz(x: Tensor, bands: int) -> Tensor:
    f = (2. ** torch.arange(bands, device=x.device, dtype=x.dtype)) * math.pi
    p = (x[..., None] * f).flatten(-2)
    return torch.cat((x, p.sin(), p.cos()), -1)


def rope3d(x: Tensor, xyz: Tensor) -> Tensor:
    # [tokens, heads, head_dim]. Equal even axis subspaces; leftover unrotated.
    n = (x.shape[-1] // 6) * 2
    if n == 0:
        return x
    freq = 10000. ** (-torch.arange(0, n, 2, device=x.device,
                                      dtype=torch.float32) / n)
    out = []
    for axis in range(3):
        p = xyz[:, axis, None].float() * freq[None]
        c, s = p.cos()[:, None].to(x.dtype), p.sin()[:, None].to(x.dtype)
        u, v = x[..., axis*n:(axis+1)*n:2], x[..., axis*n+1:(axis+1)*n:2]
        out.append(torch.stack((u*c-v*s, u*s+v*c), -1).flatten(-2))
    return torch.cat((*out, x[..., 3*n:]), -1)


class SetAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)

    def forward(self, q, kv, qpos=None, kpos=None):
        h = self.heads
        a, b, c = (self.q(q).reshape(len(q),h,-1),
                   self.k(kv).reshape(len(kv),h,-1),
                   self.v(kv).reshape(len(kv),h,-1))
        if qpos is not None:
            if kpos is None:
                raise ValueError("ROPE_KV_POSITION_REQUIRED")
            a, b = rope3d(a,qpos), rope3d(b,kpos)
        z = F.scaled_dot_product_attention(a.transpose(0,1)[None],
              b.transpose(0,1)[None], c.transpose(0,1)[None])
        return self.out(z[0].transpose(0,1).reshape(len(q),-1))


class SetBlock(nn.Module):
    def __init__(self, cfg, *, rig_cross=False):
        super().__init__()
        d = cfg.width
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = SetAttention(d,cfg.heads)
        self.ff = nn.Sequential(nn.Linear(d,d*cfg.mlp_ratio),nn.GELU(),
                                nn.Linear(d*cfg.mlp_ratio,d))
        self.rig_cross = SetAttention(d,cfg.heads) if rig_cross else None
        self.rig_norm = nn.LayerNorm(d) if rig_cross else None

    def forward(self, x, xyz=None, rig=None):
        h = self.n1(x)
        x = x + self.attn(h,h,xyz,xyz)
        if self.rig_cross is not None:
            if rig is None or not len(rig):
                raise ValueError("RIG_MEMORY_REQUIRED")
            x = x + self.rig_cross(self.rig_norm(x),rig)
        return x + self.ff(self.n2(x))


class SparseGraphBlock(nn.Module):
    """GT graph attention for autoencoding only, no dense adjacency matrix."""
    def __init__(self,cfg):
        super().__init__()
        self.h=cfg.heads
        d=cfg.width
        self.norm=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d)
        self.proj=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*cfg.mlp_ratio),
                              nn.GELU(),nn.Linear(d*cfg.mlp_ratio,d))

    def forward(self,x,xyz,edges):
        v=len(x)
        # Explicit self edges prevent empty query rows; not a learned adjacency.
        i=torch.arange(v,device=x.device)
        src=torch.cat((edges[:,0],edges[:,1],i))
        dst=torch.cat((edges[:,1],edges[:,0],i))
        q,k,val=self.qkv(self.norm(x)).reshape(v,3,self.h,-1).unbind(1)
        q,k=rope3d(q,xyz),rope3d(k,xyz)
        score=(q[dst]*k[src]).sum(-1)/math.sqrt(q.shape[-1])
        idx=dst[:,None].expand(-1,self.h)
        mx=score.new_full((v,self.h),float("-inf"))
        mx.scatter_reduce_(0,idx,score.detach(),reduce="amax",include_self=True)
        w=(score-mx[dst]).exp()
        den=w.new_zeros(v,self.h).index_add(0,dst,w)
        a=(w/den[dst])[...,None]*val[src]
        out=val.new_zeros(val.shape).index_add(0,dst,a)
        x=x+self.proj(out.reshape(v,-1))
        return x+self.ff(x)


def validate_mesh(xyz,faces):
    if (xyz.ndim!=2 or xyz.shape[-1]!=3 or len(xyz)<3
        or faces.ndim!=2 or faces.shape[-1]!=3 or not len(faces)
        or faces.dtype!=torch.long or faces.device!=xyz.device
        or not bool(torch.isfinite(xyz).all()) or bool((xyz.abs()>1.00001).any())
        or int(faces.min())<0 or int(faces.max())>=len(xyz)
        or bool((faces==faces.roll(1,-1)).any())):
        raise ValueError("NATIVE_SURFACE_MESH_DOMAIN")
    if len(torch.unique(faces.sort(dim=-1).values,dim=0))!=len(faces):
        raise ValueError("DUPLICATE_TRIANGLE")


def mesh_edges(faces):
    return torch.unique(torch.cat((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
                        .sort(dim=-1).values,dim=0)


@torch.no_grad()
def sample_native_surface(xyz,faces,*,count,edge_fraction,generator=None):
    """Area-uniform face samples plus length-weighted face-side edge samples.
    The edge ratio is an explicit configuration because the public paper
    does not provide all preprocessing details. Preserve oriented normals.
    """
    validate_mesh(xyz,faces)
    if count<1 or not 0<=edge_fraction<=1:
        raise ValueError("SURFACE_SAMPLING_CONFIG")
    tri=xyz[faces]
    cross=torch.linalg.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=cross.norm(dim=-1)
    if bool((area<1.e-12).any()):
        raise ValueError("SURFACE_SAMPLING_DEGENERATE_FACE")
    normal=cross/area[:,None]
    e=int(round(count*edge_fraction));n=count-e
    out=[]
    if n:
        ids=torch.multinomial(area,n,replacement=True,generator=generator)
        u=torch.rand(n,2,device=xyz.device,dtype=xyz.dtype,generator=generator)
        r=u[:,0].sqrt()
        w=torch.stack((1-r,r*(1-u[:,1]),r*u[:,1]),-1)
        p=(tri[ids]*w[...,None]).sum(1)
        out.append(torch.cat((p,normal[ids]),-1))
    if e:
        length=(tri-tri.roll(-1,1)).norm(dim=-1)
        side=torch.multinomial(length.flatten(),e,replacement=True,generator=generator)
        ids=side//3;k=side%3
        t=torch.rand(e,1,device=xyz.device,dtype=xyz.dtype,generator=generator)
        p=(1-t)*tri[ids,k]+t*tri[ids,(k+1)%3]
        out.append(torch.cat((p,normal[ids]),-1))
    return torch.cat(out,0)


def _segment_mean(x,counts):
    # Points are sorted once by cell; use contiguous segment reductions.
    return torch.segment_reduce(x,reduce="mean",lengths=counts)


class SparseSurfaceContext(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.res=cfg.voxel_resolution
        d=cfg.width
        self.local=nn.Linear(9,d//2)
        self.mix=nn.Sequential(nn.Linear(d,d//2),nn.GELU(),nn.Linear(d//2,d))
        self.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d))

    def forward(self,samples):
        # samples: continuous positions and oriented normals; no source IDs.
        if samples.ndim!=2 or samples.shape[1]!=6 or not len(samples):
            raise ValueError("SURFACE_SAMPLE_DOMAIN")
        p=samples[:,:3]
        if not bool(torch.isfinite(samples).all()) or bool((p.abs()>1.00001).any()):
            raise ValueError("SURFACE_SAMPLE_FRAME")
        cell=((p+1)*(.5*self.res)).floor().long().clamp(0,self.res-1)
        key=(cell[:,0]*self.res+cell[:,1])*self.res+cell[:,2]
        order=key.argsort(stable=True)
        _,counts=torch.unique_consecutive(key[order],return_counts=True)
        offsets=torch.cat((counts.new_zeros(1),counts.cumsum(0)[:-1]))
        cs=cell[order][offsets]
        center=(cs.to(p.dtype)+.5)*(2/self.res)-1
        rel=p[order]-center.repeat_interleave(counts,0)
        h=F.gelu(self.local(torch.cat((samples[order],rel),-1)))
        pooled=_segment_mean(h,counts).repeat_interleave(counts,0)
        h=self.mix(torch.cat((h,pooled),-1))
        return self.out(_segment_mean(h,counts)),center


@dataclass
class SurfaceDecode:
    xyz: Tensor
    edge: Tensor
    face: Tensor
    hidden: Tensor


class NativeSurfaceAutoencoder(nn.Module):
    def __init__(self,cfg=NativeSurfaceConfig(),*,rig_dim=None):
        super().__init__()
        self.cfg=cfg
        d=cfg.width
        self.context=SparseSurfaceContext(cfg)
        self.query=nn.Linear(3+6*cfg.fourier_bands,d)
        self.context_attn=SetAttention(d,cfg.heads)
        self.graph=nn.ModuleList(SparseGraphBlock(cfg) for _ in range(cfg.graph_pairs))
        self.global_blocks=nn.ModuleList(SetBlock(cfg) for _ in range(cfg.graph_pairs))
        self.to_latent=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,cfg.latent))
        self.from_latent=nn.Linear(cfg.latent,d)
        self.rig_proj=nn.Linear(rig_dim,d) if rig_dim is not None else None
        self.native_mechanics_proj=nn.Linear(rig_dim,d,bias=False) if rig_dim is not None else None
        self.trunk=nn.ModuleList(SetBlock(cfg,rig_cross=rig_dim is not None)
                                 for _ in range(cfg.trunk_blocks))
        self.vertex=nn.ModuleList(SetBlock(cfg,rig_cross=rig_dim is not None)
                                  for _ in range(cfg.branch_blocks))
        self.topology=nn.ModuleList(SetBlock(cfg,rig_cross=rig_dim is not None)
                                    for _ in range(cfg.branch_blocks))
        self.xyz_head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,3))
        self.edge_head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*cfg.edge_dim))
        self.face_head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,3*cfg.face_dim))
        self.null_face=nn.Parameter(torch.zeros(3,cfg.face_dim))

    def encode(self,xyz,faces,samples,*,vertex_mechanics=None):
        validate_mesh(xyz,faces)
        edges=mesh_edges(faces)
        ctx,pos=self.context(samples)
        h=self.query(fourier_xyz(xyz,self.cfg.fourier_bands))
        # Native-only AE input. A pure geometry encoder cannot distinguish
        # coincident isomorphic disconnected sheets with identical features.
        # The generated latent must learn this information in Stage II.
        if vertex_mechanics is not None:
            if (self.native_mechanics_proj is None or vertex_mechanics.shape!=(len(xyz),self.native_mechanics_proj.in_features)
                or vertex_mechanics.device!=xyz.device or not bool(torch.isfinite(vertex_mechanics).all())):
                raise ValueError('NATIVE_VERTEX_MECHANICS_ADDRESS')
            h=h+self.native_mechanics_proj(vertex_mechanics)
        h=h+self.context_attn(h,ctx,xyz,pos)
        for g,s in zip(self.graph,self.global_blocks):
            h=s(g(h,xyz,edges),xyz)
        return self.to_latent(h)

    def decode(self,z,rig=None):
        if z.ndim!=2 or z.shape[-1]!=self.cfg.latent or not len(z):
            raise ValueError("NATIVE_SURFACE_LATENT_DOMAIN")
        if self.rig_proj is not None:
            if rig is None:
                raise ValueError("NATIVE_SURFACE_RIG_CONTEXT_REQUIRED")
            rig=self.rig_proj(rig)
        elif rig is not None:
            raise ValueError("UNCONFIGURED_RIG_CONTEXT")
        h=self.from_latent(z)
        for block in self.trunk:
            h=block(h,rig=rig)
        p,t=h,h
        for block in self.vertex:
            p=block(p,rig=rig)
        for block in self.topology:
            t=block(t,rig=rig)
        return SurfaceDecode(self.xyz_head(p),self.edge_head(t),
              self.face_head(t).reshape(len(z),3,self.cfg.face_dim),h)

    def forward(self,xyz,faces,samples,rig=None):
        z=self.encode(xyz,faces,samples)
        return z,self.decode(z,rig)


def edge_logits(a,b):
    s,t=a.chunk(2,-1)
    u,v=b.chunk(2,-1)
    return (2*s@u.T-s.square().sum(-1)[:,None]-u.square().sum(-1)[None]
            -2*t@v.T+t.square().sum(-1)[:,None]+v.square().sum(-1)[None])


def balanced_edge_loss(emb,edges,chunk=256):
    """Exact all-pair strict upper triangle, blockwise checkpointed BCE."""
    from torch.utils.checkpoint import checkpoint
    n=len(emb)
    pos=len(edges)
    neg=n*(n-1)//2-pos
    if not pos or neg<0:
        raise ValueError("EDGE_TARGET_DOMAIN")
    scale=pos/neg if neg else 0.
    total=emb.new_zeros(())
    ids=torch.arange(n,device=emb.device)
    for lo in range(0,n,chunk):
        hi=min(n,lo+chunk)
        e=edges[(edges[:,0]>=lo)&(edges[:,0]<hi)]
        # Bind loop values for backward recomputation.
        def block(a,b,e=e,lo=lo,hi=hi):
            logits=edge_logits(a,b)
            upper=ids[None]>ids[lo:hi,None]
            truth=torch.zeros_like(upper)
            truth[e[:,0]-lo,e[:,1]]=True
            return F.softplus(-logits[truth]).sum()+scale*F.softplus(logits[upper&~truth]).sum()
        total=total+checkpoint(block,emb[lo:hi],emb,use_reentrant=False)
    return total/(pos+scale*neg)


@dataclass(frozen=True)
class FanTargets:
    # Groups keyed by degree+NULL; arrays are local index domains.
    groups: dict
    vertex_count: int


def fan_targets(faces,n):
    """Extract exact oriented successor permutations. Reject multi-fan truth.
    No seam welding; source splitting needs an explicit attachment contract.
    """
    prevnext=[{} for _ in range(n)]
    neighbors=[set() for _ in range(n)]
    for a,b,c in faces.detach().cpu().tolist():
        for p,i,q in ((a,b,c),(b,c,a),(c,a,b)):
            if p in prevnext[i]:
                raise ValueError("NONMANIFOLD_OR_ORIENTATION_CONFLICT")
            prevnext[i][p]=q
            neighbors[i].update((p,q))
    groups=defaultdict(list)
    for i,(mp,ns) in enumerate(zip(prevnext,neighbors)):
        if not ns:
            raise ValueError("ISOLATED_VERTEX_REQUIRES_POLICY")
        missing_in=ns-set(mp)
        missing_out=ns-set(mp.values())
        if len(set(mp.values()))!=len(mp) or len(missing_in)!=len(missing_out) or len(missing_in)>1:
            raise ValueError("NONMANIFOLD_FAN_REQUIRES_POLICY")
        seq=sorted(ns)+[n]
        if missing_in:
            mp[next(iter(missing_in))]=n
            mp[n]=next(iter(missing_out))
        else:
            mp[n]=n
        p=[seq.index(mp[j]) for j in seq]
        # Exactly one real fan; closed fan allows the separate NULL self cycle.
        seen=set()
        j=0
        while j not in seen:
            seen.add(j)
            j=p[j]
        if len(seen)!=len(seq)-(p[-1]==len(seq)-1):
            raise ValueError("DISCONNECTED_VERTEX_FANS_REQUIRE_POLICY")
        groups[len(seq)].append((i,seq,p))
    return FanTargets({d:(torch.tensor([x[0] for x in rows],device=faces.device),
                           torch.tensor([x[1] for x in rows],device=faces.device),
                           torch.tensor([x[2] for x in rows],device=faces.device))
                       for d,rows in groups.items()},n)


def log_sinkhorn(x,steps=10):
    for _ in range(steps):
        x=x-x.logsumexp(-1,keepdim=True)
        x=x-x.logsumexp(-2,keepdim=True)
    return x


def fan_scores(face,null,roots,neighbors):
    allf=torch.cat((face,null[None]),0)
    root=face[roots,0]
    prev=allf[neighbors,1]
    nxt=allf[neighbors,2]
    return torch.einsum("bk,bpk,bqk->bpq",root,prev,nxt)


def face_loss(face,null,targets,steps=10):
    total=face.new_zeros(())
    count=0
    for root,neighbors,target in targets.groups.values():
        # Degree grouping avoids the padded global Dmax square.
        for lo in range(0,len(root),512):
            r,nb,t=root[lo:lo+512],neighbors[lo:lo+512],target[lo:lo+512]
            p=log_sinkhorn(fan_scores(face,null,r,nb).float(),steps)
            total=total-p.gather(-1,t[...,None]).sum()
            count+=t.numel()
    return total/count


def vae_loss(model,out,xyz,faces):
    edges=mesh_edges(faces)
    targets=fan_targets(faces,len(xyz))
    v=F.mse_loss(out.xyz,xyz)
    e=balanced_edge_loss(out.edge,edges,model.cfg.edge_chunk)
    f=face_loss(out.face,model.null_face,targets,model.cfg.sinkhorn_steps)
    return dict(loss=100*v+10*e+10*f,position=v,edge=e,face=f)


def infer_edges(emb,chunk=256):
    n=len(emb)
    ids=torch.arange(n,device=emb.device)
    result=[]
    for lo in range(0,n,chunk):
        a=edge_logits(emb[lo:lo+chunk],emb)
        rows,cols=torch.where((a>0)&(ids[None]>ids[lo:lo+len(a),None]))
        result.append(torch.stack((rows+lo,cols),-1))
    return torch.cat(result,0)


def _cycles(p):
    remaining=set(range(len(p)))
    out=[]
    while remaining:
        j=min(remaining)
        cycle=[]
        while j in remaining:
            remaining.remove(j);cycle.append(j);j=int(p[j])
        out.append(cycle)
    return out


def single_fan_assignment(scores):
    """Unpublished constrained rounding policy: Hungarian then minimum-score-loss
    cycle joins, comparing open and closed alternatives. Not upstream parity.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    a=scores.detach().double().cpu().numpy()
    n=len(a)
    def solve(m):
        if m<2:return np.arange(m)
        c=a[:m,:m].copy()
        np.fill_diagonal(c,-1.e20)
        _,p=linear_sum_assignment(-c)
        while True:
            cyc=_cycles(p)
            if len(cyc)==1:break
            best=None
            for x in cyc[0]:
                for ys in cyc[1:]:
                    for y in ys:
                        gain=c[x,p[y]]+c[y,p[x]]-c[x,p[x]]-c[y,p[y]]
                        if best is None or gain>best[0]:best=(gain,x,y)
            _,x,y=best
            p[x],p[y]=p[y],p[x]
        return p
    opened=solve(n)
    closed=np.concatenate((solve(n-1),[n-1]))
    def val(p):return a[np.arange(n),p].sum()
    return opened if val(opened)>val(closed) else closed


@torch.no_grad()
def assemble_surface(model,out):
    edges=infer_edges(out.edge,model.cfg.edge_chunk)
    n=len(out.xyz)
    neighbors=[[] for _ in range(n)]
    for i,j in edges.cpu().tolist():
        neighbors[i].append(j);neighbors[j].append(i)
    votes=defaultdict(int)
    for i,nb in enumerate(neighbors):
        if len(nb)<2:continue
        nb=sorted(nb)+[n]
        p=single_fan_assignment(log_sinkhorn(
             fan_scores(out.face,model.null_face,
               torch.tensor([i],device=out.xyz.device),
               torch.tensor([nb],device=out.xyz.device))[0].float(),
               model.cfg.sinkhorn_steps))
        for a,j in enumerate(p):
            x,y=nb[a],nb[int(j)]
            if x==n or y==n or x==y:continue
            tri=(x,i,y)
            k=tri.index(min(tri));tri=tri[k:]+tri[:k]
            votes[tri]+=1
    # Conservative policy: all three vertex fans must agree, and each
    # directed halfedge can appear once. Never invent faces to fill holes.
    used=set();faces=[]
    for tri,count in sorted(votes.items()):
        if count!=3:continue
        directed={(tri[i],tri[(i+1)%3]) for i in range(3)}
        if used&directed:continue
        used|=directed;faces.append(tri)
    f=torch.tensor(faces,device=out.xyz.device,dtype=torch.long).reshape(-1,3)
    return dict(vertices=out.xyz,faces=f,predicted_edges=edges,
                realized_edges=mesh_edges(f),unconfirmed_triangles=sum(v!=3 for v in votes.values()),
                authority="UNQUALIFIED_NATIVE_SURFACE_PROPOSAL")
