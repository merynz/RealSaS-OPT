from __future__ import annotations

"""Mesh-independent point/bone skin query and shared surface-address readout.

Reference attention order follows the released MIT implementation at
nchatzis/Rigel3D b8e29c6900c7928a0fce9c0eb43fb6791e0a4a9e,
rigel3d/models/skinning_weights/sw_transformer.py.
The surrounding indexed surface identity and chain mixture are BUSTED's
integration, not upstream code/checkpoint parity.
"""
from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .native_surface_autoencoder_v1 import SetAttention
from .hierarchical_skin_field_v1 import RSSvNextLearnedChainMixtureV1
from .humanoid_reciprocal_skin_v1 import HumanoidReciprocalChainBoneSkinV1, surface_bone_geodesic_for_policy_v1


@dataclass(frozen=True)
class SkinQueryConfig:
    width: int=768
    context_width: int=256
    heads: int=8
    layers: int=1
    point_embed_dim: int=768
    surface_dim: int=32
    rig_dim: int=384
    carrier_dim: int=240
    mlp_ratio: int=4

    def __post_init__(self):
        if min(vars(self).values())<1 or self.width%self.heads or self.point_embed_dim%12:
            raise ValueError("NATIVE_SKIN_CONFIG")


class PointFourier(nn.Module):
    def __init__(self,emb,width):
        super().__init__()
        bands=emb//12
        f=2.**torch.arange(bands,dtype=torch.float32)*math.pi
        basis=torch.zeros(6,bands*6)
        for i in range(6):basis[i,i*bands:(i+1)*bands]=f
        self.register_buffer("basis",basis)
        self.proj=nn.Linear(emb+6,width)

    def forward(self,x):
        # Upstream projects each of six coordinates into separate Fourier bands.
        p=x.float()@self.basis.float()
        return self.proj(torch.cat((p.sin(),p.cos(),x.float()),-1).to(self.proj.weight.dtype))


def absolute_position(x,d):
    k=d//6
    if k<1:return x.new_zeros((len(x),d))
    freq=10000.**(-torch.arange(k,device=x.device,dtype=torch.float32)/k)
    q=x.float()[...,None]*freq
    h=torch.cat((q.sin(),q.cos()),-1).flatten(-2)
    return F.pad(h,(0,d-h.shape[-1])).to(x.dtype)


class ContextAttention(nn.Module):
    def __init__(self,d,c,heads):
        super().__init__()
        if d%heads:raise ValueError("CONTEXT_HEAD_DIM")
        self.heads=heads
        self.q=nn.Linear(d,d)
        self.k=nn.Linear(c,d)
        self.v=nn.Linear(c,d)
        self.o=nn.Linear(d,d)

    def forward(self,q,kv):
        h=self.heads
        a=self.q(q).reshape(len(q),h,-1)
        b=self.k(kv).reshape(len(kv),h,-1)
        v=self.v(kv).reshape(len(kv),h,-1)
        y=F.scaled_dot_product_attention(a.transpose(0,1)[None],
               b.transpose(0,1)[None],v.transpose(0,1)[None])
        return self.o(y[0].transpose(0,1).reshape(len(q),-1))


class SkinQueryBlock(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        d,c,h=cfg.width,cfg.context_width,cfg.heads
        self.bsa=SetAttention(d,h)
        self.bsurface=ContextAttention(d,c,h)
        self.psa=SetAttention(d,h)
        self.psurface=ContextAttention(d,c,h)
        self.prig=ContextAttention(d,c,h)
        self.pbones=SetAttention(d,h)
        self.bn=nn.ModuleList(nn.LayerNorm(d) for _ in range(3))
        self.pn=nn.ModuleList(nn.LayerNorm(d) for _ in range(6))
        self.bff=nn.Sequential(nn.Linear(d,d*cfg.mlp_ratio),nn.GELU(approximate="tanh"),
                               nn.Linear(d*cfg.mlp_ratio,d))
        self.pff=nn.Sequential(nn.Linear(d,d*cfg.mlp_ratio),nn.GELU(approximate="tanh"),
                               nn.Linear(d*cfg.mlp_ratio,d))

    def forward(self,p,b,s,r):
        # Bones: SA -> surface CA -> FFN.
        q=self.bn[0](b);b=b+self.bsa(q,q)
        b=b+self.bsurface(self.bn[1](b),s)
        b=b+self.bff(self.bn[2](b))
        # Points: SA -> surface CA -> rig CA -> bones CA -> FFN.
        q=self.pn[0](p);p=p+self.psa(q,q)
        p=p+self.psurface(self.pn[1](p),s)
        p=p+self.prig(self.pn[2](p),r)
        p=p+self.pbones(self.pn[3](p),self.pn[4](b))
        return p+self.pff(self.pn[5](p)),b


@dataclass
class SkinQueryResult:
    weights: Tensor
    logits: Tensor
    point_hidden: Tensor
    bone_hidden: Tensor


class NativePointBoneSkin(nn.Module):
    def __init__(self,cfg=SkinQueryConfig(),*,reciprocal=False):
        super().__init__()
        self.cfg=cfg
        d,c=cfg.width,cfg.context_width
        self.point=PointFourier(cfg.point_embed_dim,d)
        self.bone=PointFourier(cfg.point_embed_dim,d)
        self.surface_context=nn.Linear(cfg.surface_dim,c)
        self.rig_context=nn.Linear(cfg.rig_dim,c)
        # Shared identity distinguishes coincident points. This conditioning
        # and the carrier projection are BUSTED additions to upstream.
        self.identity=nn.Linear(cfg.surface_dim,d,bias=False)
        self.carrier=nn.Linear(cfg.carrier_dim,d,bias=False)
        self.layers=nn.ModuleList(SkinQueryBlock(cfg) for _ in range(cfg.layers))
        self.pnorm=nn.LayerNorm(d)
        self.bnorm=nn.LayerNorm(d)
        self.scale=nn.Parameter(torch.tensor(1.))
        # Reuse the existing learned chain-to-bone simplex, not a separate
        # post-hoc weight-transfer stage.
        self.chain=RSSvNextLearnedChainMixtureV1(vertex_feature_dim=d,
                 joint_feature_dim=d,hidden_dim=d)
        self.reciprocal=HumanoidReciprocalChainBoneSkinV1(vertex_feature_dim=d,
                 joint_feature_dim=d,hidden_dim=d,coarse_rounds=4,fine_rounds=8) if reciprocal else None

    def forward(self,*,xyz,normals,identity,carrier,surface_latent,surface_pos,
                rig_latent,rig_pos,bone_endpoints,bone_group_ids,
                bone_geodesic=None,component_ids=None,query_mass=None):
        n=len(xyz);j=len(bone_endpoints)
        c=self.cfg
        if (xyz.shape!=(n,3) or normals.shape!=xyz.shape or identity.shape!=(n,c.surface_dim)
            or carrier.shape!=(n,c.carrier_dim) or bone_endpoints.shape!=(j,2,3)
            or bone_group_ids.shape!=(j,) or bone_group_ids.dtype!=torch.long
            or surface_latent.shape!=(len(surface_pos),c.surface_dim)
            or surface_pos.shape!=(len(surface_latent),3)
            or rig_latent.shape!=(len(rig_pos),c.rig_dim)
            or rig_pos.shape!=(len(rig_latent),3)
            or min(n,j,len(surface_pos),len(rig_pos))<1
            or bool((bone_group_ids< -1).any())):
            raise ValueError("NATIVE_POINT_BONE_ADDRESS")
        vals=(xyz,normals,identity,carrier,surface_latent,surface_pos,
              rig_latent,rig_pos,bone_endpoints)
        if not all(bool(torch.isfinite(x).all()) for x in vals) or len({x.device for x in (*vals,bone_group_ids)})!=1:
            raise ValueError("NATIVE_POINT_BONE_FRAME")
        p=self.point(torch.cat((xyz,normals),-1))+self.identity(identity)+self.carrier(carrier)
        b=self.bone(bone_endpoints.flatten(-2))
        # Use the 64-grid position convention of the released sparse decoder.
        s=self.surface_context(surface_latent)+absolute_position((surface_pos+1)*32,c.context_width)
        r=self.rig_context(rig_latent)+absolute_position((rig_pos+1)*32,c.context_width)
        for layer in self.layers:p,b=layer(p,b,s,r)
        p,b=self.pnorm(p).float(),self.bnorm(b).float()
        # Released code uses normalized cosine and a learned absolute scale,
        # not the paper's unnormalized dot / sqrt(D) formula.
        logits=(self.scale.float().abs()+1.e-9)*(F.normalize(p,dim=-1)@F.normalize(b,dim=-1).T)
        if self.reciprocal is None:
            if bone_geodesic is not None:raise ValueError('RECIPROCAL_NOT_CONFIGURED')
            weights=self.chain(joint_logits=logits,vertex_features=p,joint_features=b,
                               joint_group_ids=bone_group_ids)
        else:
            if bone_geodesic is None or component_ids is None or query_mass is None:
                raise ValueError('RECIPROCAL_NATIVE_GEODESIC_REQUIRED')
            weights=self.reciprocal(joint_logits=logits,vertex_features=p,joint_features=b,
                    joint_group_ids=bone_group_ids,bone_geodesic=bone_geodesic,
                    vertex_component_ids=component_ids,vertex_mass=query_mass)
        return SkinQueryResult(weights,logits,p,b)


@dataclass(frozen=True)
class NativeSurfaceQueries:
    xyz: Tensor
    normals: Tensor
    identity: Tensor
    weights: Tensor


def native_surface_queries(*,vertices,faces,latent,vertex_weights,face_indices,barycentric):
    """Native addresses only. Faces index the same source vertex table as
    latent and skin. No generated mesh, closest point or correspondence.
    """
    n=len(vertices)
    if (vertices.shape!=(n,3) or latent.ndim!=2 or len(latent)!=n
        or vertex_weights.ndim!=2 or len(vertex_weights)!=n
        or faces.ndim!=2 or faces.shape[-1]!=3 or faces.dtype!=torch.long
        or face_indices.ndim!=1 or face_indices.dtype!=torch.long or not len(face_indices)
        or barycentric.shape!=(len(face_indices),3)
        or int(face_indices.min())<0 or int(face_indices.max())>=len(faces)
        or int(faces.min())<0 or int(faces.max())>=n
        or not bool(torch.isfinite(barycentric).all())
        or bool((barycentric<0).any())
        or not torch.allclose(barycentric.sum(-1),torch.ones_like(barycentric[:,0]),atol=1.e-5,rtol=0)
        or not bool(torch.isfinite(vertex_weights).all())
        or bool((vertex_weights<0).any())
        or not torch.allclose(vertex_weights.sum(-1),torch.ones_like(vertex_weights[:,0]),atol=1.e-5,rtol=0)):
        raise ValueError("NATIVE_SKIN_TEACHER_ADDRESS")
    ix=faces[face_indices]
    tri=vertices[ix]
    normal=torch.linalg.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    if bool((normal.norm(dim=-1)<1.e-12).any()):raise ValueError("NATIVE_QUERY_DEGENERATE_FACE")
    w=barycentric[...,None]
    return NativeSurfaceQueries((tri*w).sum(1),F.normalize(normal,dim=-1),
                  (latent[ix]*w).sum(1),(vertex_weights[ix]*w).sum(1))


def soft_skin_loss(pred,target):
    if pred.weights.shape!=target.shape or not bool(torch.isfinite(target).all()):
        raise ValueError("SKIN_TARGET_DOMAIN")
    return -(target*pred.weights.clamp_min(1.e-12).log()).sum(-1).mean()


def indexed_vertex_normals(xyz,faces):
    if not len(faces):raise ValueError("SURFACE_EMPTY_FACE_DOMAIN")
    tri=xyz[faces]
    normal=torch.linalg.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    out=torch.zeros_like(xyz)
    for k in range(3):out=out.index_add(0,faces[:,k],normal)
    if bool((out.norm(dim=-1)<1.e-12).any()):
        # Do not manufacture normal directions for unused/cancelled slots.
        raise ValueError("SURFACE_UNQUALIFIED_VERTEX_NORMAL")
    return F.normalize(out,dim=-1)


def linear_blend_deform(xyz,weights,transforms):
    if transforms.shape[-2:]!=(4,4) or weights.shape!=(len(xyz),len(transforms)):
        raise ValueError("DEFORM_ADDRESS")
    p=torch.cat((xyz,torch.ones_like(xyz[:,:1])),-1)
    return torch.einsum("vj,jab,vb->va",weights,transforms,p)[:,:3]

@torch.no_grad()
def native_geodesic_context(vertices,faces,joint_xyz,parents,*,policy="VERTEX_EDGE_V1",query_faces=None,barycentric=None):
    """One actual indexed surface. Native training uses its own source
    triangles; inference uses decoded triangles. No cross-mesh matching.
    Barycentric interpolation is an approximation of graph distance.
    Native query sampling must be area-uniform for equal query masses.
    """
    d,c=surface_bone_geodesic_for_policy_v1(policy=policy,vertex_xyz=vertices,faces=faces,
        joint_xyz=joint_xyz,joint_parents=parents,return_component_ids=True)
    if query_faces is not None:
        ix=faces[query_faces]
        if barycentric is None or not bool((c[ix]==c[ix][:,:1]).all()):
            raise ValueError("NATIVE_GEODESIC_QUERY_DOMAIN")
        return dict(bone_geodesic=(d[ix]*barycentric[...,None]).sum(1),
                    component_ids=c[ix[:,0]],query_mass=vertices.new_ones(len(ix)))
    tri=vertices[faces]
    area=torch.linalg.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]).norm(dim=-1)/6
    mass=vertices.new_zeros(len(vertices))
    for k in range(3):mass.index_add_(0,faces[:,k],area)
    return dict(bone_geodesic=d,component_ids=c,query_mass=mass)


def indexed_triangle_pose_replay(xyz,weights,transforms,faces,barycentric):
    """Interpolate deformed CORNERS, not weights and rest position separately.

    xyz and weights share one indexed vertex domain. transforms are
    rest-to-posed joint transforms in that same coordinate frame.
    faces are query triangle indices into the supplied vertex domain.
    """
    if (xyz.ndim!=2 or xyz.shape[-1]!=3 or weights.ndim!=2
        or transforms.ndim!=4 or transforms.shape[1:]!=(weights.shape[1],4,4)
        or faces.ndim!=2 or faces.shape[-1]!=3 or faces.dtype!=torch.long
        or not len(faces) or not len(transforms)
        or int(faces.min())<0 or int(faces.max())>=len(xyz)
        or len(weights)!=len(xyz) or barycentric.shape!=(len(faces),3)
        or not all(bool(torch.isfinite(x).all()) for x in (xyz,weights,transforms,barycentric))
        or bool((barycentric<0).any()) or bool((weights<0).any())
        or not torch.allclose(barycentric.sum(-1),torch.ones_like(barycentric[:,0]),atol=1.e-5,rtol=0)
        or not torch.allclose(weights.sum(-1),torch.ones_like(weights[:,0]),atol=1.e-5,rtol=0)):
        raise ValueError("INDEXED_POSE_QUERY_DOMAIN")
    posed=[]
    for t in transforms:
        corners=linear_blend_deform(xyz,weights,t)[faces]
        posed.append((corners*barycentric[...,None]).sum(1))
    return torch.stack(posed)
