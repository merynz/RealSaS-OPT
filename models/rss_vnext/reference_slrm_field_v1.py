from __future__ import annotations

"""Reference field ABI, mathematically reimplemented without vendoring renderer code.

The carrier here is concatenated sampled triplane features (240 dimensions).
Legacy 384-dimensional residual H readouts are not compatible by shape or semantics.
"""
from dataclasses import dataclass
from typing import Mapping
import torch
from torch import Tensor, nn
import torch.nn.functional as F

ROLE_ORDER = ("hair","face","body","cloth")
PLANE_ORDER = ("XY","XZ","ZY")
BODY_EXTENT = (1.4,1.4,2.1)
BODY_CELLS = (100,100,150)
HIGHRES_BODY_CELLS = (256,256,384)
FC_WEIGHT_SCALE = .5
FC_RAW_SCALE = .1
DEFORMATION_MULTIPLIER = 4.
PROFILE = "REFERENCE_SLRM_XY_XZ_ZY_CONCAT240_V1"


def sample_reference_carrier_v1(planes: Tensor, xyz: Tensor) -> Tensor:
    if (planes.ndim!=5 or planes.shape[1:3]!=(3,80)
        or xyz.ndim!=3 or xyz.shape[0]!=planes.shape[0] or xyz.shape[-1]!=3
        or xyz.device!=planes.device or not xyz.is_floating_point()
        or not planes.is_floating_point() or not bool(torch.isfinite(xyz).all())):
        raise ValueError("REFERENCE_FIELD_SAMPLE_DOMAIN")
    b,_,c,h,w=planes.shape
    x,y,z=xyz.unbind(-1)
    uv=torch.stack((torch.stack((x,y),-1),torch.stack((x,z),-1),
                    torch.stack((z,y),-1)),1)
    uv=uv.reshape(b*3,1,xyz.shape[1],2).to(planes.dtype)
    sampled=F.grid_sample(planes.reshape(b*3,c,h,w),uv,
                          mode="bilinear",padding_mode="zeros",align_corners=False)
    return sampled.reshape(b,3,c,xyz.shape[1]).permute(0,3,1,2).reshape(b,xyz.shape[1],240)


def _mlp(in_dim, out_dim):
    widths=(in_dim,64,64,64,out_dim)
    layers=[]
    for i,(a,b) in enumerate(zip(widths,widths[1:])):
        layer=nn.Linear(a,b)
        nn.init.zeros_(layer.bias)
        layers.append(layer)
        if i<3:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def reference_rgb(logits):
    return 1.002*logits.sigmoid()-.001


class ReferenceNeRFFieldV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=_mlp(240,4)
        self.semantic_net=_mlp(240,4)

    def forward(self, planes, xyz):
        h=sample_reference_carrier_v1(planes,xyz)
        raw=self.net(h)
        logits=self.semantic_net(h)
        return dict(H=h,sigma=raw[...,:1],rgb=reference_rgb(raw[...,1:]),
                    semantic_logits=logits,semantic=logits.softmax(-1))

    def restore_ancestor(self, checkpoint: Mapping):
        source=checkpoint.get("state_dict")
        if not isinstance(source,Mapping):
            raise ValueError("REFERENCE_NERF_ANCESTOR_STATE")
        prefix="lrm_generator.synthesizer.decoder."
        inherited={k[len(prefix):]:v for k,v in source.items() if k.startswith(prefix)}
        expected={k:v for k,v in self.state_dict().items() if k.startswith("net.")}
        if set(inherited)!=set(expected):
            raise ValueError("REFERENCE_NERF_ANCESTOR_KEYS")
        for k,v in inherited.items():
            if (not isinstance(v,Tensor) or v.shape!=expected[k].shape
                or not v.is_floating_point() or not bool(torch.isfinite(v).all())):
                raise ValueError("REFERENCE_NERF_ANCESTOR_TENSOR:"+k)
        info=self.load_state_dict(inherited,strict=False)
        if set(info.missing_keys)!={k for k in self.state_dict() if k.startswith("semantic_net.")} or info.unexpected_keys:
            raise ValueError("REFERENCE_NERF_ANCESTOR_LOAD")
        return tuple(sorted(inherited))


class ReferenceMeshFieldV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.net_sdf=_mlp(240,1)
        self.net_rgb=_mlp(240,3)
        self.net_deformation=_mlp(240,3)
        self.net_weight=_mlp(8*240,21)
        self.semantic_net=_mlp(240,4)

    def forward(self,planes,xyz):
        h=sample_reference_carrier_v1(planes,xyz)
        logits=self.semantic_net(h)
        return dict(H=h,field=self.net_sdf(h).squeeze(-1),
                    rgb=reference_rgb(self.net_rgb(h)),semantic_logits=logits,
                    semantic=logits.softmax(-1),
                    deformation_raw=self.net_deformation(h))

    def cube_parameters(self,corner_h):
        if corner_h.ndim!=4 or corner_h.shape[-2:]!=(8,240):
            raise ValueError("REFERENCE_FIELD_CUBE_CARRIER")
        return FC_RAW_SCALE*self.net_weight(corner_h.flatten(-2))


def reference_semantic_signed_v1(field, probability, level):
    if (type(level) is not int or level not in (0,1,2) or probability.shape!=(*field.shape,4)):
        raise ValueError("REFERENCE_FIELD_SEMANTIC_LEVEL")
    if level==0:
        return field
    keep=(1,2,3) if level==1 else (1,2)
    drop=(0,) if level==1 else (0,3)
    return torch.maximum(field,probability[...,list(drop)].amax(-1)-probability[...,list(keep)].amax(-1))


@dataclass(frozen=True)
class ReferenceGridV1:
    cells: tuple[int,int,int]=BODY_CELLS
    extent: tuple[float,float,float]=BODY_EXTENT
    def validate(self):
        from .sparse_layer_sign_scan_v1 import qualify_sparse_resolution_v1
        qualify_sparse_resolution_v1(self.cells)
        import math
        if (type(self.extent) is not tuple or len(self.extent)!=3
            or any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in self.extent)):
            raise ValueError("REFERENCE_GRID_EXTENT")
        return self

    def xyz(self,ids,*,dtype=torch.float32):
        self.validate()
        nx,ny,nz=self.cells
        if (ids.ndim!=1 or ids.dtype!=torch.long or
            bool((ids<0).any()) or bool((ids>=(nx+1)*(ny+1)*(nz+1)).any())):
            raise ValueError("REFERENCE_GRID_VERTEX_ID")
        idx=torch.stack((ids//((ny+1)*(nz+1)),ids//(nz+1)%(ny+1),ids%(nz+1)),dim=-1)
        # Published grid rounds the unit lattice to 5 decimals before centering.
        unit=torch.round(idx.float()/idx.new_tensor(self.cells).float()*1e5)/1e5-.5
        return (unit*unit.new_tensor(self.extent)).to(dtype)

    def deform(self, xyz, raw):
        if xyz.shape!=raw.shape or xyz.shape[-1]!=3:
            raise ValueError("REFERENCE_GRID_DEFORMATION_DOMAIN")
        return xyz+raw.tanh()/(self.cells[2]*DEFORMATION_MULTIPLIER)


def render_reference_midpoints_v1(*, rgb, sigma, probability, depth, level):
    """Released renderer math, including its epsilon-renormalized semantic output."""
    if (type(level) is not int or level not in (0,1,2)
        or depth.ndim!=4 or depth.shape[-1]!=1 or depth.shape[-2]<2
        or sigma.shape!=depth.shape or rgb.shape!=(*depth.shape[:-1],3)
        or probability.shape!=(*depth.shape[:-1],4)
        or not bool((depth[...,1:,:]>=depth[...,:-1,:]).all())):
        raise ValueError("REFERENCE_RAY_MIDPOINT_DOMAIN")
    def mid(t):
        return (t[...,1:,:]+t[...,:-1,:])*.5
    alpha=-torch.expm1(-F.softplus(mid(sigma)-1)*(depth[...,1:,:]-depth[...,:-1,:]))
    p=mid(probability)
    if level:
        keep=p.new_tensor([0.,1.,1.,1. if level==1 else 0.])
        mass=(p*keep).sum(-1,keepdim=True)
        alpha=alpha*mass
        p=((p+1e-6)*keep)/(mass+1e-6)
    trans=torch.cumprod(torch.cat((torch.ones_like(alpha[...,:1,:]),1-alpha+1e-10),-2),-2)[...,:-1,:]
    weights=alpha*trans
    opacity=weights.sum(-2)
    d=(weights*mid(depth)).sum(-2)
    return dict(rgb=(weights*mid(rgb)).sum(-2)+1-opacity,
                depth=d.clamp(depth.min(),depth.max()),
                semantic=(weights*p).sum(-2),alpha=opacity,weights=weights)


def reference_ray_bounds_v1(origin, direction):
    """Slab intersection of the reference [-1,1]^3 box."""
    if (origin.shape!=direction.shape or origin.ndim!=3 or origin.shape[-1]!=3
        or not bool(torch.isfinite(origin).all() and torch.isfinite(direction).all())
        or not bool((direction.norm(dim=-1)>0).all())):
        raise ValueError("REFERENCE_RAY_DOMAIN")
    parallel=direction==0
    safe=torch.where(parallel,torch.ones_like(direction),direction)
    a=(-1-origin)/safe
    b=(1-origin)/safe
    inside=(origin>=-1)&(origin<=1)
    near=torch.where(parallel,torch.where(inside,-torch.inf,torch.inf),torch.minimum(a,b)).amax(-1,keepdim=True)
    far=torch.where(parallel,torch.where(inside,torch.inf,-torch.inf),torch.maximum(a,b)).amin(-1,keepdim=True)
    valid=far>near
    # Reference code uses min valid start and max valid start for misses.
    # Entirely missed batches have a separate explicit white result.
    if bool(valid.any()):
        lo,hi=near[valid].min(),near[valid].max()
        near=torch.where(valid,near,lo)
        far=torch.where(valid,far,hi)
    else:
        near=torch.zeros_like(near)
        far=torch.ones_like(far)
    return near,far,valid


@torch.no_grad()
def reference_importance_depths_v1(depth, weights, *, generator=None, count=64):
    if depth.ndim!=4 or depth.shape[-1]!=1 or depth.shape[-2]<4 or weights.shape!=(*depth.shape[:-2],depth.shape[-2]-1,1):
        raise ValueError("REFERENCE_IMPORTANCE_SHAPE")
    b,r,s,_=depth.shape
    # Max/average smoothing, then discard endpoint intervals as in released code.
    w=weights.reshape(b*r,1,s-1)
    w=F.avg_pool1d(F.max_pool1d(w,2,1,padding=1),2,1).reshape(b*r,s-1)
    w=w[:,1:-1]+.01+1e-5
    pdf=w/w.sum(-1,keepdim=True)
    cdf=torch.cat((torch.zeros_like(pdf[:,:1]),pdf.cumsum(-1)),dim=-1)
    bins=((depth[...,1:,:]+depth[...,:-1,:])*.5).reshape(b*r,s-1)
    u=torch.rand((b*r,count),device=depth.device,generator=generator).contiguous()
    i=torch.searchsorted(cdf.contiguous(),u,right=True)
    l=(i-1).clamp(0,w.shape[-1])
    h=i.clamp(0,w.shape[-1])
    cl,ch=cdf.gather(1,l),cdf.gather(1,h)
    bl,bh=bins.gather(1,l),bins.gather(1,h)
    width=ch-cl
    t=(u-cl)/torch.where(width<1e-5,torch.ones_like(width),width)
    return (bl+t*(bh-bl)).reshape(b,r,count,1)


def render_reference_rays_v1(field: ReferenceNeRFFieldV1, planes, origin, direction,
                             *, level, generator=None):
    """64 stratified + 64 inverse-CDF samples; gradients through both queries."""
    near,far,valid=reference_ray_bounds_v1(origin,direction)
    b,r,_=origin.shape
    frac=torch.linspace(0,1,64,device=origin.device,dtype=origin.dtype).view(1,1,64,1)
    interval=(far-near).unsqueeze(-2)
    jitter=torch.rand((b,r,64,1),device=origin.device,dtype=origin.dtype,generator=generator)/63
    z=near.unsqueeze(-2)+(frac+jitter)*interval
    def query(depth):
        xyz=origin.unsqueeze(-2)+direction.unsqueeze(-2)*depth
        inside=((xyz>=-1)&(xyz<=1)).all(-1,keepdim=True)&valid.unsqueeze(-2)
        out=field(planes,xyz.reshape(b,-1,3))
        result={}
        for key in ("rgb","sigma","semantic"):
            value=out[key].reshape(b,r,depth.shape[-2],-1)
            fill=torch.finfo(value.dtype).min/3 if key=="sigma" else 0.
            result[key]=torch.where(inside,value,fill)
        return result
    coarse=query(z)
    m=render_reference_midpoints_v1(rgb=coarse["rgb"],sigma=coarse["sigma"],
                                    probability=coarse["semantic"],depth=z,level=level)
    fine_z=reference_importance_depths_v1(z,m["weights"],generator=generator)
    fine=query(fine_z)
    depths,order=torch.cat((z,fine_z),-2).sort(dim=-2)
    merged={}
    for k in coarse:
        v=torch.cat((coarse[k],fine[k]),-2)
        merged[k]=v.gather(-2,order.expand(*order.shape[:-1],v.shape[-1]))
    result=render_reference_midpoints_v1(rgb=merged["rgb"],sigma=merged["sigma"],
                                        probability=merged["semantic"],depth=depths,level=level)
    result["sample_depths"]=depths
    return result


def extract_reference_dense_mesh_v1(field: ReferenceMeshFieldV1, planes, extractor, *,
                                     grid: ReferenceGridV1=ReferenceGridV1(), level=0,
                                     training=False, query_chunk=16384):
    """Native coordinate/field adapter to pinned FC, no fabricated zero crossings."""
    from models.iris.vnext.flexicubes_v1 import PinnedFlexiCubesV1
    grid.validate()
    if (not isinstance(extractor,PinnedFlexiCubesV1) or extractor.weight_scale!=FC_WEIGHT_SCALE
        or extractor.device!=planes.device or planes.shape[0]!=1):
        raise ValueError("REFERENCE_MESH_PINNED_FC_SCALE")
    nx,ny,nz=grid.cells
    if nx*ny*nz>1_500_000:
        raise ValueError("REFERENCE_MESH_DENSE_BUDGET_USE_PROPOSAL")
    _,cubes=extractor.construct_iris_grid(grid.cells)
    ids=torch.arange((nx+1)*(ny+1)*(nz+1),device=planes.device)
    xyz=grid.xyz(ids)
    from torch.utils.checkpoint import checkpoint
    def vertex_query(pl,pts):
        out=field(pl,pts[None])
        return reference_semantic_signed_v1(out["field"],out["semantic"],level)[0],out["deformation_raw"][0]
    def cube_query(pl,pts,indices):
        h=sample_reference_carrier_v1(pl,pts[indices.flatten()][None])
        return field.cube_parameters(h.reshape(1,len(indices),8,240))[0]
    def execute(fn,*args):
        return checkpoint(fn,*args,use_reentrant=False) if training else fn(*args)
    sampled=[execute(vertex_query,planes,part) for part in xyz.split(query_chunk)]
    f=torch.cat([p[0] for p in sampled],0)
    raw_delta=torch.cat([p[1] for p in sampled],0)
    if not bool((f<0).any() and (f>=0).any()):
        raise ValueError("REFERENCE_MESH_NO_SIGN_CROSSING")
    # Compute the same dense cube weights in chunks, without storing a
    # full-grid 240D carrier or the entire per-cube hidden activation tape.
    raw=torch.cat([execute(cube_query,planes,xyz,indices) for indices in cubes.split(2048)],0)
    vertices,faces,l_dev=extractor.extract(vertices_iris=grid.deform(xyz,raw_delta),
                field=f,cubes=cubes,raw_parameters=raw,resolution=grid.cells,training=training)
    return dict(xyz=vertices,faces=faces,regularizer=l_dev,field=f,
                grid_xyz=xyz,cube_parameters=raw,carrier=field(planes,vertices[None])["H"])


def reference_grid_signed_query_v1(field,planes,xyz,grid,level):
    """Released isolated cloth/hair halo on the actual extraction lattice."""
    p=field(planes,xyz)
    if level in (0,1,2):
        return reference_semantic_signed_v1(p["field"],p["semantic"],level)
    if type(level) is not int or level not in (3,4):
        raise ValueError("REFERENCE_FIELD_EXTRACTION_LEVEL")
    role=3 if level==3 else 0
    indices=torch.round((xyz/xyz.new_tensor(grid.extent)+.5)*xyz.new_tensor(grid.cells)).long()
    limits=indices.new_tensor(grid.cells)
    if bool(((indices<0)|(indices>limits)).any()):
        raise ValueError("REFERENCE_FIELD_HALO_GRID_DOMAIN")
    halo=p["semantic"].argmax(-1)==role
    for axis in range(3):
        for step in (-1,1):
            shifted=indices.clone()
            shifted[...,axis]+=step
            valid=((shifted>=0)&(shifted<=limits)).all(-1)
            shifted=torch.minimum(torch.maximum(shifted,torch.zeros_like(shifted)),limits)
            pos=(torch.round(shifted.float()/limits.float()*1e5)/1e5-.5)*xyz.new_tensor(grid.extent)
            q=field(planes,pos)["semantic"].argmax(-1)==role
            halo=halo|(valid&q)
    excluded=[i for i in range(4) if i!=role]
    clipped=torch.maximum(p["field"],p["semantic"][...,excluded].amax(-1)-p["semantic"][...,role])
    return torch.where(halo,p["field"],clipped)


@torch.no_grad()
def extract_reference_proposal_mesh_v1(field: ReferenceMeshFieldV1, planes, extractor, *,
    coarse_cells, grid: ReferenceGridV1=ReferenceGridV1(HIGHRES_BODY_CELLS),
    level=0, query_chunk=16384):
    """Paper proposal with reference metric grid and pinned sparse FlexiCubes.

    Independent of the legacy [-1,1] geometry ABI. Never an exhaustive proof.
    """
    from models.iris.vnext.flexicubes_v1 import PinnedFlexiCubesV1
    from .experts.iris.vnext.flexicubes_sparse_v1 import (
        compact_active_grid_v1, PinnedSparseFlexiCubesV1,
    )
    from .reference_signed_geometry_v1 import scan_reference_proposal_v1
    from hashlib import sha256
    grid.validate()
    if (not isinstance(extractor,PinnedFlexiCubesV1) or extractor.weight_scale!=FC_WEIGHT_SCALE
        or extractor.device!=planes.device or planes.shape[0]!=1):
        raise ValueError("REFERENCE_MESH_PINNED_FC_SCALE")
    def metric(normalized):
        unit=torch.round((normalized.float()+1)*.5*1e5)/1e5-.5
        return unit*unit.new_tensor(grid.extent)
    def coarse_query(x):
        return field(planes,metric(x))["field"]
    def fine_query(x):
        return reference_grid_signed_query_v1(field,planes,metric(x),grid,level)
    negative,observed,global_cubes=scan_reference_proposal_v1(
        fine_query,coarse_resolution=coarse_cells,resolution=grid.cells,
        device=planes.device,scene_dtype=torch.float32,query_chunk=query_chunk,
        coarse_query_signed_field=coarse_query)
    global_cubes=global_cubes.to(planes.device)
    if len(global_cubes)>2_000_000:
        raise ValueError("REFERENCE_MESH_PROPOSAL_BUDGET")
    ids,cubes,_=compact_active_grid_v1(global_cubes,grid.cells)
    xyz=grid.xyz(ids)
    fs,ds=[],[]
    for part in xyz.split(query_chunk):
        p=field(planes,part[None])
        fs.append(reference_grid_signed_query_v1(field,planes,part[None],grid,level)[0])
        ds.append(p["deformation_raw"][0])
    f=torch.cat(fs).float()
    delta=torch.cat(ds).float()
    params=[]
    for part in cubes.split(2048):
        h=sample_reference_carrier_v1(planes,xyz[part.flatten()][None])
        params.append(field.cube_parameters(h.reshape(1,len(part),8,240))[0])
    raw=torch.cat(params).float()
    vertices,faces,reg=PinnedSparseFlexiCubesV1(extractor).extract(
        vertices_iris=grid.deform(xyz,delta),field=f,cubes=cubes,
        raw_parameters=raw,global_cube_ids=global_cubes,global_vertex_ids=ids,
        exhaustive_negative_grid=None,proposal_negative_grid=negative,
        proposal_observed_grid=observed,resolution=grid.cells,training=False)
    return dict(xyz=vertices,faces=faces,regularizer=reg,field=f,grid_xyz=xyz,
                cube_parameters=raw,global_vertex_ids=ids,global_cube_ids=global_cubes,
                proposal_evaluated_vertices=int(observed.sum()),
                proposal_observed_sign_sha256=sha256(observed.numpy().tobytes()+
                                                   negative.numpy().tobytes()).hexdigest(),
                authority="UNQUALIFIED_REFERENCE_PROPOSAL_MESH")
