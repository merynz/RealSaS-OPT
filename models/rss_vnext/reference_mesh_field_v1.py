"""Independent point/voxel -> triplane -> continuous field candidate.
Paper-level mechanism only. No upstream code or weights. Internal dimensions
are explicit choices; TailorRig's unpublished field internals are not asserted.
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MeshFieldConfig:
    voxel_resolution: int
    plane_resolution: int
    downsample: int
    point_width: int
    transformer_width: int
    heads: int
    layers: int
    width: int = 512
    sample_count: int = 16384
    global_count: int = 512

    def __post_init__(self):
        if min(vars(self).values()) < 1 or self.voxel_resolution < 2 or self.plane_resolution < 2 or self.downsample & (self.downsample-1) or self.plane_resolution % self.downsample or self.transformer_width % self.heads or self.global_count > self.sample_count:
            raise ValueError('REFERENCE_FIELD_CONFIG')


def mean_bins(features, indices, count):
    b, n, d = features.shape
    out = features.new_zeros(b,count,d).scatter_add(1,indices[...,None].expand(-1,-1,d),features)
    mass = features.new_zeros(b,count,1).scatter_add(1,indices[...,None],features.new_ones(b,n,1))
    return out / mass.clamp_min(1)


def farthest_points(xyz, count):
    if not 0 < count <= xyz.shape[1]: raise ValueError('REFERENCE_FPS_COUNT')
    with torch.no_grad():
        b,n,_=xyz.shape
        index=(xyz-xyz.mean(1,keepdim=True)).square().sum(-1).argmax(-1)
        minimum=xyz.new_full((b,n),torch.inf)
        used=torch.zeros((b,n),device=xyz.device,dtype=torch.bool)
        batch=torch.arange(b,device=xyz.device)
        result=[]
        for _ in range(count):
            result.append(index)
            used[batch,index]=True
            d=(xyz-xyz[batch,index][:,None]).square().sum(-1)
            minimum=torch.minimum(minimum,d)
            index=minimum.masked_fill(used,-torch.inf).argmax(-1)
        return torch.stack(result,1)


def _xyz(x):
    if x.ndim!=3 or x.shape[-1]!=3 or not torch.is_floating_point(x) or not bool(torch.isfinite(x).all()) or bool((x.norm(dim=-1)>1.00001).any()):
        raise ValueError('REFERENCE_FIELD_UNIT_BALL')


def query_planes(planes, xyz):
    """XY/XZ/YZ, grid_sample x=first axis/y=second axis, summed features."""
    _xyz(xyz)
    if planes.ndim!=5 or planes.shape[:2]!=(len(xyz),3): raise ValueError('REFERENCE_FIELD_PLANES')
    return sum(F.grid_sample(planes[:,i],xyz[...,list(axes)][:,:,None],mode='bilinear',padding_mode='border',align_corners=True).squeeze(-1).transpose(1,2) for i,axes in enumerate(((0,1),(0,2),(1,2))))


class ContinuousMeshField(nn.Module):
    def __init__(self,config):
        super().__init__(); self.config=config; c=config; p=c.point_width; h=c.transformer_width
        self.point=nn.Sequential(nn.Linear(6,p),nn.GELU(),nn.Linear(p,p))
        self.voxel=nn.Sequential(nn.Conv3d(p,p,3,padding=1),nn.GELU(),nn.Conv3d(p,p,3,padding=1))
        self.fuse=nn.Linear(2*p,p)
        down=[nn.Conv2d(p,h,3,padding=1),nn.GELU()]
        up=[]
        for _ in range(c.downsample.bit_length()-1):
            down.extend((nn.Conv2d(h,h,4,stride=2,padding=1),nn.GELU()))
            up.extend((nn.ConvTranspose2d(h,h,4,stride=2,padding=1),nn.GELU()))
        self.down=nn.Sequential(*down); self.up=nn.Sequential(*up,nn.Conv2d(h,c.width,1))
        r=c.plane_resolution//c.downsample
        self.position=nn.Parameter(torch.zeros(1,3*r*r,h)); nn.init.normal_(self.position,std=.02)
        self.context=nn.TransformerEncoder(nn.TransformerEncoderLayer(h,c.heads,4*h,dropout=0.,activation='gelu',batch_first=True,norm_first=True),c.layers,enable_nested_tensor=False)

    def encode(self,xyz,normals):
        _xyz(xyz); c=self.config; b,n,_=xyz.shape
        if n!=c.sample_count or normals.shape!=xyz.shape or not bool(torch.isfinite(normals).all()): raise ValueError('REFERENCE_FIELD_SAMPLE_DOMAIN')
        p=self.point(torch.cat((xyz,normals),-1)); r=c.voxel_resolution
        q=((xyz+1)*(r-1)/2).round().long().clamp(0,r-1); x,y,z=q.unbind(-1)
        bins=mean_bins(p,(z*r+y)*r+x,r**3).transpose(1,2).reshape(b,c.point_width,r,r,r)
        voxel=self.voxel(bins)
        local=F.grid_sample(voxel,xyz[:,:,None,None],mode='bilinear',padding_mode='border',align_corners=True).reshape(b,c.point_width,n).transpose(1,2)
        p=self.fuse(torch.cat((p,local),-1)); r=c.plane_resolution
        q=((xyz+1)*(r-1)/2).round().long().clamp(0,r-1)
        planes=torch.stack([mean_bins(p,q[...,j]*r+q[...,i],r*r).transpose(1,2).reshape(b,c.point_width,r,r) for i,j in ((0,1),(0,2),(1,2))],1)
        low=self.down(planes.flatten(0,1)); s=low.shape[-1]; h=c.transformer_width
        tokens=low.reshape(b,3,h,s*s).permute(0,1,3,2).reshape(b,3*s*s,h)
        tokens=self.context(tokens+self.position)
        high=self.up(tokens.reshape(b,3,s*s,h).permute(0,1,3,2).reshape(b*3,h,s,s))
        return high.reshape(b,3,c.width,r,r)

    def forward(self,xyz,normals,vertices):
        planes=self.encode(xyz,normals)
        indices=farthest_points(xyz,self.config.global_count)
        global_xyz=xyz.gather(1,indices[...,None].expand(-1,-1,3))
        return dict(planes=planes,global_features=query_planes(planes,global_xyz),dense_features=query_planes(planes,vertices),global_indices=indices,global_xyz=global_xyz)
