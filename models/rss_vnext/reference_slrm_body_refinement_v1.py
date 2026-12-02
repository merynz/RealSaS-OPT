from __future__ import annotations

"""Body-only reference refinement with native continuous remeshing.

The released optimizer/remesher is loaded from pinned source, not vendored.
Raster and projection are first-party adapters, not claims of CUDA parity.
All generated targets remain prediction evidence, never native source truth.
"""
from dataclasses import dataclass
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
import sys
import types
import torch
from torch import Tensor
import torch.nn.functional as F

from .reference_slrm_representation_v1 import verify_git_blobs
from .reference_slrm_nerf_trainer_v1 import native_render_tensor_sha256_v1, digest_json
from .realsas_flexicubes_mesh_render_v1 import stage3_default_raster_backend_v1
from models.iris.vnext.flexicubes_v1 import vertex_normals_v1

SOURCE_FILES={"refine/opt.py":"06f7160b6fac281dc6de40acc871403cd2b10636",
              "refine/remesh.py":"4aca51e300a77e6528fd5eaa234a0dbc3be44529"}
SCHEMA="BUSTED.ReferenceBodyRefinement.v1"
AUTHORITY="GENERATED_GUIDANCE_NOT_NATIVE_TRUTH"
NORMAL_WEIGHTS=(2.,.8,.8,2.,.8,.8)
COLOR_WEIGHTS=(2.,.5,0.,1.,0.,.5)


def load_pinned_mesh_optimizer_v1(root):
    root=verify_git_blobs(root,SOURCE_FILES)
    package="_busted_reference_remesh_06f7160"
    # Unique package namespace avoids import of unrelated refine modules.
    old={name:m for name,m in sys.modules.items() if name==package or name.startswith(package+".")}
    if old:
        raise ValueError("REFERENCE_REMESH_ALREADY_LOADED")
    pkg=types.ModuleType(package)
    pkg.__path__=[str(root/"refine")]
    sys.modules[package]=pkg
    try:
        for name in ("remesh","opt"):
            spec=spec_from_file_location(package+"."+name,root/"refine"/(name+".py"))
            if spec is None or spec.loader is None:
                raise ValueError("REFERENCE_REMESH_MODULE")
            mod=module_from_spec(spec)
            sys.modules[spec.name]=mod
            spec.loader.exec_module(mod)
        return sys.modules[package+".opt"].MeshOptimizer
    finally:
        for name in list(sys.modules):
            if name==package or name.startswith(package+"."):
                del sys.modules[name]


@dataclass(frozen=True)
class GeneratedRefinementBankV1:
    rgb:Tensor              # [6,H,W,3] straight RGB
    alpha:Tensor            # [6,H,W,1]
    normal_world:Tensor     # [6,H,W,3] signed world XYZ
    normal_valid:Tensor     # [6,H,W] bool
    c2w:Tensor              # [6,4,4] Blender camera-to-world
    ortho_extent:Tensor     # [6] full width, not radius
    def validate(self):
        if (self.rgb.ndim!=4 or self.rgb.shape[0]!=6 or self.rgb.shape[-1]!=3
            or self.rgb.shape[1]!=self.rgb.shape[2] or self.alpha.shape!=(*self.rgb.shape[:-1],1)
            or self.normal_world.shape!=self.rgb.shape or self.normal_valid.shape!=self.rgb.shape[:-1]
            or self.normal_valid.dtype!=torch.bool or self.c2w.shape!=(6,4,4)
            or self.ortho_extent.shape!=(6,)):
            raise ValueError("REFERENCE_REFINE_BANK_SHAPE")
        ts=(self.rgb,self.alpha,self.normal_world,self.c2w,self.ortho_extent)
        if any(x.dtype!=torch.float32 or x.device!=self.rgb.device or not bool(torch.isfinite(x).all()) for x in ts):
            raise ValueError("REFERENCE_REFINE_BANK_VALUES")
        if (self.normal_valid.device!=self.rgb.device or not bool(self.normal_valid.any())
            or not bool(((self.rgb>=0)&(self.rgb<=1)).all() and ((self.alpha>=0)&(self.alpha<=1)).all())
            or not bool((self.ortho_extent>0).all()) or bool((self.normal_valid & (self.alpha[...,0]<=0)).any())):
            raise ValueError("REFERENCE_REFINE_BANK_MASK")
        r=self.c2w[:,:3,:3]
        if (not torch.allclose(r.transpose(-1,-2)@r,torch.eye(3,device=r.device).expand_as(r),atol=1e-4,rtol=0)
            or not torch.allclose(torch.linalg.det(r),torch.ones(6,device=r.device),atol=1e-4,rtol=0)
            or not torch.allclose(self.c2w[:,3],self.c2w.new_tensor([0,0,0,1]).expand(6,4))):
            raise ValueError("REFERENCE_REFINE_CAMERA")
        norms=self.normal_world[self.normal_valid].norm(dim=-1)
        if not torch.allclose(norms,torch.ones_like(norms),atol=1e-3,rtol=0):
            raise ValueError("REFERENCE_REFINE_NORMAL")
        return self

    def digest(self):
        self.validate()
        return digest_json({k:native_render_tensor_sha256_v1(getattr(self,k)) for k in
             ("rgb","alpha","normal_world","normal_valid","c2w","ortho_extent")})


def _mesh_check(v,f):
    if (v.ndim!=2 or v.shape[-1]!=3 or v.dtype!=torch.float32 or not bool(torch.isfinite(v).all())
        or f.ndim!=2 or f.shape[-1]!=3 or f.dtype!=torch.long or v.device!=f.device
        or len(v)<3 or not len(f) or int(f.min())<0 or int(f.max())>=len(v)
        or len(v)>250000 or len(f)>250000):
        raise ValueError("REFERENCE_REFINE_MESH_BUDGET_OR_DOMAIN")


def qualify_refinement_bank_v1(bank,receipt,*,mesh_digest,roles,topology_stage):
    bank.validate()
    if (topology_stage!="PRE_RIG_PRE_SKIN_PRE_UV"
        or tuple(roles)!=("face","body")
        or receipt.get("schema")!=SCHEMA
        or receipt.get("authority")!=AUTHORITY
        or receipt.get("semantic_level")!=2
        or receipt.get("guidance_sha256")!=bank.digest()
        or receipt.get("input_mesh_sha256")!=mesh_digest
        or receipt.get("generated_model_prediction_as_teacher") is not False
        or receipt.get("camera_normal_alignment_qualified") is not True):
        raise ValueError("REFERENCE_REFINE_AUTHORITY_OR_STAGE")
    for k in ("generating_checkpoint_sha256","conditioning_sha256","camera_policy_sha256"):
        s=receipt.get(k)
        if not isinstance(s,str) or len(s)!=64 or any(c not in "0123456789abcdef" for c in s):
            raise ValueError("REFERENCE_REFINE_GUIDANCE_IDENTITY")
    return digest_json(dict(receipt))


def ortho_clip_v1(v,c2w,extent):
    local=(v-c2w[:3,3])@c2w[:3,:3]
    depth=-local[:,2]
    if not bool((depth>0).all()):
        raise ValueError("REFERENCE_REFINE_CAMERA_CLIP")
    lo,hi=depth.detach().min()-.05,depth.detach().max()+.05
    return torch.cat((2*local[:,:2]/extent,
                      (2*(depth-lo)/(hi-lo)-1)[:,None],torch.ones_like(depth[:,None])),-1)[None]


def _raster(v,f,bank,index):
    dr=stage3_default_raster_backend_v1(v.device)
    if dr is None:
        raise ValueError("REFERENCE_REFINE_DEVICE")
    clip=ortho_clip_v1(v,bank.c2w[index],bank.ortho_extent[index])
    rast,_=dr.rasterize(dr.RasterizeCudaContext(),clip,f,(bank.rgb.shape[1],bank.rgb.shape[2]))
    return dr,clip,rast


def render_normals_v1(v,f,bank,normals=None):
    normals=vertex_normals_v1(v,f) if normals is None else normals
    alpha,normal=[],[]
    for i in range(6):
        dr,clip,rast=_raster(v,f,bank,i)
        n,_=dr.interpolate(normals[None],rast,f)
        cover=(rast[...,3:4]>0).float()
        n=F.normalize(n,dim=-1)*cover
        value=dr.antialias(torch.cat((n,cover),-1),rast,clip,f)[0].flip(0)
        alpha.append(value[...,3:4])
        normal.append(value[...,:3])
    return torch.stack(normal),torch.stack(alpha)


def refinement_loss_v1(normal,alpha,target_normal,target_alpha,valid,*,mask_weight=1.,normal_weight=1.):
    if normal.shape!=target_normal.shape or alpha.shape!=target_alpha.shape or valid.shape!=normal.shape[:-1]:
        raise ValueError("REFERENCE_REFINE_LOSS_SHAPE")
    mask=((alpha-target_alpha).square().flatten(1).mean(-1)).sum()
    err=(normal-target_normal).square().sum(-1)
    n=(err*valid*target_alpha[...,0]).flatten(1).mean(-1).sum()
    return mask_weight*mask+normal_weight*n


@torch.no_grad()
def project_visible_vertex_values_v1(v,f,bank,values,valid,original,*,weights,cos_power,threshold,below):
    """Reference visibility, front-facing face filter, view-angle weighted projection.

    Low confidence preserves the reconstructed field; not unseen texture GT.
    Per-vertex values are not UV atlas texels.
    """
    _mesh_check(v,f)
    if (values.shape!=bank.rgb.shape or valid.shape!=bank.normal_valid.shape
        or original.shape!=v.shape or cos_power not in (1,2) or below not in ("original","smooth")
        or len(weights)!=6 or threshold<=0):
        raise ValueError("REFERENCE_REFINE_PROJECTION_DOMAIN")
    n=vertex_normals_v1(v,f)
    tri=v[f]
    fn=F.normalize(torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1),dim=-1)
    total=torch.zeros_like(v)
    counts=torch.zeros_like(v[:,:1])
    for i,weight in enumerate(weights):
        if weight==0:
            continue
        _,clip,rast=_raster(v,f,bank,i)
        ids=torch.unique(rast[...,3].long()-1)
        ids=ids[ids>=0]
        view=-bank.c2w[i,:3,2]
        ids=ids[(fn[ids]*view).sum(-1)<-.05]
        if not len(ids):
            continue
        verts=torch.unique(f[ids].flatten())
        xy=clip[0,verts,:2]
        inside=(xy.abs()<=1).all(-1)
        verts,xy=verts[inside],xy[inside]
        if not len(verts):
            continue
        uv=torch.stack((xy[:,0],-xy[:,1]),-1).reshape(1,1,-1,2)
        channels=torch.cat((values[i],bank.alpha[i]*valid[i,...,None]),-1)
        sample=F.grid_sample(channels.permute(2,0,1)[None],uv,align_corners=False,
                    mode="bilinear",padding_mode="reflection")[0,:,0].T
        confidence=weight*(n[verts]*view).sum(-1).abs().pow(cos_power)[:,None]*sample[:,3:]
        counts.index_add_(0,verts,confidence)
        total.index_add_(0,verts,confidence*sample[:,:3])
    high=counts>threshold
    out=torch.where(high,total/counts.clamp_min(1e-8),original)
    if below=="smooth":
        out=torch.where(high,out,(original*(threshold-counts)+total)/threshold)
    return out,counts


def refine_reference_body_v1(v,f,bank,receipt,*,source_root,roles,topology_stage,
                             original_color_query,steps=(200,100)):
    """Body geometry candidate, before any final rig/skin/UV address exists.

    Released reference iteration and edge-length schedules are retained.
    Eq15 objective/raster and ExplicitTarget reprojection are adapters.
    No automatic small-component deletion or unobserved color completion.
    """
    _mesh_check(v,f)
    if bank.rgb.shape[1]!=1024 or steps!=(200,100) or v.device!=bank.rgb.device:
        raise ValueError("REFERENCE_REFINE_PROFILE")
    mesh_digest=digest_json({"xyz":native_render_tensor_sha256_v1(v),
                            "faces":native_render_tensor_sha256_v1(f)})
    guidance=qualify_refinement_bank_v1(bank,receipt,mesh_digest=mesh_digest,
                                       roles=roles,topology_stage=topology_stage)
    optimizer=load_pinned_mesh_optimizer_v1(source_root)
    v,f=v.detach().clone(),f.detach().clone()
    for phase in (0,1):
        opt=optimizer(v,f,lr=.08 if phase==0 else .03,
                      edge_len_lims=(.005,.02) if phase==0 else (.0002,.005),
                      gain=.05 if phase==0 else .2,local_edgelen=False,
                      ramp=1 if phase==0 else 5,remesh_interval=1)
        target=None
        for i in range(steps[phase]):
            opt.zero_grad()
            v,f=opt.vertices,opt.faces
            _mesh_check(v,f)
            opt._lr*=.995 if phase==0 else .99
            n,a=render_normals_v1(v,f,bank)
            if phase==0:
                loss=refinement_loss_v1(n,a,bank.normal_world,bank.alpha,bank.normal_valid)
                normals=vertex_normals_v1(v,f)
                loss=loss+.1*.5*((v+normals).detach()-v).square().mean()
            else:
                # Topology changes each iteration: reproject every step, rather
                # than reusing target vertex IDs after collapse/split/flip.
                original=vertex_normals_v1(v,f).detach()
                target,_=project_visible_vertex_values_v1(v,f,bank,bank.normal_world,
                    bank.normal_valid,original,weights=NORMAL_WEIGHTS,cos_power=1,
                    threshold=.1,below="original")
                tn,_=render_normals_v1(v,f,bank,F.normalize(target,dim=-1))
                loss=refinement_loss_v1(n,a,tn.detach(),bank.alpha,bank.normal_valid)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("REFERENCE_REFINE_NONFINITE")
            loss.backward()
            if v.grad is None or not bool(torch.isfinite(v.grad).all()):
                raise RuntimeError("REFERENCE_REFINE_GRADIENT")
            opt.step()
            v,f=opt.remesh(flip=True,poisson=False)
        v,f=v.detach(),f.detach()
    _mesh_check(v,f)
    original=original_color_query(v)
    color,confidence=project_visible_vertex_values_v1(v,f,bank,bank.rgb,
                 torch.ones_like(bank.normal_valid),original,weights=COLOR_WEIGHTS,
                 cos_power=2,threshold=.2,below="smooth")
    return dict(xyz=v,faces=f,rgb=color.clamp(0,1),projection_confidence=confidence,
          guidance_sha256=guidance,pre_refinement_mesh_sha256=mesh_digest,
          authority="UNQUALIFIED_PRE_RIG_REFINED_BODY_CANDIDATE",
          topology_addresses_invalidated=True)
