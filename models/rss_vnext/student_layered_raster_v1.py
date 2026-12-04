from __future__ import annotations

"""Bounded physical-depth student raster. Source hits never select student faces.

Hard coverage/order at subpixel centers; barycentric appearance and intrinsic
alpha remain differentiable. This does NOT claim a silhouette gradient across
discrete visibility changes. CPU is reference; CUDA uses compiled PyTorch3D.
"""
import torch
from torch import Tensor
from .busted_raster_backend_v1 import BustedTorchRasterV1
from .pytorch3d_raster_backend_v1 import _require_pytorch3d_v1
from .surface_appearance_lattice_v1 import interpolate_surface_appearance_lattice_v1

POLICY="STUDENT_PHYSICAL_DEPTH_LAYERED_SUBPIXEL_V1"
MAX_LAYERS=8
MAX_HIT_SLOTS=8*1024*1024
MAX_VALID_HITS=1048576


def _reference_faces(clip,faces,h,w,k):
    # Hard face selection only, O(bounding-box fragments * K), bounded by
    # per-call raster dimensions. A K+1 slot is an overflow sentinel.
    with torch.no_grad():
        xyz=clip[0,:,:3]/clip[0,:,3:4]
        screen=(xyz[:,:2]+1)*xyz.new_tensor([w/2,h/2])
        depth=torch.full((h,w,k+1),float("inf"),device=clip.device)
        ids=torch.full((h,w,k+1),-1,dtype=torch.long,device=clip.device)
        for f,tri in enumerate(faces):
            a,b,c=screen[tri]
            lo=torch.floor(screen[tri].amin(0)).long().tolist()
            hi=torch.ceil(screen[tri].amax(0)).long().tolist()
            x0,y0=max(0,lo[0]),max(0,lo[1])
            x1,y1=min(w,hi[0]),min(h,hi[1])
            if x0>=x1 or y0>=y1:continue
            y,x=torch.meshgrid(torch.arange(y0,y1,device=clip.device,dtype=clip.dtype)+.5,
                               torch.arange(x0,x1,device=clip.device,dtype=clip.dtype)+.5,indexing="ij")
            def orient(u,v):
                return (v[0]-u[0])*(y-u[1])-(v[1]-u[1])*(x-u[0])
            den=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
            if abs(float(den))<1.e-10:continue
            s=1 if float(den)>0 else -1
            def edge(u,v):
                e=orient(u,v)*s
                if s<0:u,v=v,u
                inc=bool((v[1]>u[1])|((v[1]==u[1])&(v[0]<u[0])))
                return (e>1.e-7)|((e.abs()<=1.e-7)&inc)
            inside=edge(a,b)&edge(b,c)&edge(c,a)
            w0,w1,w2,_=BustedTorchRasterV1._barycentric(x,y,a,b,c)
            z=w0*xyz[tri[0],2]+w1*xyz[tri[1],2]+w2*xyz[tri[2],2]
            z=torch.where(inside,z,float("inf"))
            old=depth[y0:y1,x0:x1]
            old_ids=ids[y0:y1,x0:x1]
            # Enumeration by face ID + stable depth sort gives canonical ties.
            stack=torch.cat((old,z[...,None]),dim=-1)
            addr=torch.cat((old_ids,torch.where(inside,f,-1)[...,None]),dim=-1)
            order=torch.argsort(stack,dim=-1,stable=True)[...,:k+1]
            depth[y0:y1,x0:x1]=torch.gather(stack,-1,order)
            ids[y0:y1,x0:x1]=torch.gather(addr,-1,order)
    return ids


def _cuda_faces(clip,faces,h,w,k):
    Meshes,rasterize=_require_pytorch3d_v1()
    xyz=clip[0,:,:3].float()/clip[0,:,3:4].float()
    ndc=torch.stack((-xyz[:,0]*max(1.,w/h),xyz[:,1]*max(1.,h/w),
                     .5+.4*xyz[:,2]),dim=-1).contiguous()
    if bool(((ndc[:,2]<=0)|(ndc[:,2]>1)).any()):
        raise ValueError("RSS_LAYERED_POSITIVE_DEPTH_REQUIRED")
    with torch.no_grad():
        ids,z,_,_=rasterize(Meshes(verts=[ndc.detach()],faces=[faces]),
            image_size=(h,w),blur_radius=0.,faces_per_pixel=k+1,bin_size=None,
            perspective_correct=False,clip_barycentric_coords=False,
            cull_backfaces=False,cull_to_frustum=False,z_clip_value=None)
        # Make exact depth ties deterministic by canonical face ID.
        key=torch.where(ids>=0,ids,torch.iinfo(ids.dtype).max)
        order=torch.argsort(key,dim=-1,stable=True)
        ids=torch.gather(ids,-1,order)
        z=torch.gather(z,-1,order)
        order=torch.argsort(torch.where(ids>=0,z,float("inf")),dim=-1,stable=True)
        return torch.gather(ids,-1,order)[0].flip(0)


def layered_student_rgba_v1(*,clip:Tensor,faces:Tensor,lattice:Tensor,
                            opacity:Tensor,subdivision:int,height:int,width:int,
                            samples:int=2,max_layers:int=MAX_LAYERS,
                            face_keep:Tensor | None=None,max_faces:int=32768):
    if (type(samples) is not int or samples not in (1,2)
        or type(max_layers) is not int or not 1<=max_layers<=MAX_LAYERS
        or type(height) is not int or type(width) is not int
        or not 8<=height<=1024 or not 8<=width<=1024
        or height*width*samples**2*(max_layers+1)>MAX_HIT_SLOTS
        or clip.ndim!=3 or clip.shape[0]!=1 or clip.shape[-1]!=4
        or faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype!=torch.long
        or type(max_faces) is not int or not 1<=max_faces<=262144
        or not 1<=len(faces)<=max_faces
        or int(faces.min())<0 or int(faces.max())>=clip.shape[1]
        or any(t.device!=clip.device for t in (faces,lattice,opacity))
        or subdivision not in (2,4,8,16)
        or lattice.shape!=(len(faces),(subdivision+1)*(subdivision+2)//2,5)
        or opacity.shape!=lattice.shape[:2]
        or not all(bool(torch.isfinite(t).all()) for t in (clip,lattice,opacity))
        or not bool((clip[...,3]==1).all())):
        raise ValueError("RSS_LAYERED_STUDENT_DOMAIN_OR_BUDGET")
    if face_keep is not None and (face_keep.shape!=(len(faces),)
            or face_keep.device!=clip.device or not face_keep.is_floating_point()
            or not bool(torch.isfinite(face_keep).all())
            or bool(((face_keep<0)|(face_keep>1)).any())):
        raise ValueError("MATERIAL_SLR_SUBSET_KEEP_DOMAIN")
    h,w=height*samples,width*samples
    if clip.device.type=="cuda":
        ids=_cuda_faces(clip,faces,h,w,max_layers)
    elif clip.device.type=="cpu":
        if h*w>262144:raise ValueError("RSS_LAYERED_CPU_REFERENCE_BUDGET")
        ids=_reference_faces(clip,faces,h,w,max_layers)
    else:raise ValueError("RSS_LAYERED_DEVICE_UNSUPPORTED")
    if ids.shape!=(h,w,max_layers+1) or bool((ids>=len(faces)).any()):
        raise RuntimeError("RSS_LAYERED_FACE_ADDRESS")
    if bool((ids[...,max_layers]>=0).any()):
        raise RuntimeError("RSS_LAYERED_HIT_OVERFLOW")
    ids=ids[...,:max_layers]
    valid=ids>=0
    # Query only selected hits, not [pixels,faces] or padded slots.
    iy,ix,layer=valid.nonzero(as_tuple=True)
    if len(iy)>MAX_VALID_HITS:
        raise RuntimeError("RSS_LAYERED_STUDENT_VALID_HIT_BUDGET")
    face_id=ids[iy,ix,layer]
    screen=(clip[0,:,:2]+1)*clip.new_tensor([w/2,h/2])
    corners=screen[faces[face_id]]
    a,b,c=corners.unbind(1)
    w0,w1,w2,_=BustedTorchRasterV1._barycentric(
        ix.to(clip.dtype)+.5,iy.to(clip.dtype)+.5,a,b,c)
    bary=torch.stack((w0,w1,w2),dim=-1)
    # Same lattice interpolation for RGB and opacity; no extra H queries.
    # Scalar interpolation avoids expanding the opacity gather to RGB width.
    rgba_logits=interpolate_surface_appearance_lattice_v1(
        lattice,subdivision,face_id,bary)
    material_logits=interpolate_surface_appearance_lattice_v1(
        opacity[...,None],subdivision,face_id,bary)[...,0]
    rgb=torch.sigmoid(rgba_logits[...,:3])
    alpha=torch.sigmoid(material_logits)
    if face_keep is not None:
        alpha=alpha*face_keep[face_id].to(alpha)
    colors=clip.new_zeros((h,w,max_layers,3),dtype=torch.float32)
    alphas=clip.new_zeros((h,w,max_layers),dtype=torch.float32)
    colors[iy,ix,layer]=rgb
    alphas[iy,ix,layer]=alpha
    trans=torch.cat((torch.ones_like(alphas[...,:1]),
                     torch.cumprod(1.-alphas[...,:-1],dim=-1)),dim=-1)
    weights=trans*alphas
    premul=(colors*weights[...,None]).sum(-2)
    coverage=weights.sum(-1,keepdim=True)
    def resolve(x):
        return x.reshape(height,samples,width,samples,-1).mean((1,3))
    # Bottom-left output, exactly one flip by calling pose renderer.
    premul=resolve(premul)
    coverage=resolve(coverage)
    return (premul+1.-coverage).clamp(0.,1.),coverage.clamp(0.,1.)


def render_student_layered_pose_v1(*,rest_xyz,posed_xyz,faces,scene_triplanes,
                                  iris,graphics_head,material_head,cameras,
                                  height,width,samples,max_layers,shared=None):
    from .realsas_flexicubes_mesh_render_v1 import _camera_check
    from .surface_appearance_lattice_v1 import query_surface_appearance_lattice_v1
    _camera_check(cameras)
    if (rest_xyz.ndim!=3 or rest_xyz.shape[0]!=1 or rest_xyz.shape[-1]!=3
        or posed_xyz.shape!=rest_xyz.shape or material_head is None
        or height*width*cameras.shape[1]*samples**2*(max_layers+1)>MAX_HIT_SLOTS):
        raise ValueError("RSS_LAYERED_POSE_GROUP_BUDGET_OR_DOMAIN")
    binding=(rest_xyz,faces,scene_triplanes,iris,graphics_head,material_head)
    if shared is not None and "layered_surface" in shared:
        previous,field=shared["layered_surface"]
        if any(a is not b for a,b in zip(previous,binding,strict=True)):
            raise RuntimeError("RSS_LAYERED_SHARED_SURFACE_DRIFT")
    else:
        field=query_surface_appearance_lattice_v1(
            rest_xyz=rest_xyz,faces=faces,scene_triplanes=scene_triplanes,
            iris=iris,graphics_head=graphics_head,material_opacity_head=material_head)
        if shared is not None:shared["layered_surface"]=(binding,field)
    n,lattice,opacity=field
    posed=posed_xyz[0].float()
    images=[];alphas=[]
    for camera in cameras[0].float():
        delta=posed-camera[:3]
        forward=delta@camera[9:12]
        with torch.no_grad():
            zmin,zmax=forward.min()-.05,forward.max()+.05
        right=(delta@camera[3:6])/camera[12]
        up=(delta@camera[6:9])/camera[12]
        z=(forward-zmin)*2/(zmax-zmin)-1
        clip=torch.stack((right,up,z,torch.ones_like(right)),dim=-1)[None]
        rgb,alpha=layered_student_rgba_v1(
            clip=clip,faces=faces,lattice=lattice,opacity=opacity,subdivision=n,
            height=height,width=width,samples=samples,max_layers=max_layers)
        images.append(rgb.flip(0).reshape(1,height*width,3))
        alphas.append(alpha.flip(0).reshape(1,height*width,1))
    return torch.cat(images,dim=1),torch.cat(alphas,dim=1)


@torch.no_grad()
def opaque_subset_face_owner_v1(*,clip:Tensor,faces:Tensor,keep:Tensor,
                                height:int,width:int,max_faces:int):
    """Same raster backend, original face IDs after filtering. First hit
    only; this is opaque geometric evidence, not alpha compositing."""
    if (type(max_faces) is not int or max_faces<1
            or type(height) is not int or type(width) is not int
            or not 8<=height<=1024 or not 8<=width<=1024
            or clip.ndim!=3 or clip.shape[0]!=1 or clip.shape[-1]!=4
            or faces.ndim!=2 or faces.shape[-1]!=3 or faces.dtype!=torch.long
            or not 1<=len(faces)<=max_faces
            or keep.shape!=(len(faces),) or keep.dtype!=torch.bool
            or any(t.device!=clip.device for t in (faces,keep))
            or bool(((faces<0)|(faces>=clip.shape[1])).any())
            or not bool(torch.isfinite(clip).all()) or not bool((clip[...,3]==1).all())):
        raise ValueError("MATERIAL_SLR_OPAQUE_RASTER_DOMAIN")
    rows=torch.where(keep)[0]
    if not len(rows):
        return faces.new_full((height,width),-1)
    if clip.device.type=="cpu":
        if height*width>262144:
            raise ValueError("RSS_LAYERED_CPU_REFERENCE_BUDGET")
        ids=_reference_faces(clip,faces[rows],height,width,1)[...,0]
    elif clip.device.type=="cuda":
        ids=_cuda_faces(clip,faces[rows],height,width,1)[...,0]
    else:
        raise ValueError("RSS_LAYERED_DEVICE_UNSUPPORTED")
    if ids.shape!=(height,width) or bool((ids>=len(rows)).any()):
        raise ValueError("MATERIAL_SLR_OPAQUE_FACE_ADDRESS")
    return torch.where(ids>=0,rows[ids.clamp_min(0)],-1).flip(0)
