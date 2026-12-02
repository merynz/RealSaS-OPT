from __future__ import annotations

"""Reference-derived Stage3 mesh phase, with explicitly separate raster ABI.
InstantMesh density-to-SDF transfer, StdGEN++ render-only objective.
No native signed-distance target or source watertightness requirement.
"""
from dataclasses import dataclass, asdict
import copy
import torch
from torch import nn, Tensor
import torch.nn.functional as F

from .reference_slrm_field_v1 import (
    ReferenceMeshFieldV1, ReferenceGridV1, extract_reference_dense_mesh_v1,
    ROLE_ORDER,
)
from .reference_slrm_nerf_trainer_v1 import (
    NativeNeRFBatchV1, NativeNeRFTrainerV1, SCHEMA as NERF_SCHEMA,
    reference_nerf_losses_v1, qualify_vgg_lpips_v1,
    native_render_tensor_sha256_v1, _sha, digest_json, file_sha256,
)
from .reference_signed_geometry_v1 import signed_hole_loss_v1
from .realsas_flexicubes_mesh_render_v1 import stage3_default_raster_backend_v1
from models.iris.vnext.flexicubes_v1 import vertex_normals_v1

SCHEMA="BUSTED.NativeSLRMMeshTraining.v1"
TRANSFER="INSTANTMESH_RAW_DENSITY_ISOSURFACE_10_V1"
RASTER_POLICY="PERSPECTIVE_RECIPROCAL_DEPTH_CORRECTED_BUSTED_BACKEND_V1"
TRAINABILITY="CANDIDATE_LORA_AND_ALL_MESH_READOUTS"
DENSITY_THRESHOLD=10.


def initialize_mesh_field_from_nerf_v1(mesh, nerf_state):
    """InstantMesh ancestor transfer: f=10-sigma_raw, preserve RGB/semantics."""
    target=mesh.state_dict()
    source_expected={k.replace("net_sdf.","net.") for k in target if k.startswith("net_sdf.")}
    source_expected|={k for k in target if k.startswith("semantic_net.")}
    if set(nerf_state)!=source_expected:
        raise ValueError("REFERENCE_MESH_TRANSFER_SOURCE_KEYS")
    updated={}
    for k in target:
        if k.startswith("semantic_net."):
            v=nerf_state[k]
        elif k.startswith(("net_sdf.","net_rgb.")):
            v=nerf_state["net."+k.split(".",1)[1]]
            if k.startswith("net_sdf.6."):
                v=-v[:1] if k.endswith("weight") else DENSITY_THRESHOLD-v[:1]
            elif k.startswith("net_rgb.6."):
                v=v[1:4]
        else:
            continue
        if v.shape!=target[k].shape or not bool(torch.isfinite(v).all()):
            raise ValueError("REFERENCE_MESH_TRANSFER_TENSOR:"+k)
        updated[k]=v
    info=mesh.load_state_dict(updated,strict=False)
    if info.unexpected_keys or set(info.missing_keys)!={k for k in target if k.startswith(("net_deformation.","net_weight."))}:
        raise ValueError("REFERENCE_MESH_TRANSFER_LOAD")
    return tuple(sorted(updated))


def perspective_clip_v1(vertices,c2w,k):
    local=(vertices-c2w[:3,3])@c2w[:3,:3]
    depth=-local[:,2]
    if not bool((depth>1e-4).all()):
        raise ValueError("REFERENCE_MESH_CAMERA_NEAR_CLIP_HOLD")
    x=local[:,0]/depth
    y=-local[:,1]/depth
    u=k[0,0]*x+k[0,1]*y+k[0,2]
    v=k[1,1]*y+k[1,2]
    inverse=depth.reciprocal()
    # Negative reciprocal depth is affine in projected barycentrics and
    # monotonic with distance. Existing raster consumes affine NDC depth.
    z=-inverse
    lo,hi=z.detach().min()-.05,z.detach().max()+.05
    ndc_z=2*(z-lo)/(hi-lo)-1
    return torch.stack((2*u-1,1-2*v,ndc_z,torch.ones_like(u)),-1)[None],depth


def correct_perspective_barycentrics_v1(rast,faces,depth):
    face=(rast[...,3].long()-1).clamp_min(0)
    w=torch.cat((rast[...,:2],1-rast[...,:2].sum(-1,keepdim=True)),-1)
    corrected=w/depth[faces.long()[face]]
    denom=corrected.sum(-1,keepdim=True)
    valid=rast[...,3:4]>0
    if bool((valid & (denom.abs()<1e-8)).any()):
        raise ValueError("REFERENCE_MESH_PERSPECTIVE_BARYCENTRIC")
    corrected=corrected/torch.where(valid,denom,torch.ones_like(denom))
    return torch.cat((torch.where(valid,corrected[...,:2],torch.zeros_like(w[...,:2])),rast[...,2:]),-1)


def render_native_mesh_v1(field,planes,mesh,c2w,intrinsics,size,*,query_chunk=16384):
    verts,faces=mesh["xyz"].float(),mesh["faces"].long()
    backend=stage3_default_raster_backend_v1(verts.device)
    if backend is None:
        raise ValueError("REFERENCE_MESH_RASTER_DEVICE")
    context=backend.RasterizeCudaContext()
    normals=vertex_normals_v1(verts,faces)
    outputs=[]
    for cam,k in zip(c2w,intrinsics):
        clip,depth=perspective_clip_v1(verts,cam,k)
        rast,_=backend.rasterize(context,clip,faces,(size,size))
        interp=correct_perspective_barycentrics_v1(rast,faces,depth)
        points,_=backend.interpolate(verts[None],interp,faces)
        normal,_=backend.interpolate(normals[None],interp,faces)
        metric_depth,_=backend.interpolate(depth[None,:,None],interp,faces)
        cover=(rast[...,3:4]>0).float()
        rgb,sem=[],[]
        for p in points.reshape(1,-1,3).split(query_chunk,dim=1):
            from torch.utils.checkpoint import checkpoint
            def query(pl,xyz):
                out=field(pl,xyz)
                return out["rgb"],out["semantic"]
            color,role=checkpoint(query,planes,p,use_reentrant=False)
            rgb.append(color);sem.append(role)
        rgb=torch.cat(rgb,1).reshape(1,size,size,3)
        sem=torch.cat(sem,1).reshape(1,size,size,4)
        rgba=backend.antialias(torch.cat((rgb*cover,cover),-1),rast,clip,faces)
        alpha=rgba[...,3:4]
        outputs.append(tuple(v[0].flip(0) for v in (
            rgba[...,:3]+1-alpha,alpha,sem*cover,
            F.normalize(normal,dim=-1)*cover,metric_depth*cover)))
    return {key:torch.stack([v[i] for v in outputs]) for i,key in
            enumerate(("rgb","alpha","semantic","normal","depth"))}


@dataclass(frozen=True)
class NativeMeshConfigV1:
    grid: ReferenceGridV1
    hole_role_sets: tuple[tuple[str,...],...]
    weight_l2: float=0.
    phase:int=3
    size:int=512
    learning_rate:float=4e-5
    trainability:str=TRAINABILITY
    def validate(self):
        self.grid.validate()
        if (self.phase!=3 or self.size!=512 or self.learning_rate!=4e-5
            or self.trainability!=TRAINABILITY or self.weight_l2 not in (0.,.1)
            or type(self.hole_role_sets) is not tuple
            or any(type(k) is not tuple or not k or len(k)>=len(ROLE_ORDER)
                   or k!=tuple(r for r in ROLE_ORDER if r in k) for k in self.hole_role_sets)
            or len(set(self.hole_role_sets))!=len(self.hole_role_sets)):
            raise ValueError("REFERENCE_MESH_CONFIG")
        return self


@dataclass(frozen=True)
class NativeMeshBatchV1(NativeNeRFBatchV1):
    target_normal:Tensor
    target_depth:Tensor
    normal_valid:Tensor
    depth_valid:Tensor


class NativeMeshModelV1(nn.Module):
    def __init__(self,representation,field):
        super().__init__()
        self.representation=representation
        self.field=field
    def forward(self,rgb,cameras):
        return self.representation(rgb,cameras)


class NativeMeshTrainerV1(NativeNeRFTrainerV1):
    def __init__(self,model,config,*,stage2_checkpoint,extractor,conditioning_registry,
                 source_registry,dataset_manifest_sha256,lpips,lpips_identity_sha256):
        self.model=model
        self.cfg=config.validate()
        self.device=next(model.parameters()).device
        self.branch=model.representation.branch
        self.manifest=dataset_manifest_sha256
        if not _sha(self.manifest) or not _sha(lpips_identity_sha256):
            raise ValueError("REFERENCE_MESH_AUTHORITY")
        qualify_vgg_lpips_v1(lpips,lpips_identity_sha256)
        self.lpips=lpips.eval().requires_grad_(False).to(self.device)
        self.conditioning=copy.deepcopy(dict(conditioning_registry))
        self.sources=copy.deepcopy(dict(source_registry))
        self.extractor=extractor
        from models.iris.vnext.flexicubes_v1 import PinnedFlexiCubesV1
        if (not isinstance(extractor,PinnedFlexiCubesV1) or extractor.device!=self.device
            or extractor.weight_scale!=.5):
            raise ValueError("REFERENCE_MESH_EXTRACTOR_POLICY")
        self.model.train()
        prior=torch.load(stage2_checkpoint,map_location=self.device,weights_only=True)
        identity=prior.get("identity",{})
        if (identity.get("schema")!=NERF_SCHEMA or identity.get("config",{}).get("phase")!=2
            or identity.get("representation")!=model.representation.branch_identity()
            or identity.get("manifest")!=self.manifest or type(prior.get("step")) is not int
            or prior["step"]<1 or prior.get("identity_sha256")!=digest_json(identity)):
            raise ValueError("REFERENCE_MESH_STAGE2_HANDOFF_DRIFT")
        rep={k[len("representation."):]:v for k,v in prior["model"].items() if k.startswith("representation.")}
        nerf={k[len("field."):]:v for k,v in prior["model"].items() if k.startswith("field.")}
        model.representation.load_state_dict(rep,strict=True)
        initialize_mesh_field_from_nerf_v1(model.field,nerf)
        self.identity=dict(schema=SCHEMA,config=asdict(config),
            representation=model.representation.branch_identity(),manifest=self.manifest,
            conditioning=digest_json(self.conditioning),sources=digest_json(self.sources),
            stage2_checkpoint_sha256=file_sha256(stage2_checkpoint),
            lpips=lpips_identity_sha256,transfer=TRANSFER,raster=RASTER_POLICY,
            raster_backend=stage3_default_raster_backend_v1(self.device).__name__,
            extractor_identity=extractor.identity,optimizer_policy="CANDIDATE_ADAMW_FIXED_LR_V1")
        self.identity_sha256=digest_json(self.identity)
        for n,p in model.named_parameters():
            p.requires_grad_(n.startswith("field.") or
                             (n.startswith("representation.transformer.") and "_lora_" in n))
        self.params={n:p for n,p in model.named_parameters() if p.requires_grad}
        self.optimizer=torch.optim.AdamW(self.params.values(),lr=4e-5)
        self.generator=torch.Generator(device=self.device).manual_seed(42)
        self.step=0

    def qualify(self,b):
        super().qualify(b)
        source=self.sources[b.source_render_key]
        v,size=len(b.target_c2w),self.cfg.size
        if (b.target_normal.shape!=(v,size,size,3) or b.target_depth.shape!=(v,size,size,1)
            or b.normal_valid.shape!=(v,size,size) or b.depth_valid.shape!=(v,size,size)
            or b.normal_valid.dtype!=torch.bool or b.depth_valid.dtype!=torch.bool):
            raise ValueError("REFERENCE_MESH_TEACHER_SHAPE")
        tensors={k:getattr(b,k) for k in ("target_normal","target_depth","normal_valid","depth_valid")}
        if (any(t.device!=self.device for t in tensors.values())
            or b.target_normal.dtype!=torch.float32 or b.target_depth.dtype!=torch.float32
            or not bool(torch.isfinite(b.target_normal).all() and torch.isfinite(b.target_depth).all())
            or not bool(b.normal_valid.any() and b.depth_valid.any())
            or bool((b.normal_valid & (b.target_alpha[...,0]<=0)).any())
            or bool((b.depth_valid & (b.target_alpha[...,0]<=0)).any())
            or not torch.allclose(b.target_normal[b.normal_valid].norm(dim=-1),
                                 torch.ones_like(b.target_normal[b.normal_valid].norm(dim=-1)),atol=1e-3,rtol=0)
            or not bool((b.target_depth[...,0][b.depth_valid]>0).all())):
            raise ValueError("REFERENCE_MESH_TEACHER_VALUES")
        required=dict(source_normal_convention="WORLD_UNIT_XYZ",
                      source_depth_convention="POSITIVE_CAMERA_FORWARD_REFERENCE_UNITS",
                      source_mesh_render_truth_independently_qualified=True)
        required.update({k+"_sha256":native_render_tensor_sha256_v1(t) for k,t in tensors.items()})
        if any(source.get(k)!=v for k,v in required.items()):
            raise ValueError("REFERENCE_MESH_TEACHER_RECEIPT")
        if self.cfg.hole_role_sets and (source.get("reference_hole_role_set_independently_qualified") is not True
            or source.get("reference_hole_role_sets")!=[list(k) for k in self.cfg.hole_role_sets]):
            raise ValueError("REFERENCE_MESH_HOLE_POLICY_HOLD")

    def objective(self,b):
        planes=self.model(b.conditioning_rgb,b.conditioning_camera16)
        mesh=extract_reference_dense_mesh_v1(self.model.field,planes,self.extractor,
                           grid=self.cfg.grid,level=b.level,training=True)
        pred=render_native_mesh_v1(self.model.field,planes,mesh,b.target_c2w,b.target_intrinsics,self.cfg.size)
        parts=reference_nerf_losses_v1(pred,b,lpips=self.lpips,branch=self.branch)
        normal=pred["normal"]
        depth=pred["depth"][...,0]
        # Per-view masked means, summed across the render bank.
        nloss=normal.sum()*0.
        dloss=depth.sum()*0.
        for n,t,nm,d,dt,dm in zip(normal,b.target_normal,b.normal_valid,depth,b.target_depth[...,0],b.depth_valid):
            if bool(nm.any()):
                nloss=nloss+(1-(n[nm]*t[nm]).sum(-1)).mean()
            if bool(dm.any()):
                dloss=dloss+(d[dm]-dt[dm]).abs().mean()
        parts["normal"]=nloss
        parts["depth"]=dloss
        parts["deviation"]=mesh["regularizer"].float().mean()
        parts["cube_weight_l2"]=mesh["cube_parameters"].float().square().mean()
        # P' is an explicit subset independent of the rendered cumulative P.
        parts["hole"]=mesh["field"].sum()*0.
        for roles in self.cfg.hole_role_sets:
            from torch.utils.checkpoint import checkpoint
            keep=[i for i,r in enumerate(ROLE_ORDER) if r in roles]
            excluded=[i for i,r in enumerate(ROLE_ORDER) if r not in roles]
            def query(pl,xyz,keep_ids=keep,drop_ids=excluded):
                q=self.model.field(pl,xyz)
                return torch.maximum(q["field"],q["semantic"][...,drop_ids].amax(-1)-
                                     q["semantic"][...,keep_ids].amax(-1))
            chunks=[checkpoint(query,planes,x[None],use_reentrant=False)
                    for x in mesh["grid_xyz"].split(16384)]
            equiv=torch.cat(chunks,1).reshape(1,*[n+1 for n in self.cfg.grid.cells])
            parts["hole"]=parts["hole"]+signed_hole_loss_v1(equiv)
        parts["total"]=parts["total"]+.2*nloss+.5*dloss+.5*parts["deviation"]+self.cfg.weight_l2*parts["cube_weight_l2"]+1e-4*parts["hole"]
        return parts

    def train_step(self,b):
        self.model.train()
        self.qualify(b)
        self.optimizer.zero_grad(set_to_none=True)
        parts=self.objective(b)
        if not all(bool(torch.isfinite(v)) for v in parts.values()):
            raise RuntimeError("REFERENCE_MESH_NONFINITE")
        parts["total"].backward()
        self.model.representation.register_base_weights_after_backward()
        current={n:p for n,p in self.model.named_parameters() if p.requires_grad}
        if set(current)!=set(self.params) or any(current[n] is not p for n,p in self.params.items()):
            raise RuntimeError("REFERENCE_MESH_OPTIMIZER_DRIFT")
        for group in ("representation.transformer.","field.net_sdf.","field.net_rgb.",
                      "field.net_deformation.","field.net_weight.","field.semantic_net."):
            grads=[p.grad for n,p in current.items() if n.startswith(group)]
            if not grads or any(g is not None and not bool(torch.isfinite(g).all()) for g in grads) or not any(g is not None and bool(g.abs().sum()>0) for g in grads):
                raise RuntimeError("REFERENCE_MESH_GRADIENT_HOLD:"+group)
        self.optimizer.step()
        self.step+=1
        return {k:float(v.detach()) for k,v in parts.items()}
