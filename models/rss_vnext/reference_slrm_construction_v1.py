from __future__ import annotations

"""Source-free native A -> B -> S-LRM construction evidence.

Does not admit a product puppet: mechanical/appearance ownership and adaptive
head seam qualification are separate. No source-3D training receipt at inference.
"""
from dataclasses import dataclass,asdict
import torch
from torch import Tensor
from .realsas_single_reference_stage_a_trainer_v1 import load_native_stage_a_task_v1
from .realsas_native_stage_b_trainer_v1 import load_native_stage_b_task_v1
from .reference_slrm_dual_branch_v1 import restore_mesh_branch_v1,HeadFrameV1,HEAD_SCALE_POLICIES
from .reference_slrm_representation_v1 import resize_reference_rgb,prepare_reference_head_rgb_v1
from .reference_slrm_field_v1 import ReferenceGridV1,HIGHRES_BODY_CELLS,BODY_EXTENT,extract_reference_proposal_mesh_v1
from .reference_slrm_nerf_trainer_v1 import native_render_tensor_sha256_v1,digest_json,_sha

SCHEMA="BUSTED.NativeReferenceConstruction.v1"


def _pil_rgb(x,rounded):
    from PIL import Image
    q=x.detach().cpu().float().clamp(0,1)*255
    if rounded:q=q+.5
    return Image.fromarray(q.clamp(0,255).to(torch.uint8).permute(1,2,0).numpy(),"RGB")


def _tensor_rgb(im,like):
    import numpy as np
    return torch.from_numpy(np.array(im,copy=True)).permute(2,0,1).to(device=like.device,dtype=torch.float32)/255.


def stage_b_input_from_canonical_v1(rgb,*,height=1024,width=576):
    """Released infer_multiview PIL RGB quantization, height fit, white canvas, crop."""
    from PIL import Image
    if rgb.ndim!=4 or rgb.shape[:2]!=(1,3) or min(rgb.shape[-2:])<1 or height<8 or width<8 or height%8 or width%8:
        raise ValueError("REFERENCE_CONSTRUCTION_CANONICAL_RGB")
    im=_pil_rgb(rgb[0],False)
    w,h=im.size
    nw=int(w/h*1024)
    if nw<1:
        raise ValueError("REFERENCE_CONSTRUCTION_EMPTY_CANONICAL")
    canvas=Image.new("RGB",(1024,1024),"white")
    canvas.paste(im.resize((nw,1024)),((1024-nw)//2,0))
    size=max(height,width)
    canvas=canvas.resize((size,size),Image.Resampling.BILINEAR)
    left,top=round((size-width)/2),round((size-height)/2)
    canvas=canvas.crop((left,top,left+width,top+height))
    return _tensor_rgb(canvas,rgb)[None]


def restore_square_view_bank_v1(rgb):
    """Reference round-to-uint8, centered white square, LANCZOS 1024."""
    from PIL import Image
    if rgb.ndim!=5 or rgb.shape[:3]!=(1,6,3):
        raise ValueError("REFERENCE_CONSTRUCTION_SIX_VIEW")
    out=[]
    for x in rgb[0]:
        im=_pil_rgb(x,True)
        w,h=im.size
        side=max(w,h)
        square=Image.new("RGB",(side,side),"white")
        square.paste(im,((side-w)//2,(side-h)//2))
        out.append(_tensor_rgb(square.resize((1024,1024),Image.Resampling.LANCZOS),rgb))
    return torch.stack(out)[None]


@dataclass(frozen=True)
class NativeConstructionPlanV1:
    a_task_sha256:str
    a_curriculum_sha256:str
    b_task_sha256:str
    body_task_sha256:str
    manifest_sha256:str
    body_camera16_sha256:str
    coarse_cells:tuple[int,int,int]
    def validate(self):
        from .sparse_layer_sign_scan_v1 import qualify_sparse_resolution_v1
        qualify_sparse_resolution_v1(self.coarse_cells)
        if any(not _sha(v) for k,v in asdict(self).items() if k.endswith("_sha256")) or any(a>=b for a,b in zip(self.coarse_cells,HIGHRES_BODY_CELLS)):
            raise ValueError("REFERENCE_CONSTRUCTION_PLAN")
        return self


class NativeReferenceConstructionV1:
    def __init__(self,*,stage_a,stage_b,body,plan,a_path,b_path,body_path,
                 stage_a_scheduler,body_camera16,extractor):
        self.plan=plan.validate()
        self.a=stage_a;self.b=stage_b;self.body=body
        self.scheduler=stage_a_scheduler;self.camera=body_camera16;self.extractor=extractor
        if body.representation.branch!="FULL_BODY" or native_render_tensor_sha256_v1(body_camera16)!=plan.body_camera16_sha256:
            raise ValueError("REFERENCE_CONSTRUCTION_BODY_CAMERA")
        if body_camera16.shape!=(1,6,16):
            raise ValueError("REFERENCE_CONSTRUCTION_CAMERA16")
        load_native_stage_a_task_v1(model=stage_a,path=a_path,
            expected_sha256=plan.a_task_sha256,expected_curriculum_sha256=plan.a_curriculum_sha256,
            expected_corpus_sha256=plan.manifest_sha256)
        load_native_stage_b_task_v1(stage_b,b_path,expected_sha256=plan.b_task_sha256,
                                    manifest_sha256=plan.manifest_sha256)
        restore_mesh_branch_v1(body,body_path,expected_sha256=plan.body_task_sha256,
                               manifest_sha256=plan.manifest_sha256)

    @torch.no_grad()
    def construct_body(self,source_rgba,*,seed=42):
        if source_rgba.ndim!=4 or source_rgba.shape[:2]!=(1,4):
            raise ValueError("REFERENCE_CONSTRUCTION_SINGLE_FRONT")
        dev=next(self.a.parameters()).device
        ag=torch.Generator(device=dev).manual_seed(seed)
        canonical=self.a.sample_rgb(source_rgba.to(dev),scheduler=self.scheduler,generator=ag)
        cond=stage_b_input_from_canonical_v1(canonical)
        bg=torch.Generator(device=self.b.pipeline._execution_device).manual_seed(seed)
        levels=tuple(tuple(restore_square_view_bank_v1(x) for x in pair)
                     for pair in self.b.sample_reference(cond,generator=bg))
        device=next(self.body.parameters()).device
        rgb=resize_reference_rgb(levels[0][0]).to(device)
        planes=self.body(rgb,self.camera.to(device,dtype=rgb.dtype))
        surfaces={}
        # Body, isolated cloth and isolated hair are not cumulative duplicates.
        # Failed extraction is unresolved, never a claim that a role is absent.
        for level in (0,1,2,3,4):
            try:
                surfaces[level]=extract_reference_proposal_mesh_v1(self.body.field,planes,self.extractor,
                    coarse_cells=self.plan.coarse_cells,grid=ReferenceGridV1(HIGHRES_BODY_CELLS,BODY_EXTENT),
                    level=level)
            except ValueError as e:
                if not any(s in str(e) for s in ("NO_OBSERVED_SURFACE","NO_SIGN_CHANGE_ABSTAIN","NEGATIVE_FRONTIER_HOLD")):
                    raise
                surfaces[level]={"status":"HOLD_UNRESOLVED_PREDICTED_SCOPE","reason":str(e)}
        return dict(schema=SCHEMA,source_sha256=native_render_tensor_sha256_v1(source_rgba),
            plan_sha256=digest_json(asdict(self.plan)),seed=seed,canonical_rgb=canonical,
            generated_levels=levels,body_planes=planes,surfaces=surfaces,
            authority="NATIVE_REFERENCE_CONSTRUCTION_CANDIDATE_NOT_RELEASED",
            generated_model_prediction_as_teacher=False)


@torch.no_grad()
def predicted_head_frame_v1(vertices,semantic,*,scale_policy,face_probability,margin):
    """Teacher-free head proposal from predicted face support, not an anatomy oracle."""
    import math
    if (vertices.ndim!=2 or vertices.shape[-1]!=3 or semantic.shape!=(len(vertices),4)
        or not bool(torch.isfinite(vertices).all() and torch.isfinite(semantic).all())
        or scale_policy not in HEAD_SCALE_POLICIES or not .25<face_probability<=1
        or not math.isfinite(margin) or margin<=1):
        raise ValueError("REFERENCE_HEAD_PREDICTED_FRAME_DOMAIN")
    visible=(semantic.argmax(-1)==1)&(semantic[:,1]>=face_probability)
    if int(visible.sum())<4:
        raise ValueError("REFERENCE_HEAD_PREDICTED_SUPPORT_HOLD")
    v=vertices[visible]
    lo,hi=v.amin(0),v.amax(0)
    extent=float((hi-lo).max())
    if extent<=1e-6:
        raise ValueError("REFERENCE_HEAD_PREDICTED_SUPPORT_HOLD")
    return HeadFrameV1(tuple(float(x) for x in (lo+hi)*.5),
            extent*margin/min(HEAD_SCALE_POLICIES[scale_policy]))


def project_head_boxes_v1(frame,*,scale_policy,c2w,ortho_extent,image_size):
    """Project the proposed physical head volume to each generated view."""
    if (scale_policy not in HEAD_SCALE_POLICIES or c2w.shape!=(6,4,4)
        or ortho_extent.shape!=(6,) or not bool((ortho_extent>0).all()) or image_size<2):
        raise ValueError("REFERENCE_HEAD_PROJECTION_DOMAIN")
    half=c2w.new_tensor(HEAD_SCALE_POLICIES[scale_policy])*.5
    signs=torch.cartesian_prod(*[c2w.new_tensor([-1.,1.]) for _ in range(3)])
    corners=frame.head_to_body(signs*half)
    local=(corners[None]-c2w[:,:3,3][:,None])@c2w[:,:3,:3]
    if not bool((local[...,2]<0).all()):
        raise ValueError("REFERENCE_HEAD_CROP_NEAR_HOLD")
    u=.5+local[...,0]/ortho_extent[:,None]
    v=.5-local[...,1]/ortho_extent[:,None]
    lo=torch.stack((u.amin(1),v.amin(1)),-1)*image_size
    hi=torch.stack((u.amax(1),v.amax(1)),-1)*image_size
    boxes=torch.cat((lo.floor(),hi.ceil()),-1).long()
    if bool((boxes<0).any() or (boxes>image_size).any() or (boxes[:,2:]<=boxes[:,:2]).any()):
        raise ValueError("REFERENCE_HEAD_CROP_OUTSIDE_HOLD")
    return boxes[None]


@dataclass(frozen=True)
class NativeHeadInferencePlanV1:
    task_sha256:str
    conditioning_camera16_sha256:str
    guidance_camera_sha256:str
    scale_policy:str
    face_probability:float
    margin:float
    coarse_cells:tuple[int,int,int]


@torch.no_grad()
def construct_reference_head_candidate_v1(construction,result,head,*,checkpoint,
        plan:NativeHeadInferencePlanV1,head_camera16,body_c2w,body_ortho_extent):
    """Actual head branch from generated views and predicted body, without native GT."""
    from .reference_slrm_dual_branch_v1 import HEAD_CELLS,DualBranchStateV1
    from .sparse_layer_sign_scan_v1 import qualify_sparse_resolution_v1
    qualify_sparse_resolution_v1(plan.coarse_cells)
    if (not isinstance(construction,NativeReferenceConstructionV1)
        or result.get("authority")!="NATIVE_REFERENCE_CONSTRUCTION_CANDIDATE_NOT_RELEASED"
        or result.get("plan_sha256")!=digest_json(asdict(construction.plan))
        or head.representation.branch!="HEAD"
        or head.representation.ancestor_sha256!=construction.body.representation.ancestor_sha256
        or plan.task_sha256==construction.plan.body_task_sha256
        or not _sha(plan.task_sha256)
        or head_camera16.shape!=(1,6,16)
        or native_render_tensor_sha256_v1(head_camera16)!=plan.conditioning_camera16_sha256
        or digest_json({"c2w":native_render_tensor_sha256_v1(body_c2w),
                        "extent":native_render_tensor_sha256_v1(body_ortho_extent)})!=plan.guidance_camera_sha256
        or any(a>=b for a,b in zip(plan.coarse_cells,HEAD_CELLS))):
        raise ValueError("REFERENCE_HEAD_CONSTRUCTION_IDENTITY")
    mesh=result["surfaces"].get(2,{})
    if "xyz" not in mesh:
        raise ValueError("REFERENCE_HEAD_BODY_SURFACE_HOLD")
    verts=mesh["xyz"]
    planes=result["body_planes"]
    prob=torch.cat([construction.body.field(planes,x[None])["semantic"][0]
                    for x in verts.split(16384)],0)
    frame=predicted_head_frame_v1(verts,prob,scale_policy=plan.scale_policy,
                    face_probability=plan.face_probability,margin=plan.margin)
    boxes=project_head_boxes_v1(frame,scale_policy=plan.scale_policy,c2w=body_c2w,
                    ortho_extent=body_ortho_extent,image_size=1024)
    restore_mesh_branch_v1(head,checkpoint,expected_sha256=plan.task_sha256,
                          manifest_sha256=construction.plan.manifest_sha256)
    dev=next(head.parameters()).device
    if dev!=planes.device:
        raise ValueError("REFERENCE_HEAD_DEVICE")
    crop=prepare_reference_head_rgb_v1(result["generated_levels"][0][0],boxes).to(dev)
    head_planes=head(crop,head_camera16.to(dev,dtype=crop.dtype))
    surface=extract_reference_proposal_mesh_v1(head.field,head_planes,construction.extractor,
           coarse_cells=plan.coarse_cells,grid=ReferenceGridV1(HEAD_CELLS,HEAD_SCALE_POLICIES[plan.scale_policy]),
           level=2)
    conditioning=digest_json({"construction":result["plan_sha256"],"source":result["source_sha256"],
        "head_plan":asdict(plan),"crop":native_render_tensor_sha256_v1(crop),"frame":frame.identity(),
        "generated_bank":native_render_tensor_sha256_v1(result["generated_levels"][0][0]),
        "boxes":native_render_tensor_sha256_v1(boxes)})
    return dict(state=DualBranchStateV1(planes,head_planes,frame,conditioning,
                  construction.plan.body_task_sha256,plan.task_sha256),
                head_crop_boxes=boxes,head_surface=surface,head_xyz_body=frame.head_to_body(surface["xyz"]),
                authority="UNQUALIFIED_PREDICTED_HEAD_CANDIDATE")
