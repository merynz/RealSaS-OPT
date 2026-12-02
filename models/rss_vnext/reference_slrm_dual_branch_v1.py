from __future__ import annotations

"""Dual-branch reconstruction execution and body/head frame contract.

StdGEN++ specifies separate LoRA branches and head crops, but does not publish
the final mesh stitching algorithm or normalization transform. Keep both
native outputs addressable. Overlap blending is a first-party research
operator, never a released mesh or native ground truth certificate.
"""
from dataclasses import dataclass
from typing import Mapping
import torch
from torch import Tensor, nn

from .reference_slrm_representation_v1 import (
    NativeSLRMRepresentationV1, prepare_reference_head_rgb_v1,
    resize_reference_rgb, qualify_reference_slrm_conditioning_v1, file_sha256,
)
from .reference_slrm_mesh_trainer_v1 import NativeMeshModelV1, SCHEMA as MESH_SCHEMA
from .reference_slrm_field_v1 import (
    ReferenceGridV1, ReferenceMeshFieldV1, BODY_EXTENT, HIGHRES_BODY_CELLS,
    extract_reference_proposal_mesh_v1,
)
from .reference_slrm_nerf_trainer_v1 import native_render_tensor_sha256_v1, digest_json, _sha

SCHEMA="BUSTED.ReferenceDualBranch.v1"
HEAD_CELLS=(180,180,180)
# Paper reports .25 on all axes, but does not settle full vs half extent.
HEAD_SCALE_POLICIES={"PAPER_HEAD_025_FULL_EXTENT":(.25,.25,.25),
                     "STDGEN_HALF_EXTENT_INTERPRETATION":(.5,.5,.5)}
FRAME_POLICY="AXIS_PRESERVING_POSITIVE_SIMILARITY_V1"


@dataclass(frozen=True)
class HeadFrameV1:
    center_body: tuple[float,float,float]
    body_units_per_head_unit: float

    def validate(self):
        import math
        if (type(self.center_body) is not tuple or len(self.center_body)!=3
            or any(type(x) not in (int,float) or not math.isfinite(x) for x in self.center_body)
            or type(self.body_units_per_head_unit) not in (int,float)
            or not math.isfinite(self.body_units_per_head_unit)
            or self.body_units_per_head_unit<=0):
            raise ValueError("DUAL_BRANCH_HEAD_FRAME")
        return self

    def body_to_head(self, xyz):
        self.validate()
        return (xyz-xyz.new_tensor(self.center_body))/self.body_units_per_head_unit

    def head_to_body(self, xyz):
        self.validate()
        return xyz*self.body_units_per_head_unit+xyz.new_tensor(self.center_body)

    def c2w_to_head(self,c2w):
        if c2w.shape[-2:]!=(4,4):
            raise ValueError("DUAL_BRANCH_C2W")
        out=c2w.clone()
        out[...,:3,3]=self.body_to_head(c2w[...,:3,3])
        return out

    def identity(self):
        self.validate()
        return digest_json(dict(policy=FRAME_POLICY,center_body=self.center_body,
                                body_units_per_head_unit=self.body_units_per_head_unit))


def crop_normalized_intrinsics_v1(intrinsics, boxes, *, height, width):
    """Perspective target camera crop: K' = A_crop K.

    Independent from the reference conditioning camera16 bank. No assertion
    that the unavailable head training script used this exact policy.
    """
    if (intrinsics.shape[-2:]!=(3,3) or boxes.shape!=(*intrinsics.shape[:-2],4)
        or boxes.dtype!=torch.long or height<1 or width<1
        or not bool(torch.isfinite(intrinsics).all())):
        raise ValueError("DUAL_BRANCH_CROP_CAMERA")
    l,t,r,b=boxes.to(intrinsics).unbind(-1)
    if not bool(((l>=0)&(t>=0)&(r<=width)&(b<=height)&(r>l)&(b>t)).all()):
        raise ValueError("DUAL_BRANCH_CROP_BOUNDS")
    a=torch.zeros_like(intrinsics)
    a[...,0,0]=width/(r-l); a[...,1,1]=height/(b-t)
    a[...,0,2]=-l/(r-l); a[...,1,2]=-t/(b-t); a[...,2,2]=1
    return a@intrinsics


def qualify_dual_conditioning_v1(*, full_rgb, boxes, body_camera16, head_camera16,
                                  frame, body_key, head_key, registry,
                                  generation_sha256, manifest_sha256):
    """Replay actual head crop; bind both branches to the same generated bank."""
    body_rgb=resize_reference_rgb(full_rgb)
    head_rgb=prepare_reference_head_rgb_v1(full_rgb,boxes)
    body_receipt=qualify_reference_slrm_conditioning_v1(rgb=body_rgb,cameras=body_camera16,
        branch="FULL_BODY",key=body_key,registry=registry,
        generating_checkpoint_sha256=generation_sha256)
    head_receipt=qualify_reference_slrm_conditioning_v1(rgb=head_rgb,cameras=head_camera16,
        branch="HEAD",key=head_key,registry=registry,
        generating_checkpoint_sha256=generation_sha256)
    b,h=registry[body_key],registry[head_key]
    for k in ("source_asset_sha256","canonical_state_sha256","factory_actor_truth_sha256",
              "dataset_manifest_sha256","generating_checkpoint_sha256"):
        if b[k]!=h[k]:
            raise ValueError("DUAL_BRANCH_ACTOR_OR_STATE_DRIFT:"+k)
    if (not _sha(manifest_sha256) or b["dataset_manifest_sha256"]!=manifest_sha256
        or h["full_body_conditioning_sha256"]!=body_receipt
        or h["head_crop_boxes_sha256"]!=native_render_tensor_sha256_v1(boxes)
        or h["head_normalization_sha256"]!=frame.identity()
        or h.get("uncropped_generated_rgb_sha256")!=native_render_tensor_sha256_v1(full_rgb)):
        raise ValueError("DUAL_BRANCH_HEAD_BINDING_DRIFT")
    return body_rgb,head_rgb,digest_json(dict(schema=SCHEMA,body=body_receipt,
                    head=head_receipt,head_frame=frame.identity()))


def restore_mesh_branch_v1(model,checkpoint,*,expected_sha256,manifest_sha256):
    if not _sha(expected_sha256) or file_sha256(checkpoint)!=expected_sha256:
        raise ValueError("DUAL_BRANCH_CHECKPOINT_HASH")
    p=torch.load(checkpoint,map_location="cpu",weights_only=True)
    identity=p.get("identity",{})
    if (identity.get("schema")!=MESH_SCHEMA
        or p.get("identity_sha256")!=digest_json(identity)
        or identity.get("config",{}).get("phase")!=3
        or identity.get("representation")!=model.representation.branch_identity()
        or identity.get("manifest")!=manifest_sha256
        or type(p.get("step")) is not int or p["step"]<1):
        raise ValueError("DUAL_BRANCH_CHECKPOINT_IDENTITY")
    # LoRA-Torch state must be loaded unmerged; merge exactly once for eval.
    model.train()
    model.load_state_dict(p["model"],strict=True)
    model.requires_grad_(False)
    model.eval()
    return expected_sha256


@dataclass(frozen=True)
class DualBranchStateV1:
    body_planes: Tensor
    head_planes: Tensor
    frame: HeadFrameV1
    conditioning_sha256: str
    body_checkpoint_sha256: str
    head_checkpoint_sha256: str


class NativeDualBranchV1(nn.Module):
    """Two independent task adapters on the same verified ancestry.

    Instances currently duplicate frozen storage; no weight sharing claim.
    This is an inference/evidence path, not a new trainable reconstruction.
    """
    def __init__(self,body,head,*,body_checkpoint,head_checkpoint,
                 body_sha256,head_sha256,manifest_sha256):
        super().__init__()
        if (not isinstance(body,NativeMeshModelV1) or not isinstance(head,NativeMeshModelV1)
            or body.representation.branch!="FULL_BODY" or head.representation.branch!="HEAD"
            or body.representation.ancestor_sha256!=head.representation.ancestor_sha256
            or body_sha256==head_sha256
            or any(not _sha(x) for x in (body_sha256,head_sha256,manifest_sha256))):
            raise ValueError("DUAL_BRANCH_MODEL_IDENTITY")
        if {id(p) for p in body.parameters()} & {id(p) for p in head.parameters()}:
            raise ValueError("DUAL_BRANCH_SHARED_MUTABLE_PARAMETERS")
        if next(body.parameters()).device!=next(head.parameters()).device:
            raise ValueError("DUAL_BRANCH_DEVICE")
        self.body,self.head=body,head
        self.manifest=manifest_sha256
        self.body_sha=restore_mesh_branch_v1(body,body_checkpoint,expected_sha256=body_sha256,
                                             manifest_sha256=manifest_sha256)
        self.head_sha=restore_mesh_branch_v1(head,head_checkpoint,expected_sha256=head_sha256,
                                             manifest_sha256=manifest_sha256)
        self.eval()

    def train(self,mode=True):
        if mode:
            raise ValueError("DUAL_BRANCH_INFERENCE_ONLY")
        return super().train(False)

    @torch.no_grad()
    def forward(self,*,full_rgb,boxes,body_camera16,head_camera16,frame,
                body_key,head_key,registry,generation_sha256):
        body_rgb,head_rgb,receipt=qualify_dual_conditioning_v1(
            full_rgb=full_rgb,boxes=boxes,body_camera16=body_camera16,
            head_camera16=head_camera16,frame=frame,body_key=body_key,
            head_key=head_key,registry=registry,generation_sha256=generation_sha256,
            manifest_sha256=self.manifest)
        return DualBranchStateV1(self.body(body_rgb,body_camera16),
                self.head(head_rgb,head_camera16),frame,receipt,self.body_sha,self.head_sha)

    @torch.no_grad()
    def extract_branches(self,state,extractor,*,body_coarse,head_coarse,head_scale_policy,level=0):
        if (state.body_checkpoint_sha256!=self.body_sha
            or state.head_checkpoint_sha256!=self.head_sha
            or head_scale_policy not in HEAD_SCALE_POLICIES):
            raise ValueError("DUAL_BRANCH_EXTRACTION_IDENTITY")
        body_grid=ReferenceGridV1(HIGHRES_BODY_CELLS,BODY_EXTENT)
        head_grid=ReferenceGridV1(HEAD_CELLS,HEAD_SCALE_POLICIES[head_scale_policy])
        body=extract_reference_proposal_mesh_v1(self.body.field,state.body_planes,extractor,
                   coarse_cells=body_coarse,grid=body_grid,level=level)
        head=extract_reference_proposal_mesh_v1(self.head.field,state.head_planes,extractor,
                   coarse_cells=head_coarse,grid=head_grid,level=level)
        return dict(body=body,head=head,head_xyz_body=state.frame.head_to_body(head["xyz"]),
                    head_grid_policy=head_scale_policy,conditioning_sha256=state.conditioning_sha256,
                    authority="DUAL_BRANCH_UNMERGED_RESEARCH_SURFACES")


def overlap_weight_v1(xyz_body,frame,*,inner_half_extent,outer_half_extent):
    """Smooth compact head influence in body coordinates; candidate only."""
    if not 0<inner_half_extent<outer_half_extent:
        raise ValueError("DUAL_BRANCH_OVERLAP_WIDTH")
    x=frame.body_to_head(xyz_body)
    radius=x.abs().amax(-1)
    t=((outer_half_extent-radius)/(outer_half_extent-inner_half_extent)).clamp(0,1)
    return t*t*(3-2*t)


def blend_signed_overlap_v1(body_signed,head_signed,weight,*,head_to_body_field_scale):
    """Candidate implicit blend, not mesh welding and not metric SDF proof.

    Field scales must be measured, since render-supervised fields need not be
    metric distances. The scale is NOT inferred from the coordinate transform.
    """
    import math
    if (body_signed.shape!=head_signed.shape or weight.shape!=body_signed.shape
        or not math.isfinite(head_to_body_field_scale) or head_to_body_field_scale<=0
        or not bool(torch.isfinite(body_signed).all() and torch.isfinite(head_signed).all()
                    and torch.isfinite(weight).all() and ((weight>=0)&(weight<=1)).all())):
        raise ValueError("DUAL_BRANCH_OVERLAP_DOMAIN")
    return torch.lerp(body_signed,head_signed*head_to_body_field_scale,weight)


@torch.no_grad()
def measure_branch_overlap_v1(body_field,head_field,state,xyz_body,*,inner_half_extent,outer_half_extent):
    """Compare raw signs/semantic labels in the transition band before merging."""
    w=overlap_weight_v1(xyz_body,state.frame,inner_half_extent=inner_half_extent,
                       outer_half_extent=outer_half_extent)
    band=(w>0)&(w<1)
    if not bool(band.any()):
        raise ValueError("DUAL_BRANCH_NO_OVERLAP_SAMPLES")
    a=body_field(state.body_planes,xyz_body)
    b=head_field(state.head_planes,state.frame.body_to_head(xyz_body))
    return dict(overlap_samples=int(band.sum()),
        sign_disagreement=float(((a["field"]<0)!=(b["field"]<0))[band].float().mean()),
        semantic_disagreement=float((a["semantic"].argmax(-1)!=b["semantic"].argmax(-1))[band].float().mean()),
        body_abs_field_mean=float(a["field"][band].abs().mean()),
        head_abs_field_mean=float(b["field"][band].abs().mean()))


@dataclass(frozen=True)
class DualOverlapConfigV1:
    grid: ReferenceGridV1
    head_scale_policy: str
    inner_half_extent: float
    outer_half_extent: float
    head_to_body_field_scale: float

    def validate(self):
        import math
        self.grid.validate()
        if (self.head_scale_policy not in HEAD_SCALE_POLICIES
            or not all(math.isfinite(x) for x in (self.inner_half_extent,self.outer_half_extent,
                                                 self.head_to_body_field_scale))
            or not 0<self.inner_half_extent<self.outer_half_extent
            <=min(HEAD_SCALE_POLICIES[self.head_scale_policy])/2
            or self.head_to_body_field_scale<=0):
            raise ValueError("DUAL_BRANCH_FUSION_CONFIG")
        return self


@torch.no_grad()
def query_dual_overlap_v1(body_field,head_field,state,xyz,config,*,level):
    """Compose predictions in body coordinates without mixing carrier channels."""
    from .reference_slrm_field_v1 import reference_semantic_signed_v1, DEFORMATION_MULTIPLIER
    w=overlap_weight_v1(xyz,state.frame,inner_half_extent=config.inner_half_extent,
                         outer_half_extent=config.outer_half_extent)
    a=body_field(state.body_planes,xyz)
    f=reference_semantic_signed_v1(a["field"],a["semantic"],level)
    delta=a["deformation_raw"].tanh()/(config.grid.cells[2]*DEFORMATION_MULTIPLIER)
    rgb=a["rgb"].clone()
    semantic=a["semantic"].clone()
    if xyz.shape[0]!=1:
        raise ValueError("DUAL_BRANCH_SINGLE_ACTOR")
    use=w[0]>0
    if bool(use.any()):
        b=head_field(state.head_planes,state.frame.body_to_head(xyz[:,use]))
        head_f=reference_semantic_signed_v1(b["field"],b["semantic"],level)
        f=f.clone()
        f[:,use]=blend_signed_overlap_v1(f[:,use],head_f,w[:,use],
                            head_to_body_field_scale=config.head_to_body_field_scale)
        # Transform displacement as a vector, without translating it.
        hd=b["deformation_raw"].tanh()*state.frame.body_units_per_head_unit/(HEAD_CELLS[2]*DEFORMATION_MULTIPLIER)
        delta[:,use]=torch.lerp(delta[:,use],hd,w[:,use,None])
        rgb[:,use]=torch.lerp(rgb[:,use],b["rgb"],w[:,use,None])
        semantic[:,use]=torch.lerp(semantic[:,use],b["semantic"],w[:,use,None])
    return dict(field=f,delta_body=delta,rgb=rgb,semantic=semantic,head_weight=w)


@torch.no_grad()
def extract_dual_overlap_mesh_v1(dual: NativeDualBranchV1,state,extractor,*,
                                 config:DualOverlapConfigV1,level=0,query_chunk=16384):
    """Research seam candidate: one shared lattice, one FC surface.

    Exhaustive scan isolates merge error from proposal misses. A global lattice
    cannot promise the facial branch's native sampling density. Adaptive local
    refinement and neck seam/mechanics validation remain separate open work.
    """
    from .reference_slrm_field_v1 import sample_reference_carrier_v1
    from .sparse_layer_sign_scan_v1 import scan_exhaustive_signed_grid_v1
    from .experts.iris.vnext.flexicubes_sparse_v1 import (
        exhaustive_surface_cube_ids_v1,compact_active_grid_v1,PinnedSparseFlexiCubesV1)
    from models.iris.vnext.flexicubes_v1 import PinnedFlexiCubesV1
    config.validate()
    grid=config.grid
    device=state.body_planes.device
    if (state.body_checkpoint_sha256!=dual.body_sha or state.head_checkpoint_sha256!=dual.head_sha
        or not isinstance(extractor,PinnedFlexiCubesV1) or extractor.device!=device
        or extractor.weight_scale!=.5 or state.head_planes.device!=device):
        raise ValueError("DUAL_BRANCH_FUSION_IDENTITY")
    def metric(x):
        return (torch.round((x.float()+1)*.5*1e5)/1e5-.5)*x.new_tensor(grid.extent)
    def query(x):
        return query_dual_overlap_v1(dual.body.field,dual.head.field,state,x,config,level=level)
    signs=scan_exhaustive_signed_grid_v1(lambda x:query(metric(x))["field"],
                resolution=grid.cells,device=device,scene_dtype=torch.float32,query_chunk=query_chunk)
    global_cubes=exhaustive_surface_cube_ids_v1(signs,resolution=grid.cells).to(device)
    if len(global_cubes)>2_000_000:
        raise ValueError("DUAL_BRANCH_FUSION_CUBE_BUDGET")
    ids,cubes,_=compact_active_grid_v1(global_cubes,grid.cells)
    xyz=grid.xyz(ids)
    rows=[query(x[None]) for x in xyz.split(query_chunk)]
    field=torch.cat([x["field"][0] for x in rows]).float()
    delta=torch.cat([x["delta_body"][0] for x in rows]).float()
    raw=[]
    for c in cubes.split(2048):
        points=xyz[c]
        a=sample_reference_carrier_v1(state.body_planes,points.reshape(1,-1,3))
        p=dual.body.field.cube_parameters(a.reshape(1,len(c),8,240))[0]
        # Entire cube readout stays branch-specific. Blend only 21 predictions.
        w=overlap_weight_v1(points.mean(1),state.frame,
               inner_half_extent=config.inner_half_extent,outer_half_extent=config.outer_half_extent)
        use=w>0
        if bool(use.any()):
            h=sample_reference_carrier_v1(state.head_planes,
                   state.frame.body_to_head(points[use]).reshape(1,-1,3))
            q=dual.head.field.cube_parameters(h.reshape(1,int(use.sum()),8,240))[0]
            p[use]=torch.lerp(p[use],q,w[use,None])
        raw.append(p)
    params=torch.cat(raw).float()
    v,faces,reg=PinnedSparseFlexiCubesV1(extractor).extract(
        vertices_iris=xyz+delta,field=field,cubes=cubes,raw_parameters=params,
        global_cube_ids=global_cubes,global_vertex_ids=ids,
        exhaustive_negative_grid=signs,resolution=grid.cells,training=False)
    colors,roles,weights=[],[],[]
    for points in v.split(query_chunk):
        out=query(points[None])
        colors.append(out["rgb"][0]);roles.append(out["semantic"][0]);weights.append(out["head_weight"][0])
    return dict(xyz=v,faces=faces,rgb=torch.cat(colors),semantic=torch.cat(roles),
                head_weight=torch.cat(weights),regularizer=reg,
                conditioning_sha256=state.conditioning_sha256,
                body_checkpoint_sha256=state.body_checkpoint_sha256,
                head_checkpoint_sha256=state.head_checkpoint_sha256,
                authority="UNQUALIFIED_DUAL_BRANCH_FIELD_FUSION_EXPERIMENT")
