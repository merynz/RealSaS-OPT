from __future__ import annotations

"""Source-verified, posed TESSA M* -> 2D Graphics/SLR training bridge.

Pose-space geometry controls first-hit visibility, silhouette, normals, depth.
Canonical/rest-space M* VERTEX Graphics logits control UV RGB/roles from ONE H(x):
material appearance does not 'swim' with world coordinates under LBS motion.\nRGB uses Compiler-parity barycentric LOGIT blend then sigmoid; source roles\nuse per-face mean of vertex softmax, never hidden pixel H(x) samples.
The source camera/pose/2D targets are LOSS-ONLY and are never observations.

CPU BUSTED raster is a bounded differentiable correctness reference, not
GPU throughput qualification. CUDA requires the compiled PyTorch3D backend.
This is opaque first-hit M* raster; NO hidden-texel, UV-atlas, XPBD, cloth
material or final ProductProof authority is minted here.
"""
from dataclasses import asdict, dataclass
import math
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.iris.vnext.flexicubes_v1 import vertex_normals_v1
from .realsas_flexicubes_mesh_render_v1 import (
    _camera_check, stage3_default_raster_backend_v1,
    RASTER_ID, PYTORCH3D_RASTER_ID,
)
from .busted_raster_backend_v1 import BustedTorchRasterV1
from .pytorch3d_raster_backend_v1 import PyTorch3DRasterV1

from .surface_material_opacity_v1 import (
    SourceMaterialHitTeacherV1, qualified_surface_material_hit_loss_v1,
)

SCHEMA = "RealSaS.RSSvNext.NativeMstarPoseRasterTeacher.v1"
RENDER_SCHEMA = "RealSaS.RSSvNext.PosedIndexedMstarRaster.v1"
AUTHORITY = "QUALIFIED_SOURCE_NATIVE_POSE_RENDER_NOT_GENERATED"
VISIBLE_POLICY = "SOURCE_NATIVE_OPAQUE_ZBUFFER_FIRST_HIT"
LAYERED_VISIBLE_POLICY = "SOURCE_NATIVE_COMPLETE_PHYSICAL_DEPTH_MATERIAL_COMPOSITE_V1"


@dataclass(frozen=True)
class NativeMstarPoseRasterTargetV1:
    pose_index: int
    cameras: Tensor                # [1,1|2|6,13], TRAINING TEACHER ONLY
    height: int
    width: int
    rgb_white: Tensor              # [1,R,3] source-3D rendered image
    alpha: Tensor                  # [1,R,1] first-hit geometric alpha
    rgb_mask: Tensor               # [1,R] source-qualified
    alpha_mask: Tensor             # [1,R] source-qualified
    source_3d_truth_binding_sha256: str
    role_indices: Tensor | None = None        # [1,R], -1 UNKNOWN
    role_mask: Tensor | None = None           # [1,R] bool
    normal_xyz: Tensor | None = None          # [1,R,3] world normal
    normal_mask: Tensor | None = None         # [1,R] bool
    depth: Tensor | None = None               # [1,R,1] camera-forward depth
    depth_mask: Tensor | None = None          # [1,R] bool
    source_authority: str = AUTHORITY
    visibility_policy: str = VISIBLE_POLICY
    generated_completion_used_as_truth: bool = False
    material_hit_teacher: SourceMaterialHitTeacherV1 | None = None

    def validate(self, *, device: torch.device, role_count: int) -> None:
        if (
            type(self.pose_index) is not int or self.pose_index < 0
            or type(self.height) is not int or type(self.width) is not int
            or not 8 <= self.height <= 1024 or not 8 <= self.width <= 1024
            or self.source_authority != AUTHORITY
            or self.visibility_policy not in (VISIBLE_POLICY,LAYERED_VISIBLE_POLICY)
            or self.generated_completion_used_as_truth is not False
            or not isinstance(self.source_3d_truth_binding_sha256, str)
            or len(self.source_3d_truth_binding_sha256) != 64
            or any(ch not in "0123456789abcdef" for ch in
                   self.source_3d_truth_binding_sha256)
            or not isinstance(self.cameras, Tensor)
            or self.cameras.device != device
        ):
            raise ValueError("RSS_VNEXT_MSTAR_POSE_RENDER_TEACHER_DOMAIN")
        _camera_check(self.cameras)
        if self.visibility_policy==LAYERED_VISIBLE_POLICY and any(t is not None for t in (
            self.role_indices,self.role_mask,self.normal_xyz,self.normal_mask,self.depth,self.depth_mask)):
            raise ValueError("RSS_LAYERED_SOURCE_AMBIGUOUS_FIRST_HIT_TARGET")
        if self.material_hit_teacher is not None:
            if type(self.material_hit_teacher) is not SourceMaterialHitTeacherV1:
                raise ValueError("RSS_MATERIAL_HIT_TEACHER_TYPE")
            self.material_hit_teacher.validate(device)
        r = self.cameras.shape[1] * self.height * self.width
        values = (
            (self.rgb_white, (1, r, 3)),
            (self.alpha, (1, r, 1)),
            (self.rgb_mask, (1, r)),
            (self.alpha_mask, (1, r)),
        )
        if any(
            not isinstance(t, Tensor) or t.shape != shape or t.device != device
            for t, shape in values
        ) or (
            self.rgb_mask.dtype != torch.bool
            or self.alpha_mask.dtype != torch.bool
            or not bool(self.rgb_mask.any())
            or not bool(self.alpha_mask.any())
            or not torch.is_floating_point(self.rgb_white)
            or not torch.is_floating_point(self.alpha)
            or any(not bool(torch.isfinite(t).all())
                   for t in (self.rgb_white, self.alpha))
            or bool(((self.rgb_white < 0) | (self.rgb_white > 1)).any())
            or bool(((self.alpha < 0) | (self.alpha > 1)).any())
        ):
            raise ValueError("RSS_VNEXT_MSTAR_POSE_RENDER_TARGET_INVALID")
        optional = (
            (self.role_indices, self.role_mask, (1, r), (1, r)),
            (self.normal_xyz, self.normal_mask, (1, r, 3), (1, r)),
            (self.depth, self.depth_mask, (1, r, 1), (1, r)),
        )
        for target, mask, tshape, mshape in optional:
            if (target is None) != (mask is None):
                raise ValueError("RSS_VNEXT_MSTAR_POSE_RENDER_OPTIONAL_PAIR")
            if target is None:
                continue
            if (
                target.shape != tshape or mask.shape != mshape
                or mask.dtype != torch.bool
                or target.device != device or mask.device != device
                or not bool(mask.any())
            ):
                raise ValueError("RSS_VNEXT_MSTAR_POSE_RENDER_OPTIONAL_SHAPE")
            if target is self.role_indices:
                if (
                    target.dtype != torch.long
                    or bool((target[mask] < 0).any())
                    or bool((target[mask] >= role_count).any())
                ):
                    raise ValueError("RSS_VNEXT_MSTAR_POSE_RENDER_ROLE_DOMAIN")
            elif (
                not torch.is_floating_point(target)
                or not bool(torch.isfinite(target).all())
            ):
                raise ValueError("RSS_VNEXT_MSTAR_POSE_RENDER_OPTIONAL_FINITE")
        # Source-rendered 2D truth may only supervise rendered surface samples.
        # It cannot assert the RGB/normal of fully transparent background.
        for mask in (self.role_mask, self.normal_mask, self.depth_mask):
            if mask is not None and bool((mask & (self.alpha[..., 0] == 0)).any()):
                raise ValueError("RSS_VNEXT_MSTAR_POSE_RENDER_OCCLUDED_COLOR_TRUTH")


@dataclass(frozen=True)
class NativeMstarPoseRasterWeightsV1:
    rgb: float = 1.
    alpha: float = 1.
    role: float = 0.25
    normal: float = 0.25
    depth: float = 0.25
    # Opt-in until native corpus has qualified masks and the new objective
    # identity is frozen. Old checkpoint weights cannot silently enable it.
    rgb_edge: float = 0.
    alpha_edge: float = 0.
    material_hits: float = 0.
    use_surface_appearance_lattice: bool = False
    use_student_layered_raster: bool = False
    layered_samples_per_axis: int = 2
    layered_max_hits: int = 8

    def validate(self) -> None:
        if (type(self.use_surface_appearance_lattice) is not bool
            or type(self.use_student_layered_raster) is not bool
            or type(self.layered_samples_per_axis) is not int or self.layered_samples_per_axis not in (1,2)
            or type(self.layered_max_hits) is not int or not 1<=self.layered_max_hits<=8
            or (self.use_student_layered_raster and not self.use_surface_appearance_lattice)
            or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
                   for k,x in asdict(self).items() if k not in ("use_surface_appearance_lattice",
                      "use_student_layered_raster","layered_samples_per_axis","layered_max_hits"))
            or self.rgb <= 0 or self.alpha <= 0):
            raise ValueError("RSS_VNEXT_MSTAR_POSE_RENDER_LOSS_POLICY")


@dataclass(frozen=True)
class NativeMstarPoseRasterV1:
    rgb_white: Tensor             # [1,R,3] in source top-left order
    alpha: Tensor                 # [1,R,1]
    roles: Tensor                 # [1,R,K]
    normal_xyz: Tensor            # [1,R,3]
    depth: Tensor                 # [1,R,1]
    raster_backend_id: str
    authority: str = "MODEL_POSED_MSTAR_RENDER_NOT_SOURCE_TRUTH"


def render_posed_indexed_mstar_v1(
    *, rest_xyz: Tensor, posed_xyz: Tensor, faces: Tensor,
    scene_triplanes: Tensor, iris: nn.Module,
    graphics_head: nn.Module, role_head: nn.Module,
    cameras: Tensor, height: int, width: int,
    raster_backend=None, query_chunk: int = 32768,
    use_surface_appearance_lattice: bool = False,
    _shared_surface: dict | None = None,
) -> NativeMstarPoseRasterV1:
    """Real indexed M* raster, NOT separately extracted FC or source mesh."""
    _camera_check(cameras)
    if type(use_surface_appearance_lattice) is not bool:
        raise ValueError("RSS_APPEARANCE_TRAINING_POLICY")
    if (
        rest_xyz.ndim != 3 or posed_xyz.shape != rest_xyz.shape
        or rest_xyz.shape[0] != 1 or rest_xyz.shape[2] != 3
        or not isinstance(faces, Tensor) or faces.ndim != 2
        or faces.shape[1] != 3 or not 1 <= faces.shape[0] <= 250000
        or faces.dtype not in (torch.long, torch.int64)
        or not 3 <= rest_xyz.shape[1] <= 250000
        or int(faces.min()) < 0 or int(faces.max()) >= rest_xyz.shape[1]
        or not bool(torch.isfinite(rest_xyz).all())
        or not bool(torch.isfinite(posed_xyz).all())
        or not isinstance(scene_triplanes, Tensor)
        or scene_triplanes.ndim != 5
        or scene_triplanes.shape[:2] != (1, 3)
        or any(t.device != rest_xyz.device for t in
               (posed_xyz, faces, scene_triplanes, cameras))
        or type(height) is not int or type(width) is not int
        or not 8 <= height <= 1024 or not 8 <= width <= 1024
        or height * width * cameras.shape[1] > 6 * 1024 * 1024
        or type(query_chunk) is not int or not 128 <= query_chunk <= 262144
    ):
        raise ValueError("RSS_VNEXT_MSTAR_POSE_RASTER_INPUT_DOMAIN")
    if raster_backend is None:
        raster_backend = stage3_default_raster_backend_v1(rest_xyz.device)
    if raster_backend not in (BustedTorchRasterV1, PyTorch3DRasterV1):
        raise ValueError("RSS_VNEXT_MSTAR_POSE_RASTER_BACKEND_UNQUALIFIED")
    if (
        rest_xyz.device.type == "cuda"
        and raster_backend is not PyTorch3DRasterV1
    ):
        raise ValueError("RSS_VNEXT_MSTAR_POSE_RASTER_CUDA_COMPILED_ONLY")
    renderer_id = (
        PYTORCH3D_RASTER_ID if raster_backend is PyTorch3DRasterV1 else RASTER_ID
    )
    context = raster_backend.RasterizeCudaContext()
    tri = faces.to(dtype=torch.int32).contiguous()
    rest = rest_xyz[0].float()
    posed = posed_xyz[0].float()
    normals = vertex_normals_v1(posed, faces).float()
    # Reuse only within one loss invocation: graph-connected rest attributes
    # are never detached or kept across optimizer steps.
    binding=(rest_xyz,faces,scene_triplanes,iris,graphics_head,role_head)
    if _shared_surface is not None and "attributes" in _shared_surface:
        old=_shared_surface["binding"]
        if (any(a is not b for a,b in zip(old,binding,strict=True))
            or _shared_surface["policy"]!=(use_surface_appearance_lattice,query_chunk)):
            raise RuntimeError("RSS_APPEARANCE_SHARED_SURFACE_DRIFT")
        vertex_logits,face_role_prob,appearance=_shared_surface["attributes"]
    else:
        # Compiler's canonical Graphics UV ABI is vertex logits -> face
        # barycentric LOGIT interpolation -> sigmoid, NOT independent per-pixel
        # H(x) evaluation and NOT barycentric interpolation of sigmoid RGB.
        # It consumes the exact vertex logits emitted by mesh_bridge.forward_seeded.
        graphics_chunks, role_chunks = [], []
        for start in range(0, rest.shape[0], query_chunk):
            h = iris.query(
                scene_triplanes,
                rest[None, start:start+query_chunk].to(scene_triplanes.dtype),
            )["H"]
            graphics_logits = graphics_head(h)
            semantic_logits = role_head(h)
            if (
                graphics_logits.ndim != 3 or graphics_logits.shape[-1] != 5
                or semantic_logits.ndim != 3
                or not 2 <= semantic_logits.shape[-1] <= 16
                or graphics_logits.shape[:2] != semantic_logits.shape[:2]
            ):
                raise RuntimeError("RSS_VNEXT_MSTAR_POSE_GRAPHICS_HEAD_ABI")
            graphics_chunks.append(graphics_logits.float())
            role_chunks.append(semantic_logits.float())
        vertex_logits = torch.cat(graphics_chunks, dim=1)
        vertex_role_prob = torch.softmax(torch.cat(role_chunks, dim=1), dim=-1)
        # Compiler atlas uses the mean vertex softmax per face (independent of
        # the RGB texel barycentric location), not softmax of a logit mixture.
        face_role_prob = vertex_role_prob[0, faces].mean(dim=1)
        appearance=None
        if use_surface_appearance_lattice:
            from .surface_appearance_lattice_v1 import (
                query_surface_appearance_lattice_v1,
            )
            appearance=query_surface_appearance_lattice_v1(
                rest_xyz=rest_xyz,faces=faces,scene_triplanes=scene_triplanes,
                iris=iris,graphics_head=graphics_head)
        if _shared_surface is not None:
            _shared_surface.update(binding=binding,policy=(use_surface_appearance_lattice,query_chunk),
                attributes=(vertex_logits,face_role_prob,appearance))
    if appearance is not None:
        from .surface_appearance_lattice_v1 import interpolate_surface_appearance_lattice_v1
    per_view = []
    for vi in range(cameras.shape[1]):
        camera = cameras[0, vi].float()
        delta = posed - camera[None, :3]
        right = (delta @ camera[3:6]) / camera[12]
        up = (delta @ camera[6:9]) / camera[12]
        forward = delta @ camera[9:12]
        with torch.no_grad():
            zmin = forward.min() - 0.05
            zmax = forward.max() + 0.05
        if float((zmax - zmin).detach()) <= 1e-5:
            raise ValueError("RSS_VNEXT_MSTAR_POSE_RASTER_DEPTH_DEGENERATE")
        z = (forward - zmin) * 2. / (zmax - zmin) - 1.
        clip = torch.stack(
            (right, up, z, torch.ones_like(right)), dim=-1
        ).contiguous()[None]
        rast, _ = raster_backend.rasterize(
            context, clip, tri, resolution=(height, width),
        )
        # The face is selected from posed geometry, while the vertex
        # Graphics/SLR attributes are evaluated once at canonical rest XYZ.
        # This precisely matches the current Compiler's vertex-logit atlas
        # source; no separately hallucinated per-pixel H source or art mesh.
        posed_sample, _ = raster_backend.interpolate(posed[None], rast, tri)
        normal_sample, _ = raster_backend.interpolate(normals[None], rast, tri)
        if appearance is None:
            interpolated_logits, _ = raster_backend.interpolate(vertex_logits,rast,tri)
        else:
            n,lattice=appearance
            w0,w1=rast[...,0],rast[...,1]
            bary=torch.stack((w0,w1,1.-w0-w1),dim=-1)
            interpolated_logits=interpolate_surface_appearance_lattice_v1(
                lattice,n,rast[...,3].long()-1,bary)
        coverage = (rast[..., 3:4] > 0).to(dtype=rest.dtype)
        # Compiler: sigmoid(linear barycentric mix of source vertex logits).
        # The first-hit/coverage decision is non-differentiable, but visible
        # barycentrics, surface pose and color logits retain gradient paths.
        color = torch.sigmoid(interpolated_logits[..., :3]) * coverage
        face_index = rast[..., 3].long() - 1
        if not bool((face_index >= 0).any()):
            raise RuntimeError("RSS_VNEXT_MSTAR_POSE_RASTER_NO_VISIBLE_SOURCE_SURFACE")
        role = face_role_prob[face_index.clamp_min(0)] * coverage
        rgba = torch.cat((color * coverage, coverage), dim=-1)
        smooth = raster_backend.antialias(rgba, rast, clip, tri).clamp(0., 1.)
        alpha = smooth[..., 3:4]
        white = (smooth[..., :3] + 1. - alpha).clamp(0., 1.)
        normal = F.normalize(normal_sample, dim=-1, eps=1e-8) * coverage
        depth = (
            (posed_sample - camera[None, None, None, :3])
            * camera[None, None, None, 9:12]
        ).sum(-1, keepdim=True) * coverage
        # Raster backends emit bottom-left; source PNG is top-left.
        per_view.append(tuple(
            t.flip(dims=(1,)).reshape(1, height*width, -1)
            for t in (white, alpha, role*coverage, normal, depth)
        ))
    groups = [
        torch.cat([x[i] for x in per_view], dim=1)
        for i in range(5)
    ]
    return NativeMstarPoseRasterV1(
        rgb_white=groups[0], alpha=groups[1], roles=groups[2],
        normal_xyz=groups[3], depth=groups[4],
        raster_backend_id=renderer_id,
    )


def masked_presentation_edge_loss_v1(
    predicted: Tensor, target: Tensor, known: Tensor, *,
    height: int, width: int,
) -> Tensor:
    """Preserve source color transitions and silhouette, not invented edges.

    Each adjacent pair must have two independently qualified pixels from
    the SAME camera. RGB and alpha use their own masks. No unknown-as-zero,
    no edge between cameras, no artist-independent toon prior.
    """
    if (
        predicted.ndim != 3 or predicted.shape != target.shape
        or predicted.shape[:2] != known.shape or known.dtype != torch.bool
        or height < 2 or width < 2
        or predicted.shape[1] % (height * width) != 0
    ):
        raise ValueError("RSS_VNEXT_PRESENTATION_EDGE_DOMAIN")
    b, r, c = predicted.shape
    v = r // (height * width)
    pred = predicted.reshape(b, v, height, width, c).float()
    ref = target.reshape(b, v, height, width, c).float()
    mask = known.reshape(b, v, height, width)
    total = pred.new_zeros(())
    count = 0
    for axis in (2, 3):
        lo = [slice(None)] * 5
        hi = [slice(None)] * 5
        lo[axis] = slice(None, -1)
        hi[axis] = slice(1, None)
        a, z = tuple(lo), tuple(hi)
        valid = mask[a[:-1]] & mask[z[:-1]]
        if bool(valid.any()):
            dp = pred[z][valid] - pred[a][valid]
            dt = ref[z][valid] - ref[a][valid]
            total = total + (dp - dt).abs().sum()
            count += int(valid.sum().item()) * c
    if not count:
        raise ValueError("RSS_VNEXT_PRESENTATION_EDGE_NO_QUALIFIED_PAIR")
    return total / count


def qualified_product_mstar_pose_loss_v1(
    *, model, state, mesh, predicted_posed_xyz: Tensor | None,
    batch, seeded_teacher, target: NativeMstarPoseRasterTargetV1 | tuple[NativeMstarPoseRasterTargetV1,...] | None,
    admission_key: str | tuple[str,...], trusted_registry: Mapping[str, Mapping[str, object]],
    dataset_manifest_sha256: str, loss_weights: NativeMstarPoseRasterWeightsV1,
    tensor_digest, axis_sequence_digest, seeded_mstar_address_digest,
    _shared_surface: dict | None = None,
) -> tuple[Tensor | None, dict[str, Tensor] | None, int]:
    """Fail closed on any unbound source-native pose/render/mesh teacher.

    A bounded pose group supervises one canonical surface through independently
    admitted rendered observations. No optical-flow guess or screen-pixel
    equality prior; legitimate visibility, silhouette and depth may change.
    Each pose receives equal objective weight, and shares the same H queries.
    """
    if isinstance(target,tuple) or isinstance(admission_key,tuple):
        if (type(target) is not tuple or type(admission_key) is not tuple
            or not 2<=len(target)<=4 or len(target)!=len(admission_key)
            or any(type(t) is not NativeMstarPoseRasterTargetV1 for t in target)
            or any(type(k) is not str or not k for k in admission_key)
            or len(set(admission_key))!=len(admission_key)
            or any(type(t.pose_index) is not int for t in target)
            or len({t.pose_index for t in target})!=len(target)
            or _shared_surface is not None):
            raise ValueError("RSS_VNEXT_MSTAR_POSE_GROUP_DOMAIN")
        for t in target:
            t.validate(device=mesh.rest_vertices_iris.device,
                       role_count=model.cfg.semantic_role_schema().count)
        if sum(t.height*t.width*t.cameras.shape[1] for t in target)>6*1024*1024:
            raise ValueError("RSS_VNEXT_MSTAR_POSE_GROUP_PIXEL_BUDGET")
        if loss_weights.use_student_layered_raster:
            from .student_layered_raster_v1 import MAX_HIT_SLOTS
            if sum(t.height*t.width*t.cameras.shape[1] for t in target)*loss_weights.layered_samples_per_axis**2*(loss_weights.layered_max_hits+1)>MAX_HIT_SLOTS:
                raise ValueError("RSS_LAYERED_POSE_GROUP_BUDGET_OR_DOMAIN")
        shared={}
        losses=[]
        terms={}
        pixels=0
        for t,k in zip(target,admission_key,strict=True):
            loss,parts,count=qualified_product_mstar_pose_loss_v1(
                model=model,state=state,mesh=mesh,predicted_posed_xyz=predicted_posed_xyz,
                batch=batch,seeded_teacher=seeded_teacher,target=t,admission_key=k,
                trusted_registry=trusted_registry,dataset_manifest_sha256=dataset_manifest_sha256,
                loss_weights=loss_weights,tensor_digest=tensor_digest,
                axis_sequence_digest=axis_sequence_digest,
                seeded_mstar_address_digest=seeded_mstar_address_digest,
                _shared_surface=shared)
            losses.append(loss)
            for name,value in parts.items():
                terms[name]=terms.get(name,0)+value/len(target)
            pixels+=count
        return torch.stack(losses).mean(),terms,pixels
    if target is None and not admission_key:
        return None, None, 0
    if (
        not isinstance(target, NativeMstarPoseRasterTargetV1)
        or type(admission_key) is not str or not admission_key or not isinstance(trusted_registry, Mapping)
        or not isinstance(predicted_posed_xyz, Tensor)
        or seeded_teacher.native_pose_transport is None
        or seeded_teacher.source_pose_matrices is None
        or seeded_teacher.source_pose_mask is None
        or batch.axis_teacher_sequence is None
        or mesh.seeded_surface is None
    ):
        raise ValueError("RSS_VNEXT_MSTAR_POSE_RENDER_NATIVE_POSE_REQUIRED")
    loss_weights.validate()
    target.validate(
        device=mesh.rest_vertices_iris.device,
        role_count=model.cfg.semantic_role_schema().count,
    )
    layered=target.visibility_policy==LAYERED_VISIBLE_POLICY
    if layered!=loss_weights.use_student_layered_raster:
        raise ValueError("RSS_LAYERED_SOURCE_TARGET_POLICY_MISMATCH")
    if layered and (not model.cfg.surface_material_opacity_enabled or
                    getattr(model,"graphics_material_opacity",None) is None):
        raise ValueError("RSS_LAYERED_MATERIAL_HEAD_REQUIRED")
    pose = target.pose_index
    source_matrices = seeded_teacher.source_pose_matrices
    source_mask = seeded_teacher.source_pose_mask
    if (
        source_matrices.ndim != 5 or source_matrices.shape[0] != 1
        or source_mask.ndim != 3 or source_mask.shape[0] != 1
        or source_mask.shape[1] != source_matrices.shape[1]
        or source_mask.shape[2] != mesh.rest_vertices_iris.shape[1]
        or pose >= source_matrices.shape[1]
        or predicted_posed_xyz.ndim != 4
        or predicted_posed_xyz.shape[:2] != source_matrices.shape[:2]
        or predicted_posed_xyz.shape[2:] != mesh.rest_vertices_iris.shape[1:]
        or not bool(source_mask[0, pose].all())
    ):
        raise ValueError("RSS_VNEXT_MSTAR_POSE_RENDER_POSE_ADDRESS_INVALID")
    row = trusted_registry.get(admission_key)
    topo = seeded_mstar_address_digest(mesh.seeded_surface)
    expected = {
        "schema": SCHEMA,
        "admission_status": "QUALIFIED_SOURCE_NATIVE_MSTAR_POSE_RENDER",
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "source_asset_sha256": seeded_teacher.source_asset_sha256,
        "source_qualification_key": batch.source_qualification_key,
        "observed_rgba_sha256": tensor_digest(batch.rgba),
        "original_camera_sha256": tensor_digest(batch.camera_features),
        "source_binding_sha256": batch.product_source_binding_sha256,
        "generation_checkpoint_sha256": batch.product_generation_checkpoint_sha256,
        "candidate_mstar_topology_address_sha256": topo,
        "axis_teacher_sequence_sha256": axis_sequence_digest(
            batch.axis_teacher_sequence
        ),
        "native_pose_transport_receipt_sha256":
            seeded_teacher.native_pose_transport.receipt_sha256(),
        "source_pose_matrices_sha256": tensor_digest(source_matrices),
        "source_pose_mask_sha256": tensor_digest(source_mask),
        "pose_index": pose,
        "render_height": target.height,
        "render_width": target.width,
        "source_camera_sha256": tensor_digest(target.cameras),
        "target_rgb_white_sha256": tensor_digest(target.rgb_white),
        "target_alpha_sha256": tensor_digest(target.alpha),
        "target_rgb_mask_sha256": tensor_digest(target.rgb_mask),
        "target_alpha_mask_sha256": tensor_digest(target.alpha_mask),
        "target_role_sha256": (
            tensor_digest(target.role_indices)
            if target.role_indices is not None else None
        ),
        "target_role_mask_sha256": (
            tensor_digest(target.role_mask)
            if target.role_mask is not None else None
        ),
        "target_normal_sha256": (
            tensor_digest(target.normal_xyz)
            if target.normal_xyz is not None else None
        ),
        "target_normal_mask_sha256": (
            tensor_digest(target.normal_mask)
            if target.normal_mask is not None else None
        ),
        "target_depth_sha256": (
            tensor_digest(target.depth)
            if target.depth is not None else None
        ),
        "target_depth_mask_sha256": (
            tensor_digest(target.depth_mask)
            if target.depth_mask is not None else None
        ),
        "source_3d_truth_binding_sha256":
            target.source_3d_truth_binding_sha256,
        "source_visibility_authority": target.visibility_policy,
        "source_renderer_independent_of_student": True,
        "generated_six_views_are_not_source_gt": True,
        "source_native_pose_was_verified_before_renderer": True,
        "source_material_opacity_policy": ("INDEPENDENT_MATERIAL_ALPHA_NOT_COVERAGE"
                                            if layered else "OPAQUE_SURFACE_ONLY"),
        "source_truth_is_loss_only": True,
    }
    if layered:
        expected.update(source_layered_composite_complete_on_qualified_masks=True,
                        source_layered_color_space="STRAIGHT_RGB_WHITE_MATTE_V1",
                        source_layered_depth_order="PHYSICAL_DEPTH_ONLY",
                        source_layered_no_truncated_or_unknown_hits=True)
    if row is None or any(row.get(k) != v for k, v in expected.items()):
        raise ValueError("RSS_VNEXT_MSTAR_POSE_RENDER_SOURCE_RECEIPT_DRIFT")
    if (target.material_hit_teacher is not None) != (loss_weights.material_hits>0):
        raise ValueError("RSS_MATERIAL_HIT_EXPLICIT_POLICY_REQUIRED")
    material_loss=None
    if target.material_hit_teacher is not None:
        material_loss,_=qualified_surface_material_hit_loss_v1(
            model=model,state=state,target=target.material_hit_teacher,
            receipt=row,tensor_digest=tensor_digest)
    if layered:
        from .student_layered_raster_v1 import render_student_layered_pose_v1
        predicted_rgb,predicted_alpha=render_student_layered_pose_v1(
            rest_xyz=mesh.rest_vertices_iris,posed_xyz=predicted_posed_xyz[:,pose],
            faces=mesh.faces,scene_triplanes=state.scene_triplanes,iris=model.iris,
            graphics_head=model.graphics,material_head=model.graphics_material_opacity,
            cameras=target.cameras,height=target.height,width=target.width,
            samples=loss_weights.layered_samples_per_axis,max_layers=loss_weights.layered_max_hits,
            shared=_shared_surface)
    else:
        raster = render_posed_indexed_mstar_v1(
            rest_xyz=mesh.rest_vertices_iris,
            posed_xyz=predicted_posed_xyz[:, pose],
            faces=mesh.faces, scene_triplanes=state.scene_triplanes,
            iris=model.iris, graphics_head=model.graphics,
            role_head=model.presentation_role_head,
            cameras=target.cameras,
            height=target.height, width=target.width,
            use_surface_appearance_lattice=loss_weights.use_surface_appearance_lattice,
            _shared_surface=_shared_surface,
        )
        if raster.authority != "MODEL_POSED_MSTAR_RENDER_NOT_SOURCE_TRUTH":
            raise RuntimeError("RSS_VNEXT_MSTAR_POSE_RASTER_AUTHORITY_DRIFT")
        predicted_rgb,predicted_alpha=raster.rgb_white,raster.alpha
    def selected_mse(a: Tensor, b: Tensor, m: Tensor) -> Tensor:
        return F.mse_loss(a[m].float(), b[m].float())
    parts: dict[str, Tensor] = {
        "rgb": selected_mse(predicted_rgb,target.rgb_white,target.rgb_mask),
        "alpha": selected_mse(
            predicted_alpha[..., 0],target.alpha[..., 0],target.alpha_mask,
        ),
    }
    if material_loss is not None:
        parts["material_hits"]=material_loss
    if loss_weights.rgb_edge > 0:
        parts["rgb_edge"] = masked_presentation_edge_loss_v1(
            predicted_rgb, target.rgb_white, target.rgb_mask,
            height=target.height, width=target.width,
        )
    if loss_weights.alpha_edge > 0:
        parts["alpha_edge"] = masked_presentation_edge_loss_v1(
            predicted_alpha, target.alpha, target.alpha_mask,
            height=target.height, width=target.width,
        )
    if target.role_indices is not None:
        parts["role"] = F.nll_loss(
            torch.log(raster.roles[target.role_mask].clamp_min(1e-8)),
            target.role_indices[target.role_mask],
        )
    if target.normal_xyz is not None:
        pred = F.normalize(
            raster.normal_xyz[target.normal_mask], dim=-1, eps=1e-8,
        )
        ref = F.normalize(
            target.normal_xyz[target.normal_mask], dim=-1, eps=1e-8,
        )
        parts["normal"] = (1. - (pred * ref).sum(-1)).mean()
    if target.depth is not None:
        parts["depth"] = selected_mse(
            raster.depth[..., 0], target.depth[..., 0], target.depth_mask,
        )
    coefficients = asdict(loss_weights)
    total = sum(
        (coefficients[name] * term for name, term in parts.items()),
        predicted_rgb.new_zeros(()),
    )
    if not bool(torch.isfinite(total).all()):
        raise RuntimeError("RSS_VNEXT_MSTAR_POSE_RENDER_LOSS_NONFINITE")
    return total, parts, int(target.rgb_mask.sum().item())


__all__ = [
    "SCHEMA", "RENDER_SCHEMA", "AUTHORITY", "VISIBLE_POLICY", "LAYERED_VISIBLE_POLICY",
    "NativeMstarPoseRasterTargetV1", "NativeMstarPoseRasterWeightsV1",
    "NativeMstarPoseRasterV1", "render_posed_indexed_mstar_v1",
    "qualified_product_mstar_pose_loss_v1", "masked_presentation_edge_loss_v1",
]
