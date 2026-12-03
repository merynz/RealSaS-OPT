from __future__ import annotations

"""Differentiable IRIS→FlexiCubes→TESSA *surface witness*, never canonical mesh.

This module reuses our pinned NVIDIA FlexiCubes adapter and the SAME live
triplane H(x) as RSS.vNext. It is NOT a second independent reconstruction
network, a topology teacher, or an assignment of source material ownership.

Signed fields are only a conditional branch. A model may *hypothesize* a
signed surface at inference, but the 2-view input alone cannot qualify a
globally watertight physical source. Open/modular/UDF source geometry needs
a separate surface-patch route and this module must not silently close it.

Training FlexiCubes emits a differentiable four-triangle split per quad;
production extraction emits a discrete two-triangle split. TESSA's output
face list is independent until correspondence/posed consequences are proven.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models.iris.vnext.scene_core_v1 import IRISVNextSceneCoreV1
from .semantic_geometry_prior import (
    RSSvNextSemanticLayerSpec,
    RSSvNextSemanticRoleSchema,
    semantic_equivalent_signed_field,
    reference_isolated_role_index_v1,
    reference_six_neighbor_halo_v1,
)


SIGNED_HOLE_POLICY_V1 = "EQ14_DIRECTED_AXIS_EDGES_SIGN_TO_BINARY_SUM_V1"
EXTRACTION_LATTICE_POLICY_V1 = "CELL_RELATIVE_EIGHTH_BOUNDARY_TAPER_V1"


def deform_extraction_lattice_v1(grid: Tensor, delta: Tensor, *,
                                  resolution: int | tuple[int,int,int],
                                  maximum_extraction_delta: float) -> Tensor:
    """Bound each coordinate to one eighth of its own normalized cell width.

    Keep the learned shared-H delta contract intact. Scale its amplitude
    only here, on the actual extraction grid, in FP32 for dense/sparse
    consistency. Preserve the existing boundary taper, not source geometry.
    """
    import math
    cells=(resolution,)*3 if type(resolution) is int else resolution
    if (type(cells) is not tuple or len(cells)!=3
        or any(type(n) is not int or not 2<=n<=512 for n in cells)
        or type(maximum_extraction_delta) not in (float,int)
        or not math.isfinite(maximum_extraction_delta)
        or not 0<float(maximum_extraction_delta)<=.25
        or grid.ndim!=2 or grid.shape[-1]!=3 or delta.shape!=grid.shape
        or not grid.is_floating_point() or not delta.is_floating_point()
        or grid.device!=delta.device
        or not bool(torch.isfinite(grid).all()) or not bool(torch.isfinite(delta).all())
        or bool((grid.abs()>1.000001).any())):
        raise ValueError("RSS_VNEXT_FC_LATTICE_DEFORMATION_DOMAIN")
    g=grid.float()
    cap=g.new_tensor([min(float(maximum_extraction_delta),.25/n) for n in cells])
    normalized=(delta.float()/float(maximum_extraction_delta)).clamp(-1.,1.)
    return g+(1-g.abs()).clamp_min(0)*normalized*cap


def signed_grid_shape_v1(xyz: Tensor) -> tuple[int, int, int]:
    """Validate dense lexicographic XYZ lattice before using axis adjacency."""
    if xyz.ndim != 3 or xyz.shape[0] != 1 or xyz.shape[2] != 3 or not bool(torch.isfinite(xyz).all()):
        raise ValueError("REFERENCE_HOLE_GRID_DOMAIN")
    axes = [torch.unique(xyz[0, :, axis], sorted=True) for axis in range(3)]
    shape = tuple(len(a) for a in axes)
    if min(shape) < 2 or shape[0] * shape[1] * shape[2] != xyz.shape[1]:
        raise ValueError("REFERENCE_HOLE_DENSE_GRID_REQUIRED")
    grid = xyz[0].reshape(*shape, 3)
    for i, a in enumerate(axes):
        view = [1, 1, 1]
        view[i] = len(a)
        if not torch.equal(grid[..., i], a.reshape(view).expand(shape)):
            raise ValueError("REFERENCE_HOLE_GRID_ORDER")
    return shape


def signed_hole_loss_v1(field: Tensor, *, eligible: Tensor | None = None) -> Tensor:
    """Eq.14 sum over directed edges, positive endpoint toward negative.

    The published sign target -1 is converted to binary zero before BCE.
    This yields softplus(f_positive), not BCE with an invalid -1 target.
    Selection is nondifferentiable; gradients reach only positive endpoints.
    Optional eligibility restricts both endpoints (product safety extension).
    Never interpret the regularizer as evidence of native surface closure.
    """
    if (field.ndim != 4 or min(field.shape) < 1 or not field.is_floating_point()
        or not bool(torch.isfinite(field).all())):
        raise ValueError("REFERENCE_HOLE_FIELD_DOMAIN")
    if eligible is not None and (eligible.shape != field.shape or eligible.dtype != torch.bool
                                or eligible.device != field.device):
        raise ValueError("REFERENCE_HOLE_ELIGIBILITY_DOMAIN")
    total = field.float().sum() * 0.
    for axis in (1, 2, 3):
        lo = field.narrow(axis, 0, field.shape[axis] - 1)
        hi = field.narrow(axis, 1, field.shape[axis] - 1)
        a = (lo > 0) & (hi < 0)
        b = (hi > 0) & (lo < 0)
        if eligible is not None:
            valid = eligible.narrow(axis, 0, field.shape[axis] - 1) & eligible.narrow(axis, 1, field.shape[axis] - 1)
            a = a & valid
            b = b & valid
        total = total + F.softplus(lo[a].float()).sum() + F.softplus(hi[b].float()).sum()
    return total


def signed_surface_hole_regularizer_v1(witness, *, expected_cells: tuple[int,int,int]) -> Tensor:
    """Regularize the actual dense signed extraction field, never an OPEN UDF."""
    if witness.source_policy != "SIGNED_HYPOTHESIS_ONLY" or witness.sparse_product_resolution is not None:
        raise ValueError("RSS_VNEXT_FC_HOLE_DENSE_SIGNED_FIELD_REQUIRED")
    shape = signed_grid_shape_v1(witness.sample_grid_xyz)
    if shape != tuple(n+1 for n in expected_cells):
        raise ValueError("RSS_VNEXT_FC_HOLE_GRID_RESOLUTION_DRIFT")
    if witness.signed_field_grid.shape != witness.sample_grid_xyz.shape[:2]:
        raise ValueError("RSS_VNEXT_FC_HOLE_FIELD_ADDRESS_DRIFT")
    return signed_hole_loss_v1(witness.signed_field_grid.reshape(1,*shape))


@dataclass
class RSSvNextFlexiCubesSurfaceEvidence:
    xyz: Tensor                 # [1,V,3] dynamically extracted *witness* points
    faces: Tensor               # [F,3] witness connectivity only; NOT TESSA mesh
    local_features: Tensor      # [1,V,H] same scene H(x), not a new latent
    presentation_role_logits: Tensor  # [1,V,K]
    regularizer: Tensor         # differentiable L_dev from pinned extractor
    sample_grid_xyz: Tensor     # [1,G,3] shared local field query coordinates
    signed_field_grid: Tensor   # [1,G] optional semantic-equivalent signed field
    cube_parameters: Tensor     # [C,21] learned β12/α8/γ1
    source_policy: str
    layer_name: str
    evidence_authority: str = "UNQUALIFIED_FLEXICUBES_SURFACE_WITNESS"
    sparse_product_resolution: tuple[int,int,int] | None = None
    sparse_global_vertex_ids: Tensor | None = None
    sparse_global_cube_ids: Tensor | None = None
    sparse_sign_sha256: str | None = None

    def validate(self, *, carrier_dim: int, role_count: int) -> None:
        if self.xyz.ndim != 3 or self.xyz.shape[0] != 1 or self.xyz.shape[-1] != 3:
            raise ValueError("RSS_VNEXT_FC_WITNESS_VERTEX_SHAPE")
        n = self.xyz.shape[1]
        if self.faces.ndim != 2 or self.faces.shape[-1] != 3 or not self.faces.numel():
            raise ValueError("RSS_VNEXT_FC_WITNESS_FACE_SHAPE")
        if int(self.faces.min()) < 0 or int(self.faces.max()) >= n:
            raise ValueError("RSS_VNEXT_FC_WITNESS_FACE_ADDRESS")
        if self.local_features.shape != (1, n, carrier_dim):
            raise ValueError("RSS_VNEXT_FC_WITNESS_CARRIER_ADDRESS")
        if self.presentation_role_logits.shape != (1, n, role_count):
            raise ValueError("RSS_VNEXT_FC_WITNESS_ROLE_ADDRESS")
        if self.cube_parameters.ndim != 2 or self.cube_parameters.shape[-1] != 21:
            raise ValueError("RSS_VNEXT_FC_WITNESS_FC_PARAMETERS")
        if self.sample_grid_xyz.ndim != 3 or self.signed_field_grid.shape != self.sample_grid_xyz.shape[:2]:
            raise ValueError("RSS_VNEXT_FC_WITNESS_FIELD_DOMAIN")
        if not all(bool(torch.isfinite(t).all()) for t in (
            self.xyz, self.local_features, self.presentation_role_logits,
            self.regularizer, self.signed_field_grid, self.cube_parameters,
        )):
            raise ValueError("RSS_VNEXT_FC_WITNESS_NONFINITE")
        if self.sparse_product_resolution is None:
            if any(x is not None for x in (
                self.sparse_global_vertex_ids, self.sparse_global_cube_ids,
                self.sparse_sign_sha256,
            )):
                raise ValueError("RSS_VNEXT_FC_UNQUALIFIED_SPARSE_METADATA")
        else:
            from .sparse_layer_sign_scan_v1 import qualify_sparse_resolution_v1
            resolution = qualify_sparse_resolution_v1(self.sparse_product_resolution)
            vertex_ids = self.sparse_global_vertex_ids
            cube_ids = self.sparse_global_cube_ids
            if (
                not isinstance(vertex_ids, Tensor)
                or not isinstance(cube_ids, Tensor)
                or vertex_ids.ndim != 1 or cube_ids.ndim != 1
                or vertex_ids.dtype != torch.long
                or cube_ids.dtype != torch.long
                or vertex_ids.device != self.xyz.device
                or cube_ids.device != self.xyz.device
                or len(vertex_ids) != self.sample_grid_xyz.shape[1]
                or len(cube_ids) != self.cube_parameters.shape[0]
                or not len(vertex_ids) or not len(cube_ids)
                or bool((vertex_ids[1:] <= vertex_ids[:-1]).any())
                or bool((cube_ids[1:] <= cube_ids[:-1]).any())
                or int(vertex_ids.min()) < 0
                or int(vertex_ids.max()) >= (
                    (resolution[0]+1)*(resolution[1]+1)*(resolution[2]+1)
                )
                or int(cube_ids.min()) < 0
                or int(cube_ids.max()) >= (
                    resolution[0]*resolution[1]*resolution[2]
                )
                or not isinstance(self.sparse_sign_sha256,str)
                or len(self.sparse_sign_sha256) != 64
                or any(ch not in "0123456789abcdef"
                       for ch in self.sparse_sign_sha256)
            ):
                raise ValueError("RSS_VNEXT_FC_SPARSE_GLOBAL_ADDRESS_DRIFT")
        if self.evidence_authority != "UNQUALIFIED_FLEXICUBES_SURFACE_WITNESS":
            raise ValueError("RSS_VNEXT_FC_WITNESS_AUTHORITY_ESCALATION")


class RSSvNextFlexiCubesEvidenceBridge(nn.Module):
    """Dense-field differentiable extractor with explicit policy and resource gates.

    Works with PinnedFlexiCubesV1 (verified external operator); the operator
    is injected, never silently downloaded or replaced by marching cubes.
    """

    def __init__(
        self,
        iris: IRISVNextSceneCoreV1,
        *,
        resolution: int = 16,
        max_cubes: int = 32768,
        max_output_vertices: int = 131072,
        inference_resolution: tuple[int, int, int] | None = None,
        inference_max_cubes: int = 1500000,
        refinement_resolution: tuple[int,int,int] | None = None,
        inference_max_output_vertices: int = 1000000,
        field_query_chunk: int = 16384,
        cube_query_chunk: int = 2048,
        surface_query_chunk: int = 16384,
        maximum_extraction_delta: float = .03,
    ) -> None:
        super().__init__()
        if not 2 <= resolution <= 64 or max_cubes < 1 or max_output_vertices < 4:
            raise ValueError("RSS_VNEXT_FC_RESOURCE_CONFIG_INVALID")
        if resolution ** 3 > max_cubes:
            raise ValueError("RSS_VNEXT_FC_CUBE_BUDGET_EXCEEDED")
        from .sparse_layer_sign_scan_v1 import qualify_sparse_resolution_v1
        if inference_resolution is not None:
            qualify_sparse_resolution_v1(inference_resolution)
        if refinement_resolution is None and inference_resolution is not None:
            if max(inference_resolution)<=256 and inference_resolution[0]*inference_resolution[1]*inference_resolution[2]<=inference_max_cubes:
                refinement_resolution=inference_resolution
        if refinement_resolution is not None and (
            type(refinement_resolution) is not tuple or len(refinement_resolution)!=3
            or any(type(v) is not int or not 2<=v<=256 for v in refinement_resolution)
            or refinement_resolution[0]*refinement_resolution[1]*refinement_resolution[2]>inference_max_cubes
        ):
            raise ValueError("RSS_VNEXT_FC_REFINEMENT_RESOLUTION_BUDGET")
        if (
            not 0 < inference_max_cubes <= 1500000
            or not 4 <= inference_max_output_vertices <= 2000000
            or any(type(x) is not int or not 1 <= x <= 131072 for x in (
                field_query_chunk, cube_query_chunk, surface_query_chunk,
            ))
        ):
            raise ValueError("RSS_VNEXT_FC_INFERENCE_RESOURCE_BUDGET")
        self.iris = iris  # same instance shared by all neural experts
        self.resolution = resolution
        self.max_cubes = max_cubes
        self.max_output_vertices = max_output_vertices
        self.inference_resolution = inference_resolution
        self.refinement_resolution = refinement_resolution
        self.inference_max_cubes = inference_max_cubes
        self.inference_max_output_vertices = inference_max_output_vertices
        self.field_query_chunk = field_query_chunk
        self.cube_query_chunk = cube_query_chunk
        self.surface_query_chunk = surface_query_chunk
        import math
        if (type(maximum_extraction_delta) not in (float,int) or not math.isfinite(maximum_extraction_delta)
            or not 0<float(maximum_extraction_delta)<=.25):
            raise ValueError("RSS_VNEXT_FC_LATTICE_DELTA_CAP")
        self.maximum_extraction_delta=float(maximum_extraction_delta)

    @torch.no_grad()
    def _forward_sparse_product_v1(
        self, scene_triplanes: Tensor, *, extractor, role_head: nn.Module,
        schema: RSSvNextSemanticRoleSchema,
        layer: RSSvNextSemanticLayerSpec,
        field_policy: str, resolution: tuple[int,int,int],
        signed_field_from_h=None,
    ) -> RSSvNextFlexiCubesSurfaceEvidence:
        """Exhaustive sparse inference using SAME IRIS H(x) and pinned FC.

        The complete fine sign lattice lives as CPU bool, not a dense GPU
        cube table or a 25-million-point autograd tape. All active corners
        are re-queried and compared against the exhaustive certificate.
        Large configured inference lattices require this path; no dense fallback.
        """
        from hashlib import sha256
        from models.iris.vnext.flexicubes_v1 import PinnedFlexiCubesV1
        from models.rss_vnext.experts.iris.vnext.flexicubes_sparse_v1 import (
            PinnedSparseFlexiCubesV1, exhaustive_surface_cube_ids_v1,
            compact_active_grid_v1,
        )
        from .sparse_layer_sign_scan_v1 import (
            qualify_sparse_resolution_v1, scan_exhaustive_signed_grid_v1,
            global_grid_xyz_v1,
        )
        if (
            self.training or torch.is_grad_enabled()
            or not isinstance(extractor,PinnedFlexiCubesV1)
            or extractor.device != scene_triplanes.device
            or field_policy != "SIGNED_HYPOTHESIS_ONLY"
        ):
            raise ValueError("RSS_VNEXT_FC_SPARSE_INFERENCE_ONLY_PINNED")
        resolution = qualify_sparse_resolution_v1(resolution)
        isolated_idx=reference_isolated_role_index_v1(schema,layer)
        if signed_field_from_h is not None and isolated_idx is not None:
            raise ValueError("RSS_VNEXT_REFERENCE_HALO_COMPONENT_FIELD_UNQUALIFIED")
        def signed_query(xyz: Tensor):
            out = self.iris.query(scene_triplanes, xyz)
            if signed_field_from_h is not None:
                field=signed_field_from_h(out["H"])
                if field.shape!=xyz.shape[:2] or not bool(torch.isfinite(field).all()):
                    raise ValueError("RSS_VNEXT_FC_COMPONENT_SIGNED_FIELD_SHAPE")
                boundary=(xyz.abs()>=1.-1.e-5).any(-1)
                if bool((field[boundary]<=0).any()):
                    raise ValueError("RSS_VNEXT_COMPONENT_CLOSED_GRID_BOUNDARY_ABSTAIN")
                return field
            logits=role_head(out["H"])
            clipped=semantic_equivalent_signed_field(
                out["field"], logits,
                schema=schema, layer=layer, qualified_signed_domain=True,
            )
            if isolated_idx is None:
                return clipped
            return clipped,out["field"],logits.argmax(-1)==isolated_idx
        scanned = scan_exhaustive_signed_grid_v1(
            signed_query, resolution=resolution,
            device=scene_triplanes.device,scene_dtype=scene_triplanes.dtype,
            query_chunk=self.field_query_chunk,
            reference_isolated_role=isolated_idx is not None,
        )
        negative_grid,halo_grid=(scanned,None) if isolated_idx is None else scanned
        global_cube_ids=exhaustive_surface_cube_ids_v1(
            negative_grid,resolution=resolution,
        ).to(scene_triplanes.device)
        if global_cube_ids.numel() > 2_000_000:
            raise ValueError("RSS_VNEXT_FC_SPARSE_ACTIVE_CUBE_BUDGET")
        global_vertex_ids,cubes,grid=compact_active_grid_v1(
            global_cube_ids,resolution,
        )
        if grid.device != scene_triplanes.device:
            raise ValueError("RSS_VNEXT_FC_SPARSE_DEVICE_DRIFT")
        # Re-query the *same* carrier on compact surface-adjacent points.
        # Merely counting coarse voxels as complete fine-grid coverage is
        # forbidden; the pinned adapter checks all re-queried signs.
        fields,deltas=[],[]
        for first in range(0,len(grid),self.field_query_chunk):
            xyz=global_grid_xyz_v1(
                global_vertex_ids[first:first+self.field_query_chunk],
                resolution=resolution,dtype=scene_triplanes.dtype,
            )[None]
            observations=self.iris.query(scene_triplanes,xyz)
            field=(semantic_equivalent_signed_field(
                observations["field"],role_head(observations["H"]),
                schema=schema,layer=layer,qualified_signed_domain=True,
            ) if signed_field_from_h is None else signed_field_from_h(observations["H"]))
            if halo_grid is not None:
                ids=global_vertex_ids[first:first+self.field_query_chunk].cpu()
                halo=halo_grid.reshape(-1)[ids].to(field.device)
                field=torch.where(halo[None],observations["field"],field)
            fields.append(field[0].float())
            deltas.append(observations["extraction_delta"][0].float())
        field=torch.cat(fields)
        delta=torch.cat(deltas)
        deformed_grid=deform_extraction_lattice_v1(grid,delta,resolution=resolution,
            maximum_extraction_delta=self.maximum_extraction_delta)

        # Existing IRIS 21-parameter cube head, NEVER detached or replaced
        # by an untrained sparse topology network.
        raw_parts=[]
        for first in range(0,len(cubes),self.cube_query_chunk):
            selected=cubes[first:first+self.cube_query_chunk]
            corner_xyz=grid[selected.reshape(-1)].to(
                dtype=scene_triplanes.dtype,
            )[None]
            h=self.iris.query(scene_triplanes,corner_xyz)["H"]
            params=self.iris.cube_extraction(
                h.reshape(1,len(selected),8,-1),
            )
            if params.shape != (1,len(selected),21):
                raise ValueError("RSS_VNEXT_FC_SPARSE_CUBE_HEAD_WIDTH")
            raw_parts.append(params[0].float())
        raw=torch.cat(raw_parts)
        xyz,faces,regularizer=PinnedSparseFlexiCubesV1(
            extractor,
        ).extract(
            vertices_iris=deformed_grid,field=field,
            cubes=cubes,raw_parameters=raw,
            global_cube_ids=global_cube_ids,
            global_vertex_ids=global_vertex_ids,
            exhaustive_negative_grid=negative_grid,
            resolution=resolution,training=False,
        )
        if len(xyz)>self.inference_max_output_vertices:
            raise ValueError("RSS_VNEXT_FC_SPARSE_OUTPUT_VERTEX_BUDGET")
        local_chunks=[]
        for first in range(0,len(xyz),self.surface_query_chunk):
            part=self.iris.query(
                scene_triplanes,xyz[None,first:first+self.surface_query_chunk],
            )["H"]
            local_chunks.append(part)
        local=torch.cat(local_chunks,dim=1)
        sign_hash=sha256(
            negative_grid.contiguous().numpy().tobytes(),
        ).hexdigest()
        result=RSSvNextFlexiCubesSurfaceEvidence(
            xyz=xyz[None],faces=faces,local_features=local,
            presentation_role_logits=role_head(local),
            regularizer=regularizer,sample_grid_xyz=grid[None],
            signed_field_grid=field[None],cube_parameters=raw,
            source_policy=field_policy,layer_name=layer.name,
            sparse_product_resolution=resolution,
            sparse_global_vertex_ids=global_vertex_ids,
            sparse_global_cube_ids=global_cube_ids,
            sparse_sign_sha256=sign_hash,
        )
        result.validate(
            carrier_dim=local.shape[-1],role_count=schema.count,
        )
        return result

    def forward(
        self,
        scene_triplanes: Tensor,
        *,
        extractor,
        role_head: nn.Module,
        schema: RSSvNextSemanticRoleSchema,
        layer: RSSvNextSemanticLayerSpec,
        field_policy: str,
        high_resolution_training: bool = False,
        sparse_product_resolution: tuple[int,int,int] | None = None,
        signed_field_from_h=None,
    ) -> RSSvNextFlexiCubesSurfaceEvidence:
        """Surface evidence from existing Z/H, with no teacher geometry inputs.

        field_policy:
          SIGNED_HYPOTHESIS_ONLY: conditional candidate, not source proof
          SIGNED_HYPOTHESIS_ONLY is the *only* supported output authority.
          Source admission is enforced by the trainer/Compiler independently.
        Other policies (OPEN/UDF/MODULAR) are rejected rather than fabricated.
        """
        if field_policy != "SIGNED_HYPOTHESIS_ONLY":
            raise ValueError("RSS_VNEXT_FC_SIGNED_DOMAIN_NOT_PERMITTED")
        schema.validate()
        layer.validate(schema)
        if scene_triplanes.ndim != 5 or scene_triplanes.shape[0] != 1:
            raise ValueError("RSS_VNEXT_FC_ONE_SHARED_SCENE_REQUIRED")
        if not torch.is_floating_point(scene_triplanes) or not bool(torch.isfinite(scene_triplanes).all()):
            raise ValueError("RSS_VNEXT_FC_SHARED_SCENE_INVALID")
        if not hasattr(extractor, "construct_iris_grid") or not hasattr(extractor, "extract"):
            raise ValueError("RSS_VNEXT_FC_PINNED_ADAPTER_INTERFACE_REQUIRED")
        if signed_field_from_h is not None and not callable(signed_field_from_h):
            raise ValueError("RSS_VNEXT_FC_COMPONENT_SIGNED_QUERY")
        if type(high_resolution_training) is not bool:
            raise ValueError("RSS_VNEXT_FC_HIGHRES_TRAIN_PROFILE_TYPE")
        # Configured fine grid is authoritative; no silent downsampling.
        if not self.training and self.inference_resolution is not None:
            nx,ny,nz=self.inference_resolution
            if max(nx,ny,nz)>256 or nx*ny*nz>self.inference_max_cubes:
                if sparse_product_resolution is not None and sparse_product_resolution!=self.inference_resolution:
                    raise ValueError("RSS_VNEXT_FC_FINE_RESOLUTION_OVERRIDE_DRIFT")
                sparse_product_resolution=self.inference_resolution
        if sparse_product_resolution is not None:
            if high_resolution_training:
                raise ValueError("RSS_VNEXT_FC_SPARSE_TRAIN_NOT_QUALIFIED")
            return self._forward_sparse_product_v1(
                scene_triplanes,extractor=extractor,role_head=role_head,
                schema=schema,layer=layer,field_policy=field_policy,
                resolution=sparse_product_resolution,
                signed_field_from_h=signed_field_from_h,
            )
        if high_resolution_training and (
            not self.training or self.refinement_resolution is None
        ):
            raise ValueError("RSS_VNEXT_FC_HIGHRES_TRAIN_PROFILE_INVALID")
        resolution=(self.refinement_resolution if high_resolution_training else
                    self.inference_resolution if not self.training and self.inference_resolution is not None
                    else self.resolution)
        product_highres = isinstance(resolution, tuple)
        cube_budget = self.inference_max_cubes if product_highres else self.max_cubes
        vertex_budget = (
            self.inference_max_output_vertices if product_highres
            else self.max_output_vertices
        )
        grid, cubes = extractor.construct_iris_grid(resolution)
        if grid.ndim != 2 or grid.shape[1] != 3 or cubes.ndim != 2 or cubes.shape[1] != 8:
            raise ValueError("RSS_VNEXT_FC_GRID_CONTRACT")
        if grid.device != scene_triplanes.device or cubes.device != scene_triplanes.device:
            raise ValueError("RSS_VNEXT_FC_DEVICE_DRIFT")
        if cubes.dtype != torch.long or cubes.numel() == 0 or cubes.shape[0] > cube_budget:
            raise ValueError("RSS_VNEXT_FC_CUBE_DOMAIN_INVALID")
        if int(cubes.min()) < 0 or int(cubes.max()) >= len(grid):
            raise ValueError("RSS_VNEXT_FC_GRID_CORNER_RANGE")

        grid_xyz = grid[None].to(dtype=scene_triplanes.dtype)
        h = None
        if product_highres:
            # Product-only: query the exact same learned H(x) in bounded slabs.
            # Never create a 1.5M x 384 local-feature tensor in memory.
            field_chunks, role_chunks, delta_chunks = [], [], []
            def field_and_semantic(points: Tensor):
                out = self.iris.query(scene_triplanes, points)
                value=(out["field"] if signed_field_from_h is None
                       else signed_field_from_h(out["H"]))
                return value, role_head(out["H"]), out["extraction_delta"]

            for first in range(0, len(grid), self.field_query_chunk):
                point_chunk = grid_xyz[:, first:first + self.field_query_chunk]
                if high_resolution_training and torch.is_grad_enabled():
                    f, roles, delta = checkpoint(
                        field_and_semantic, point_chunk, use_reentrant=False,
                    )
                else:
                    f, roles, delta = field_and_semantic(point_chunk)
                field_chunks.append(f)
                role_chunks.append(roles)
                delta_chunks.append(delta)
            field = torch.cat(field_chunks, dim=1)
            role_logits = torch.cat(role_chunks, dim=1)
            grid_delta = torch.cat(delta_chunks, dim=1)[0]
        else:
            observations = self.iris.query(scene_triplanes, grid_xyz)
            h = observations["H"]
            field = (observations["field"] if signed_field_from_h is None
                     else signed_field_from_h(h))
            role_logits = role_head(h)
            grid_delta = observations["extraction_delta"][0]
        if role_logits.shape != (1, grid.shape[0], schema.count):
            raise ValueError("RSS_VNEXT_FC_ROLE_HEAD_WIDTH")
        field_layer = (semantic_equivalent_signed_field(
            field, role_logits, schema=schema, layer=layer,
            # Allow hypothesis computation, never SOURCE qualification by fiat:
            qualified_signed_domain=True,
        ) if signed_field_from_h is None else field)
        isolated_idx=reference_isolated_role_index_v1(schema,layer)
        if isolated_idx is not None:
            if signed_field_from_h is not None:
                raise ValueError("RSS_VNEXT_REFERENCE_HALO_COMPONENT_FIELD_UNQUALIFIED")
            shape=signed_grid_shape_v1(grid_xyz)
            cells=resolution if isinstance(resolution,tuple) else (resolution,)*3
            if shape!=tuple(n+1 for n in cells):
                raise ValueError("RSS_VNEXT_REFERENCE_HALO_GRID_RESOLUTION_DRIFT")
            halo=reference_six_neighbor_halo_v1(
                (role_logits.argmax(-1)==isolated_idx).reshape(1,*shape))
            field_layer=torch.where(halo.reshape_as(field),field,field_layer)
        if field_layer.shape!=grid_xyz.shape[:2]:
            raise ValueError("RSS_VNEXT_FC_COMPONENT_SIGNED_FIELD_SHAPE")
        if not bool(torch.isfinite(field_layer).all()):
            raise ValueError("RSS_VNEXT_FC_SIGNED_FIELD_NONFINITE")
        # Do NOT force SDF signs or silently draw an arbitrary zero level.
        if not bool((field_layer < 0).any()) or not bool((field_layer > 0).any()):
            raise ValueError("RSS_VNEXT_FC_NO_SIGN_CHANGE_ABSTAIN")

        # Preserve learned deformed voxel positions; coordinate magnitude is
        # bounded by the scene core's extraction_delta head.
        if grid_delta.shape != grid.shape:
            raise ValueError("RSS_VNEXT_FC_GRID_DEFORMATION_SHAPE")
        deformed_grid=deform_extraction_lattice_v1(grid,grid_delta,resolution=resolution,
            maximum_extraction_delta=self.maximum_extraction_delta)

        # Cube-extraction parameters arise from 8 *original* corner features,
        # using the existing 21-way head; no source mesh/skin teacher enters.
        if product_highres:
            # FlexiCubes indexes per-cube parameters only for sign-changing
            # cells. Avoid predicting 21 parameters for every empty voxel.
            inside = field_layer[0] < 0
            cube_inside = inside[cubes]
            active = cube_inside.any(dim=-1) & ~cube_inside.all(dim=-1)
            active_ids = active.nonzero(as_tuple=False).flatten()
            if not active_ids.numel():
                raise ValueError("RSS_VNEXT_FC_NO_SIGN_CHANGE_ABSTAIN")
            raw = deformed_grid.new_zeros((cubes.shape[0], 21))
            for start in range(0, active_ids.numel(), self.cube_query_chunk):
                ids = active_ids[start:start + self.cube_query_chunk]
                corner_points = grid_xyz[:, cubes[ids].reshape(-1)]
                # Snapshot the active-cube count: checkpoint executes
                # this closure again during backward after the loop advances.
                cube_count = int(ids.numel())

                def cube_head(points: Tensor, *, count=cube_count):
                    corner_h = self.iris.query(
                        scene_triplanes, points,
                    )["H"].reshape(1, count, 8, -1)
                    return self.iris.cube_extraction(corner_h)[0]

                if high_resolution_training and torch.is_grad_enabled():
                    predicted = checkpoint(
                        cube_head, corner_points, use_reentrant=False,
                    )
                else:
                    predicted = cube_head(corner_points)
                raw[ids] = predicted
            raw_for_operator = raw
        else:
            corners = h[:, cubes]  # [1,C,8,H]
            raw = self.iris.cube_extraction(corners)
            raw_for_operator = raw[0]
        if raw_for_operator.shape != (cubes.shape[0], 21):
            raise ValueError("RSS_VNEXT_FC_CUBE_HEAD_WIDTH")
        extracted_xyz, faces, regularizer = extractor.extract(
            vertices_iris=deformed_grid,
            field=field_layer[0],
            cubes=cubes,
            raw_parameters=raw_for_operator,
            resolution=resolution,
            training=bool(self.training),
        )
        if extracted_xyz.ndim != 2 or extracted_xyz.shape[-1] != 3 or len(extracted_xyz) > vertex_budget:
            raise ValueError("RSS_VNEXT_FC_OUTPUT_VERTEX_BUDGET")
        if faces.ndim != 2 or faces.shape[-1] != 3 or not faces.numel():
            raise ValueError("RSS_VNEXT_FC_EMPTY_SURFACE")
        # Sample H at the differentiably extracted surface. TESSA consumes
        # these tokens but never treats their face indices as its own output.
        if product_highres:
            local_chunks = []
            for start in range(0, len(extracted_xyz), self.surface_query_chunk):
                points = extracted_xyz[None, start:start + self.surface_query_chunk]
                if high_resolution_training and torch.is_grad_enabled():
                    part = checkpoint(
                        lambda xyz: self.iris.query(scene_triplanes, xyz)["H"],
                        points, use_reentrant=False,
                    )
                else:
                    part = self.iris.query(scene_triplanes, points)["H"]
                local_chunks.append(part)
            local = torch.cat(local_chunks, dim=1)
        else:
            local = self.iris.query(scene_triplanes, extracted_xyz[None])["H"]
        result = RSSvNextFlexiCubesSurfaceEvidence(
            xyz=extracted_xyz[None],
            faces=faces,
            local_features=local,
            presentation_role_logits=role_head(local),
            regularizer=regularizer,
            sample_grid_xyz=grid_xyz,
            signed_field_grid=field_layer,
            cube_parameters=raw_for_operator,
            source_policy=field_policy,
            layer_name=layer.name,
        )
        result.validate(
            carrier_dim=local.shape[-1],
            role_count=schema.count,
        )
        return result


__all__ = [
    "RSSvNextFlexiCubesSurfaceEvidence",
    "RSSvNextFlexiCubesEvidenceBridge",
]
