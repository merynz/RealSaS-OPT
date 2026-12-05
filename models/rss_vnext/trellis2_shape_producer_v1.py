from __future__ import annotations

"""Shape-only orchestration of the actual upstream TRELLIS.2 pipeline.

Upstream source MIT: microsoft/TRELLIS.2 at PINNED_REVISION. This adapter
calls the pretrained sampler/decoder methods, not an imitation, and never
calls decode_latent/run (which fill holes). An independently admitted worker
must load the pinned models and qualify the input canonical view and frame.
The returned evidence is NOT such an admission receipt.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import inspect

import torch
from torch import Tensor
import numpy as np
from PIL import Image

from .material_record_condition_v1 import MaterialShapeProposalV1, tensor_pin_v1, _pin

PINNED_REVISION = '75fbf0183001ed9876c8dbb35de6b68552ee08bd'
POLICY = 'TRELLIS2_PREDICTED_CANONICAL_VIEW_RAW_SHAPE_DECODE_V1'


@dataclass(frozen=True)
class TrellisShapeRequestV1:
    checkpoint_manifest_sha256: str  # independently verified by worker, not by this adapter
    canonical_generator_sha256: str
    mesh_to_a: Tensor  # explicit independently established frame, no default
    pipeline_type: str
    seed: int
    max_sparse_rows: int
    max_vertices: int
    max_faces: int


@dataclass(frozen=True)
class TrellisShapeEvidenceV1:
    proposal: MaterialShapeProposalV1
    execution_fields: dict


def _image(x: Tensor) -> Image.Image:
    if (x.ndim != 4 or x.shape[:2] != (1, 4) or min(x.shape[2:]) < 2
            or not x.is_floating_point() or x.requires_grad
            or not bool(torch.isfinite(x).all()) or bool(((x < 0) | (x > 1)).any())):
        raise ValueError('TRELLIS2_RGBA_DOMAIN')
    y = (x.detach().cpu().float()[0].permute(1, 2, 0)*255).round().to(torch.uint8).numpy()
    return Image.fromarray(y, 'RGBA')


def _json_pin(fields):
    return sha256(json.dumps(fields,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _check_request(r):
    if (type(r) is not TrellisShapeRequestV1 or not _pin(r.checkpoint_manifest_sha256)
            or not _pin(r.canonical_generator_sha256)
            or r.pipeline_type not in ('512','1024','1024_cascade','1536_cascade')
            or type(r.seed) is not int or not 0 <= r.seed < 2**32
            or any(type(v) is not int or v < 1 for v in (r.max_sparse_rows,r.max_vertices,r.max_faces))):
        raise ValueError('TRELLIS2_SHAPE_REQUEST_DOMAIN')
    m=r.mesh_to_a
    if (not isinstance(m,Tensor) or m.shape!=(4,4) or not m.is_floating_point()
            or m.requires_grad or not bool(torch.isfinite(m).all())
            or not torch.equal(m[3],m.new_tensor([0,0,0,1]))
            or not bool(torch.linalg.det(m[:3,:3].double())>0)):
        raise ValueError('TRELLIS2_SHAPE_FRAME_DOMAIN')


def _verify_checkout(pipeline, source_root):
    # Do not claim an arbitrary object or a locally modified checkout is the
    # pinned upstream implementation. This is a source check, not a sandbox
    # or a loaded weight verification mechanism.
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    root=Path(source_root).resolve(strict=True)
    expected=root/'trellis2/pipelines/trellis2_image_to_3d.py'
    if type(pipeline) is not Trellis2ImageTo3DPipeline or Path(inspect.getfile(type(pipeline))).resolve()!=expected.resolve(strict=True):
        raise ValueError('TRELLIS2_PIPELINE_IDENTITY')
    def git(*args):
        return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()
    if git('rev-parse','HEAD')!=PINNED_REVISION or git('status','--porcelain','--untracked-files=no'):
        raise ValueError('TRELLIS2_SOURCE_REVISION_DRIFT')


@torch.no_grad()
def produce_trellis2_shape_v1(pipeline, *, source_root, original_rgba: Tensor,
        predicted_canonical_rgba: Tensor, request: TrellisShapeRequestV1,
        output_device='cpu') -> TrellisShapeEvidenceV1:
    """Actual upstream invocation on a *predicted* canonical input view.

    Original RGBA binds identity but is not substituted for canonical input.
    A dedicated worker must verify all loaded weight/dependency bytes and
    independently bind the canonical image to its producing checkpoint.
    Callers cannot use this function to mint upstream_execution_qualified.
    """
    _verify_checkout(pipeline,source_root)
    return _execute_shape(pipeline,original_rgba,predicted_canonical_rgba,request,output_device)


@torch.no_grad()
def _execute_shape(pipeline, original_rgba, canonical_rgba, r, output_device='cpu'):
    _check_request(r)
    _image(original_rgba)  # validate source; actual sampler sees canonical input
    image=_image(canonical_rgba)
    model_keys={'sparse_structure_flow_model','sparse_structure_decoder','shape_slat_decoder'}
    if r.pipeline_type!='1024': model_keys.add('shape_slat_flow_model_512')
    if r.pipeline_type!='512': model_keys.add('shape_slat_flow_model_1024')
    if not model_keys.issubset(pipeline.models) or any(pipeline.models[k].training for k in model_keys):
        raise ValueError('TRELLIS2_SHAPE_EVAL_MODE_REQUIRED')
    processed=pipeline.preprocess_image(image)
    if not isinstance(processed,Image.Image) or processed.mode!='RGB':
        raise ValueError('TRELLIS2_PREPROCESS_OUTPUT_DOMAIN')
    prep=dict(policy=POLICY,canonical_input_authority='PREDICTED_ONLY',
        canonical_generator_sha256=r.canonical_generator_sha256,
        canonical_rgba_sha256=tensor_pin_v1(canonical_rgba),
        quantized_rgba_sha256=sha256(image.tobytes()).hexdigest(),
        processed_rgb_sha256=sha256(processed.tobytes()).hexdigest(),
        processed_rgb_size=list(processed.size),input_rgba_size=list(image.size),
        pipeline_type=r.pipeline_type,seed=r.seed,max_sparse_rows=r.max_sparse_rows,
        max_vertices=r.max_vertices,max_faces=r.max_faces)
    # Upstream uses global torch RNG. Restore CPU and visible CUDA states on
    # exit; this does not make the mutable pipeline thread safe.
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.manual_seed(r.seed)
        cond512=pipeline.get_cond([processed],512)
        cond1024=pipeline.get_cond([processed],1024) if r.pipeline_type!='512' else None
        coords=pipeline.sample_sparse_structure(cond512,64 if r.pipeline_type=='1024' else 32,num_samples=1)
        if not 0<len(coords)<=r.max_sparse_rows:
            raise ValueError('TRELLIS2_INITIAL_SPARSE_BUDGET_HOLD')
        if r.pipeline_type in ('512','1024'):
            res=int(r.pipeline_type)
            slat=pipeline.sample_shape_slat(cond512 if res==512 else cond1024,
                pipeline.models[f'shape_slat_flow_model_{res}'],coords)
        else:
            slat,res=pipeline.sample_shape_slat_cascade(cond512,cond1024,
                pipeline.models['shape_slat_flow_model_512'],pipeline.models['shape_slat_flow_model_1024'],
                512,1024 if r.pipeline_type=='1024_cascade' else 1536,coords,max_num_tokens=r.max_sparse_rows)
        if (type(res) is not int or res<512 or res>1536 or res%16
                or slat.coords.ndim!=2 or slat.coords.shape[1]!=4
                or slat.coords.dtype not in (torch.int32,torch.int64)
                or not 0<len(slat.coords)<=r.max_sparse_rows
                or bool((slat.coords[:,0]!=0).any())):
            raise ValueError('TRELLIS2_SHAPE_LATENT_DOMAIN_OR_BUDGET_HOLD')
        # Upstream decoder uses predicted intersection logits and quad lerp in
        # eval; no GT intersections, texture decoding, fill_holes or remesh.
        meshes,_=pipeline.decode_shape_slat(slat,res)
    if len(meshes)!=1:
        raise ValueError('TRELLIS2_SHAPE_BATCH_DOMAIN')
    mesh=meshes[0]
    if (not 0<len(mesh.vertices)<=r.max_vertices or not 0<len(mesh.faces)<=r.max_faces
            or mesh.faces.dtype not in (torch.int32,torch.int64)):
        raise ValueError('TRELLIS2_SHAPE_MESH_BUDGET_OR_DOMAIN_HOLD')
    def snapshot(t): return t.detach().to(output_device).clone().contiguous()
    # Sparse latent stride 16 from upstream cascade. Cell center convention
    # is a declared sampling assumption, not measured receptive-field parity.
    grid_res=res//16
    grid_to_mesh=torch.eye(4,dtype=torch.float64,device=output_device)
    grid_to_mesh[:3,:3]/=grid_res
    grid_to_mesh[:3,3]=-.5+.5/grid_res
    frame=snapshot(r.mesh_to_a).double()
    prep.update(actual_mesh_resolution=res,actual_latent_resolution=grid_res,
        grid_address_policy='STRIDE16_CELL_CENTER_IN_UPSTREAM_AABB_TRIAL')
    p=MaterialShapeProposalV1(tensor_pin_v1(original_rgba),PINNED_REVISION,r.checkpoint_manifest_sha256,
        _json_pin(prep),grid_res,snapshot(slat.coords[:,1:]).long(),snapshot(slat.feats),
        snapshot(mesh.vertices),snapshot(mesh.faces).long(),frame@grid_to_mesh,frame)
    p.validate()
    return TrellisShapeEvidenceV1(p,dict(**prep,proposal_binding=p.binding_fields(),
        authority='PREDICTED_SHAPE_EVIDENCE_REQUIRES_INDEPENDENT_ADMISSION',
        upstream_execution_qualified=False))
