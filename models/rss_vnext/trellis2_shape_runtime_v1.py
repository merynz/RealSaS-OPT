from __future__ import annotations

"""Local pinned shape runtime. External admission owns official weight/license provenance."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import subprocess

import torch

from .trellis2_shape_producer_v1 import PINNED_REVISION, TrellisShapeRequestV1, produce_trellis2_shape_v1
from .material_record_condition_v1 import _pin

SCHEMA = 'RSSvNext.Trellis2LocalShapeSnapshot.v1'
CLASSES = dict(sparse_structure_decoder='SparseStructureDecoder',
    sparse_structure_flow_model='SparseStructureFlowModel', shape_slat_decoder='FlexiDualGridVaeDecoder',
    shape_slat_flow_model_512='SLatFlowModel', shape_slat_flow_model_1024='SLatFlowModel')


def _profile_components(profile):
    """Explicit shape-only loading scope; default preserves the old ABI."""
    if type(profile) is not str or profile not in ('ALL', '512'):
        raise ValueError('TRELLIS2_SNAPSHOT_PROFILE_DOMAIN')
    return set(CLASSES) if profile == 'ALL' else set(CLASSES)-{'shape_slat_flow_model_1024'}


def _digest(path):
    h=sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def _local(root,name):
    if (type(name) is not str or not name or Path(name).is_absolute()
            or Path(name).as_posix()!=name or '..' in Path(name).parts):
        raise ValueError('TRELLIS2_SNAPSHOT_PATH_DOMAIN')
    p=root/name
    if p.resolve()!=p or not p.is_file():
        raise ValueError('TRELLIS2_SNAPSHOT_FILE_REQUIRED')
    return p


def verify_shape_snapshot_v1(root,manifest_path,*,expected_sha256,profile='ALL'):
    """Verify complete staged tree; explicit 512 scope may omit the 1024 component."""
    required=_profile_components(profile)
    root=Path(root).resolve(strict=True)
    raw=Path(manifest_path).read_bytes()
    if not _pin(expected_sha256) or sha256(raw).hexdigest()!=expected_sha256:
        raise ValueError('TRELLIS2_SNAPSHOT_MANIFEST_DRIFT')
    m=json.loads(raw)
    if (type(m) is not dict or set(m)!={'schema','upstream_revision','pipeline','files','components','vision'}
            or m['schema']!=SCHEMA or m['upstream_revision']!=PINNED_REVISION
            or type(m['files']) is not dict or type(m['components']) is not dict
            or set(m['components']) not in (required,set(CLASSES))):
        raise ValueError('TRELLIS2_SNAPSHOT_SCHEMA')
    files=m['files']
    actual=set()
    for p in root.rglob('*'):
        if p.is_symlink(): raise ValueError('TRELLIS2_SNAPSHOT_SYMLINK')
        if p.is_file(): actual.add(p.relative_to(root).as_posix())
    if actual!=set(files): raise ValueError('TRELLIS2_SNAPSHOT_FILE_SET_DRIFT')
    for name,d in files.items():
        if not _pin(d) or _digest(_local(root,name))!=d:
            raise ValueError('TRELLIS2_SNAPSHOT_FILE_DIGEST_DRIFT:'+name)
    if m['pipeline'] not in files: raise ValueError('TRELLIS2_SNAPSHOT_PIPELINE_REQUIRED')
    cfg=json.loads(_local(root,m['pipeline']).read_bytes())
    if cfg.get('name')!='Trellis2ImageTo3DPipeline': raise ValueError('TRELLIS2_PIPELINE_CONFIG')
    args=cfg['args']
    for k,c in m['components'].items():
        if (type(c) is not dict or set(c)!={'source','config','weights'}
                or c['source']!=args['models'].get(k) or c['config'] not in files
                or c['weights'] not in files or not c['weights'].endswith('.safetensors')):
            raise ValueError('TRELLIS2_SNAPSHOT_COMPONENT_BINDING:'+k)
    v=m['vision']
    if (type(v) is not dict or set(v)!={'source','directory'}
            or args['image_cond_model']['name']!='DinoV3FeatureExtractor'
            or v['source']!=args['image_cond_model']['args']['model_name']
            or type(v['directory']) is not str or not v['directory']
            or v['directory']+'/config.json' not in files):
        raise ValueError('TRELLIS2_SNAPSHOT_VISION_BINDING')
    _local(root,v['directory']+'/config.json')
    return root,m,args


def _load_component(root,entry,expected_class,construct):
    from safetensors.torch import load_file
    config=json.loads(_local(root,entry['config']).read_bytes())
    if config.get('name')!=expected_class or type(config.get('args')) is not dict:
        raise ValueError('TRELLIS2_COMPONENT_CLASS_DRIFT')
    model=construct(expected_class,**config['args'])
    model.load_state_dict(load_file(str(_local(root,entry['weights'])),device='cpu'),strict=True)
    return model.eval().requires_grad_(False)


@dataclass(frozen=True)
class TrellisShapeRuntimeV1:
    pipeline: object
    source_root: Path
    manifest_sha256: str
    profile: str = 'ALL'

    def produce(self,*,original_rgba,predicted_canonical_rgba,request,output_device='cpu'):
        if type(request) is not TrellisShapeRequestV1 or request.checkpoint_manifest_sha256!=self.manifest_sha256:
            raise ValueError('TRELLIS2_RUNTIME_REQUEST_PIN_DRIFT')
        _profile_components(self.profile)
        if self.profile=='512' and request.pipeline_type!='512':
            raise ValueError('TRELLIS2_RUNTIME_PROFILE_MISMATCH')
        # Existing canonical alpha head must supply actual foreground support.
        # No unpinned remote segmentation model or invented opaque alpha.
        alpha=predicted_canonical_rgba[:,3]
        if not bool((alpha<254.5/255).any() and (alpha>.8).any()):
            raise ValueError('TRELLIS2_CANONICAL_ALPHA_HOLD')
        return produce_trellis2_shape_v1(self.pipeline,source_root=self.source_root,
            original_rgba=original_rgba,predicted_canonical_rgba=predicted_canonical_rgba,
            request=request,output_device=output_device)


def load_trellis2_shape_runtime_v1(*,source_root,snapshot_root,manifest_path,expected_sha256,device,profile='ALL'):
    """Explicit local load; no upstream fallback or texture/rembg model load.

    Requires a read-only staged snapshot and trusted manifest. Does not attest
    that caller-provided bytes are official, licensed or safely sandboxed.
    """
    required=_profile_components(profile)
    root,m,args=verify_shape_snapshot_v1(snapshot_root,manifest_path,expected_sha256=expected_sha256,profile=profile)
    src=Path(source_root).resolve(strict=True)
    def git(*a): return subprocess.check_output(['git','-C',str(src),*a],text=True).strip()
    if git('rev-parse','HEAD')!=PINNED_REVISION or git('status','--porcelain','--untracked-files=no'):
        raise ValueError('TRELLIS2_SOURCE_REVISION_DRIFT')
    from trellis2 import models
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    from trellis2.pipelines import samplers
    from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
    from .trellis2_shape_producer_v1 import _verify_checkout
    from transformers import DINOv3ViTModel
    from torchvision import transforms
    p=Trellis2ImageTo3DPipeline()
    _verify_checkout(p,src)
    p.models={k:_load_component(root,m['components'][k],name,lambda n,**kw:getattr(models,n)(**kw)) for k,name in CLASSES.items() if k in required}
    for name in ('sparse_structure_sampler','shape_slat_sampler'):
        spec=args[name]
        if spec['name']!='FlowEulerGuidanceIntervalSampler': raise ValueError('TRELLIS2_SAMPLER_ABI')
        setattr(p,name,getattr(samplers,spec['name'])(**spec['args']))
        setattr(p,name+'_params',spec['params'])
    p.shape_slat_normalization=args['shape_slat_normalization']
    # Reuse upstream wrapper methods and exact normalization; replace only
    # its constructor, which otherwise resolves remote pretrained weights.
    vision,info=DINOv3ViTModel.from_pretrained(str(root/m['vision']['directory']),
        local_files_only=True,use_safetensors=True,output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise ValueError('TRELLIS2_VISION_STATE_DRIFT')
    wrapper=DinoV3FeatureExtractor.__new__(DinoV3FeatureExtractor)
    wrapper.model_name=m['vision']['source'];wrapper.model=vision.eval().requires_grad_(False)
    wrapper.image_size=512
    wrapper.transform=transforms.Compose([transforms.Normalize(mean=[.485,.456,.406],std=[.229,.224,.225])])
    p.image_cond_model=wrapper;p.rembg_model=None;p.low_vram=True
    p.default_pipeline_type='512' if profile=='512' else args.get('default_pipeline_type','1024_cascade')
    p.to(torch.device(device))
    return TrellisShapeRuntimeV1(p,src,expected_sha256,profile)
