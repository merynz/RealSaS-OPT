from __future__ import annotations

"""Native reference image-to-triplane graph, independently of legacy IRIS tokens.

The released reference code is used from a verified local checkout. The
InstantNeRF large ancestor, not a character-task checkpoint, initializes every
inherited encoder/transformer parameter. The remaining renderer/field decoder
ancestry and product integration must be qualified separately.
"""
from dataclasses import dataclass
from hashlib import sha1, sha256
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Mapping
import json
import sys

import torch
from torch import Tensor, nn

REFERENCE_COMMIT = "f1b0c822689dc2539c774bb73090a67c66e2e766"
REFERENCE_FILES = {
    "slrm/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "slrm/models/encoder/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "slrm/models/encoder/dino.py": "684444cab2a13979bcd5688069e9f7729d4ca784",
    "slrm/models/encoder/dino_wrapper.py": "e84fd51e7dfcfd1a969b763f5a49aeb7f608e6f9",
    "slrm/models/decoder/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "slrm/models/decoder/transformer.py": "a2d57acdc1fd0e697a90b389f221bb1cca7766d4",
    "slrm/cameras.npy": "1017ebff683fdeaf6bcab5c56c3828473eee633a",
}
LORA_FILES = {
    "loratorch/__init__.py": "7fd9ad25a3ec6359639dfe7fa786dcc2c3c3e080",
    "loratorch/layers.py": "92a45deba9f11929fd9a5eb850c6efd3b880bef0",
    "loratorch/utils.py": "eb63220f9f93f3fd1fda72945ad13534cf2b9992",
}
MODEL_KWARGS = dict(inner_dim=1024, image_feat_dim=768, triplane_low_res=32,
                    triplane_high_res=64, triplane_dim=80, num_layers=16,
                    num_heads=16, eps=1e-6, lora_rank=128)
BRANCHES = ("FULL_BODY", "HEAD")
PROFILE = "NATIVE_REFERENCE_SLRM_SIX_RGB_320_CAMERA16_LORA128_V1"
ANCESTOR = "TencentARC/InstantMesh/instant_nerf_large.ckpt"
PAPER_STAGE1 = "PAPER_STAGE1_LORA_ONLY_REPRESENTATION"
RELEASED_GRAPH = "RELEASED_GRAPH_LORA_AND_POS_EMBED"


def file_sha256(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_git_blobs(root, files):
    root = Path(root).resolve(strict=True)
    for rel, expected in files.items():
        raw = (root / rel).read_bytes()
        actual = sha1(("blob %d" % len(raw)).encode() + b"\0" + raw).hexdigest()
        if actual != expected:
            raise ValueError("NATIVE_SLRM_SOURCE_BLOB_DRIFT:" + rel)
    return root


def require_module_origins(package, root, allowed):
    for name, module in tuple(sys.modules.items()):
        if name == package or name.startswith(package + "."):
            file = getattr(module, "__file__", None)
            if file is None:
                # namespace parent (slrm.models) is allowed only inside root.
                if any(not Path(p).resolve().is_relative_to(root)
                       for p in getattr(module, "__path__", ())):
                    raise ValueError("NATIVE_SLRM_NAMESPACE_DRIFT:" + name)
                continue
            path = Path(file).resolve()
            if not path.is_relative_to(root) or str(path.relative_to(root)) not in allowed:
                raise ValueError("NATIVE_SLRM_MODULE_ORIGIN_DRIFT:" + name)


def qualify_reference_inputs(rgb, cameras):
    if (rgb.ndim != 5 or rgb.shape[0] < 1 or rgb.shape[1:] != (6,3,320,320)
        or not rgb.is_floating_point() or not bool(torch.isfinite(rgb).all())
        or not bool(((rgb>=0)&(rgb<=1)).all())):
        raise ValueError("NATIVE_SLRM_SIX_RGB_320_REQUIRED")
    if (cameras.shape != (rgb.shape[0],6,16)
        or cameras.device != rgb.device or cameras.dtype != rgb.dtype
        or not bool(torch.isfinite(cameras).all())):
        raise ValueError("NATIVE_SLRM_CAMERA16_REQUIRED")


def resize_reference_rgb(rgb):
    """Native infer_slrm bicubic antialias resize; no normals/source tokens."""
    if (rgb.ndim != 5 or rgb.shape[1:3] != (6,3)
        or not rgb.is_floating_point() or not bool(torch.isfinite(rgb).all())
        or not bool(((rgb>=0)&(rgb<=1)).all())):
        raise ValueError("NATIVE_SLRM_RGB_INPUT")
    import torch.nn.functional as F
    # torchvision tensor resize delegates to this same antialiased bicubic kernel.
    b,v,c,h,w=rgb.shape
    return F.interpolate(rgb.reshape(b*v,c,h,w),(320,320),mode="bicubic",
                         align_corners=False,antialias=True).reshape(b,v,c,320,320).clamp(0,1)


def restore_ancestor_representation(module: nn.Module, checkpoint: Mapping):
    """Every inherited encoder and transformer key must match exactly.
    Only freshly initialized LoRA matrices may be absent from the ancestor.
    """
    state = checkpoint.get("state_dict")
    if not isinstance(state, Mapping):
        raise ValueError("NATIVE_SLRM_ANCESTOR_STATE_DICT")
    prefix = "lrm_generator."
    source = {k[len(prefix):]:v for k,v in state.items()
              if k.startswith(prefix+"encoder.") or k.startswith(prefix+"transformer.")}
    target = module.state_dict()
    new = {k for k in target if "_lora_" in k}
    inherited = set(target)-new
    if not new or set(source)!=inherited:
        raise ValueError("NATIVE_SLRM_ANCESTOR_KEY_DRIFT:"
                         + str(sorted(inherited-set(source))[:8])
                         + ":" + str(sorted(set(source)-inherited)[:8]))
    for key in inherited:
        t = source[key]
        if (not isinstance(t,Tensor) or t.shape != target[key].shape
            or not t.is_floating_point() or not bool(torch.isfinite(t).all())):
            raise ValueError("NATIVE_SLRM_ANCESTOR_TENSOR_DRIFT:"+key)
    for key in new:
        if key.endswith("_lora_B") and bool(target[key].count_nonzero()):
            raise ValueError("NATIVE_SLRM_NONZERO_NEW_LORA_B")
    info = module.load_state_dict(source, strict=False)
    if set(info.missing_keys)!=new or info.unexpected_keys:
        raise ValueError("NATIVE_SLRM_ANCESTOR_LOAD_DRIFT")
    return tuple(sorted(inherited)), tuple(sorted(new))


@dataclass(frozen=True)
class NativeSLRMAncestorPinV1:
    checkpoint_sha256: str
    dino_config_sha256: str
    processor_config_sha256: str
    rights_receipt_sha256: str

    def verify(self, checkpoint, dino_root, *, trusted_rights):
        import re
        values = (self.checkpoint_sha256,self.dino_config_sha256,
                  self.processor_config_sha256,self.rights_receipt_sha256)
        if any(not isinstance(v,str) or not re.fullmatch("[0-9a-f]{64}",v) for v in values):
            raise ValueError("NATIVE_SLRM_ANCESTOR_PIN")
        if trusted_rights.get(self.checkpoint_sha256)!=self.rights_receipt_sha256:
            raise ValueError("NATIVE_SLRM_RIGHTS_HOLD")
        for path, digest in ((checkpoint,self.checkpoint_sha256),
                             (Path(dino_root)/"config.json",self.dino_config_sha256),
                             (Path(dino_root)/"preprocessor_config.json",self.processor_config_sha256)):
            if file_sha256(path)!=digest:
                raise ValueError("NATIVE_SLRM_ANCESTOR_HASH_DRIFT")


class NativeSLRMRepresentationV1(nn.Module):
    def __init__(self, encoder, transformer, *, branch, ancestor_sha256, trainability_policy):
        super().__init__()
        if branch not in BRANCHES or trainability_policy not in (PAPER_STAGE1, RELEASED_GRAPH):
            raise ValueError("NATIVE_SLRM_BRANCH_OR_TRAINABILITY")
        self.encoder=encoder
        self.transformer=transformer
        self.branch=branch
        self.ancestor_sha256=ancestor_sha256
        self.trainability_policy=trainability_policy
        self.encoder.requires_grad_(False)
        for name, param in self.transformer.named_parameters():
            param.requires_grad_("_lora_" in name or
                                 (trainability_policy==RELEASED_GRAPH and name=="pos_embed"))
        # Released code sets deconv.requires_grad on the module, not weights.
        # Do not silently "fix" this into trainable parameters.
        self.encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, rgb, cameras):
        qualify_reference_inputs(rgb,cameras)
        tokens=self.encoder(rgb,cameras)
        if tokens.shape != (rgb.shape[0]*6,401,768):
            raise ValueError("NATIVE_SLRM_DINO_TOKEN_DOMAIN")
        planes=self.transformer(tokens.reshape(rgb.shape[0],6*401,768))
        if planes.shape!=(rgb.shape[0],3,80,64,64) or not bool(torch.isfinite(planes).all()):
            raise ValueError("NATIVE_SLRM_TRIPLANE_DOMAIN")
        return planes

    def register_base_weights_after_backward(self):
        # LoRA-Torch temporarily replaces frozen Parameter attributes.
        # Must restore them before state_dict or optimizer-state verification.
        import loratorch
        loratorch.register_model_param_after_backward(self.transformer)
        self.encoder.requires_grad_(False)
        for name,p in self.transformer.named_parameters():
            p.requires_grad_("_lora_" in name or
                             (self.trainability_policy==RELEASED_GRAPH and name=="pos_embed"))

    def branch_identity(self):
        return dict(profile=PROFILE, branch=self.branch, ancestor_sha256=self.ancestor_sha256,
                    rank=128, trainability_policy=self.trainability_policy)


def load_native_slrm_representation_v1(*, code_root, lora_root, ancestor_checkpoint,
                                       dino_root, pin, trusted_rights, branch,
                                       trainability_policy=PAPER_STAGE1, device="cpu"):
    """Offline verified native graph. No automatic legacy fallback."""
    root=verify_git_blobs(code_root,REFERENCE_FILES)
    lroot=verify_git_blobs(lora_root,LORA_FILES)
    pin.verify(ancestor_checkpoint,dino_root,trusted_rights=trusted_rights)
    if version("transformers")!="4.42.4":
        raise ValueError("NATIVE_SLRM_TRANSFORMERS_VERSION")
    for path, files in ((root/"slrm/models/encoder",REFERENCE_FILES),
                        (root/"slrm/models/decoder",REFERENCE_FILES),
                        (lroot/"loratorch",LORA_FILES)):
        base=lroot if path==lroot/"loratorch" else root
        if any(str(p.relative_to(base)) not in files for p in path.rglob("*.py")):
            raise ValueError("NATIVE_SLRM_DEPENDENCY_INVENTORY_DRIFT")
    sys.path[:0]=[str(root),str(lroot)]
    try:
        require_module_origins("slrm",root,REFERENCE_FILES)
        require_module_origins("loratorch",lroot,LORA_FILES)
        wrapper=import_module("slrm.models.encoder.dino_wrapper")
        dino=import_module("slrm.models.encoder.dino")
        decoder=import_module("slrm.models.decoder.transformer")
        require_module_origins("slrm",root,REFERENCE_FILES)
        require_module_origins("loratorch",lroot,LORA_FILES)
        from transformers import ViTConfig, ViTImageProcessor
        dino_config=ViTConfig.from_json_file(str(Path(dino_root)/"config.json"))
        required=dict(hidden_size=768,patch_size=16,num_hidden_layers=12,
                      num_attention_heads=12,intermediate_size=3072,image_size=224)
        if any(getattr(dino_config,k)!=v for k,v in required.items()):
            raise ValueError("NATIVE_SLRM_DINO_GRAPH_DRIFT")
        processor=ViTImageProcessor.from_pretrained(str(dino_root),local_files_only=True)
        class OfflineWrapper(wrapper.DinoWrapper):
            @staticmethod
            def _build_dino(model_name):
                return dino.ViTModel(dino_config,add_pooling_layer=False),processor
        model=NativeSLRMRepresentationV1(
            OfflineWrapper("facebook/dino-vitb16",freeze=False),
            decoder.TriplaneTransformer(**MODEL_KWARGS),branch=branch,
            ancestor_sha256=pin.checkpoint_sha256,trainability_policy=trainability_policy)
        checkpoint=torch.load(ancestor_checkpoint,map_location="cpu",weights_only=True)
        restore_ancestor_representation(model,checkpoint)
        return model.to(device)
    finally:
        sys.path.remove(str(root))
        sys.path.remove(str(lroot))


def load_reference_camera16_v1(code_root):
    """Exact published conditioning camera bank; not camera13 conversion."""
    import numpy as np
    root=verify_git_blobs(code_root,{"slrm/cameras.npy":REFERENCE_FILES["slrm/cameras.npy"]})
    cameras=torch.from_numpy(np.load(root/"slrm/cameras.npy",allow_pickle=False)).float()
    if cameras.shape==(6,16):
        cameras=cameras[None]
    if cameras.shape!=(1,6,16) or not bool(torch.isfinite(cameras).all()):
        raise ValueError("NATIVE_SLRM_REFERENCE_CAMERA_BANK")
    return cameras


def prepare_reference_head_rgb_v1(full_rgb: Tensor, boxes: Tensor):
    """Crop six supplied, independently qualified head ROIs; no guessed detector.

    Integer [left,top,right,bottom] half-open rectangles. Camera16 after
    head normalization remains a separately qualified input; resizing alone
    cannot establish camera correctness.
    """
    if (full_rgb.ndim!=5 or full_rgb.shape[1:3]!=(6,3)
        or boxes.shape!=(*full_rgb.shape[:2],4) or boxes.dtype!=torch.long
        or not full_rgb.is_floating_point() or not bool(torch.isfinite(full_rgb).all())
        or not bool(((full_rgb>=0)&(full_rgb<=1)).all())):
        raise ValueError("NATIVE_SLRM_HEAD_CROP_DOMAIN")
    h,w=full_rgb.shape[-2:]
    import torch.nn.functional as F
    out=[]
    for image_set, box_set in zip(full_rgb,boxes.detach().cpu().tolist()):
        per_view=[]
        for image, (left,top,right,bottom) in zip(image_set,box_set):
            if not (0<=left<right<=w and 0<=top<bottom<=h):
                raise ValueError("NATIVE_SLRM_HEAD_CROP_BOUNDS")
            per_view.append(F.interpolate(image[None,:,top:bottom,left:right],
                (320,320),mode="bicubic",align_corners=False,antialias=True)[0].clamp(0,1))
        out.append(torch.stack(per_view))
    return torch.stack(out)


def qualify_reference_slrm_conditioning_v1(*, rgb, cameras, branch, key,
                                            registry, generating_checkpoint_sha256):
    """Consumer receipt for GENERATED conditioning, never a source GT grant."""
    from .realsas_stageab_source_court_v2 import source_tensor_bytes_sha256_v2
    import re
    qualify_reference_inputs(rgb,cameras)
    if branch not in BRANCHES or rgb.shape[0]!=1:
        raise ValueError("NATIVE_SLRM_CONDITIONING_ACTOR_OR_BRANCH")
    row=registry.get(key)
    if not isinstance(row,Mapping):
        raise ValueError("NATIVE_SLRM_CONDITIONING_NOT_REGISTERED")
    required=dict(schema="BUSTED.ReferenceSLRMConditioning.v1", profile=PROFILE,
        branch=branch, source_binding_key=key,
        conditioning_authority="GENERATED_SIX_VIEW_LEVEL0_NOT_SOURCE_TRUTH",
        generated_model_prediction_as_teacher=False,
        original_observed_view_count=1, semantic_level=0,
        camera16_independently_qualified=True,
        generating_checkpoint_sha256=generating_checkpoint_sha256,
        rgb_sha256=source_tensor_bytes_sha256_v2(rgb),
        camera16_sha256=source_tensor_bytes_sha256_v2(cameras))
    hashes=["source_asset_sha256","canonical_state_sha256","factory_actor_truth_sha256",
            "dataset_manifest_sha256","generating_checkpoint_sha256",
            "reference_camera_policy_sha256","image_preprocess_sha256"]
    if branch=="HEAD":
        required["head_crop_and_camera_transform_independently_qualified"]=True
        hashes.extend(("head_crop_boxes_sha256","head_normalization_sha256",
                       "full_body_conditioning_sha256"))
    if (any(row.get(k)!=v for k,v in required.items())
        or any(not isinstance(row.get(k),str) or not re.fullmatch("[0-9a-f]{64}",row[k])
               for k in hashes)):
        raise ValueError("NATIVE_SLRM_CONDITIONING_RECEIPT_DRIFT")
    return sha256(json.dumps(dict(row),sort_keys=True,separators=(",",":"),
                             allow_nan=False).encode()).hexdigest()
