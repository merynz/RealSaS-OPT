from __future__ import annotations

"""Reference-native Stage B inference and exact source-bank binding.

No replacement row mixer, learned SDXL level token, or silent legacy fallback.
The actual reference modules run in their pinned external environment.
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
from torch import Tensor

from .factory_reference_layer_bank_v1 import (
    ACTOR_FIELDS, LEVEL_FIELDS, digest_json, verify_factory_layer_row_v1,
    is_native_face_policy_v1, actor_truth_digest, semantic_policy_digest,
    SCHEMA as FACTORY_LAYER_SCHEMA,
)
from .realsas_stageab_source_court_v2 import (
    AUTHORITY, source_tensor_bytes_sha256_v2,
)

STAGE = "B_NATIVE_UNCLIP_SIX_VIEW_V1"
SCHEMA = "BUSTED.NativeStageBSource.v1"
VIEWS = ("front", "front_right", "right", "back", "left", "front_left")
from .reference_framing_policy_v8 import (
    LEGACY_INPUT_POLICY as CANONICAL_INPUT_POLICY,SQUARE_INPUT_POLICY,
    reference_hw_v8,require_reference_framing_v8,
)
SQUARE_BANK_POLICY = "STDGEN_ROUND_UINT8_WHITE_SQUARE_LANCZOS_1024_V1"

def stage_b_reference_hw_v1(resolution,*,policy=CANONICAL_INPUT_POLICY):
    return reference_hw_v8(resolution,policy)

def _pil_rgb(x, *, rounded):
    from PIL import Image
    q=x.detach().cpu().float()*255
    if rounded:q=q+.5
    return Image.fromarray(q.clamp(0,255).to(torch.uint8).permute(1,2,0).numpy(),"RGB")

def _rgb_tensor(image,like):
    import numpy as np
    return torch.from_numpy(np.array(image,copy=True)).permute(2,0,1).to(device=like.device,dtype=torch.float32)/255.

def stage_b_input_from_canonical_v1(rgb,*,resolution=1024,policy=CANONICAL_INPUT_POLICY):
    """Released infer_multiview.py RGB8 height-fit, white square and crop."""
    from PIL import Image
    h,w=stage_b_reference_hw_v1(resolution,policy=policy)
    if (not isinstance(rgb,Tensor) or rgb.ndim!=4 or rgb.shape[:2]!=(1,3)
        or min(rgb.shape[-2:])<1 or not rgb.is_floating_point()
        or not bool(torch.isfinite(rgb).all()) or not bool(((rgb>=0)&(rgb<=1)).all())):
        raise ValueError("NATIVE_STAGE_B_CANONICAL_FRONT_DOMAIN")
    if policy==SQUARE_INPUT_POLICY:
        if tuple(rgb.shape[-2:])==(h,w):
            return rgb.float().contiguous()
        im=_pil_rgb(rgb[0],rounded=True)
        iw,ih=im.size
        factor=h/max(iw,ih)
        nw,nh=max(1,round(iw*factor)),max(1,round(ih*factor))
        canvas=Image.new("RGB",(w,h),"white")
        canvas.paste(im.resize((nw,nh),Image.Resampling.BILINEAR),((w-nw)//2,(h-nh)//2))
        return _rgb_tensor(canvas,rgb)[None]
    im=_pil_rgb(rgb[0],rounded=False)
    iw,ih=im.size
    nw=int(iw/ih*1024)
    if nw<1:
        raise ValueError("NATIVE_STAGE_B_EMPTY_CANONICAL")
    canvas=Image.new("RGB",(1024,1024),"white")
    canvas.paste(im.resize((nw,1024)),((1024-nw)//2,0))
    canvas=canvas.resize((h,h),Image.Resampling.BILINEAR)
    left=round((h-w)/2)
    return _rgb_tensor(canvas.crop((left,0,left+w,h)),rgb)[None]

def restore_square_view_bank_v1(rgb):
    """Released normal/color save path; same ordering, not alpha or camera truth."""
    from PIL import Image
    if (not isinstance(rgb,Tensor) or rgb.ndim!=5 or rgb.shape[:3]!=(1,6,3)
        or min(rgb.shape[-2:])<1 or not rgb.is_floating_point()
        or not bool(torch.isfinite(rgb).all()) or not bool(((rgb>=0)&(rgb<=1)).all())):
        raise ValueError("NATIVE_STAGE_B_SQUARE_BANK_DOMAIN")
    out=[]
    for x in rgb[0]:
        im=_pil_rgb(x,rounded=True)
        w,h=im.size;side=max(w,h)
        square=Image.new("RGB",(side,side),"white")
        square.paste(im,((side-w)//2,(side-h)//2))
        out.append(_rgb_tensor(square.resize((1024,1024),Image.Resampling.LANCZOS),rgb))
    return torch.stack(out)[None]
REFERENCE_COMMIT = "f1b0c822689dc2539c774bb73090a67c66e2e766"
NATIVE_FILES = {
    "multiview/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "multiview/models/unet_mv2d_condition.py": "0a8b13df7c0768d9d45c8b91a62f91c190b5d59f",
    "multiview/models/unet_mv2d_blocks.py": "9f0ee5afa33cc85246b045b2de2a70dff3220d6d",
    "multiview/models/transformer_mv2d_rowwise.py": "87efbe481be99e2a2a9936a983695b32c7051543",
    "multiview/models/transformer_mv2d_self_rowwise.py": "3f728ad904bee17be8cec32905eb1aa665488f26",
    "multiview/models/transformer_mv2d_image.py": "15699b51f3ada18dd39e51fb9a4d70a1a62496dc",
    "multiview/pipeline_multiclass.py": "e1ca2dad8756f61b32efff69a727cfddc2af02c0",
}
PROMPT_FILES = {
    "multiview/fixed_prompt_embeds_6view/normal_embeds.pt": "a469093fd0e90823423644d4b9175026e132461f",
    "multiview/fixed_prompt_embeds_6view/clr_embeds.pt": "6d7331b2b0907c185c189cbfcc74b6893a3131cf",
}
ANCESTORS = ("pengHTYX/MacLab-Era3D-512-6view",
             "pengHTYX/MacLab-Era3D-512-6view-ortho")


def _sha(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def _file_sha(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_reference_checkout(root):
    root = Path(root).resolve(strict=True)
    for path, expected in {**NATIVE_FILES, **PROMPT_FILES}.items():
        raw = (root / path).read_bytes()
        actual = sha1(("blob %d" % len(raw)).encode() + b"\0" + raw).hexdigest()
        if actual != expected:
            raise ValueError("NATIVE_STAGE_B_REFERENCE_BLOB_DRIFT:" + path)
    # Prevent an unpinned Python dependency in the native multiview package.
    actual = {str(p.relative_to(root)) for p in (root / "multiview").rglob("*.py")}
    if actual != set(NATIVE_FILES):
        raise ValueError("NATIVE_STAGE_B_REFERENCE_CODE_INVENTORY_DRIFT")
    return root


def validate_native_config(cfg):
    required = dict(num_views=6, in_channels=8, out_channels=4,
                    cross_attention_dim=1024, projection_class_embeddings_input_dim=2048,
                    class_embed_type="projection", selfattn_block="self_rowwise",
                    multiview_attention=True, sparse_mv_attention=True,
                    mvcd_attention=True, cd_attention_last=False, cd_attention_mid=False,
                    use_dino=False)
    if any(cfg.get(k) != v for k, v in required.items()):
        raise ValueError("NATIVE_STAGE_B_ANCESTOR_GRAPH_DRIFT")


@dataclass(frozen=True)
class NativeStageBPinV1:
    ancestor_id: str
    ancestor_revision: str
    snapshot_files: Mapping[str, str]
    rights_review_sha256: str

    def verify(self, root, *, trusted_rights):
        if self.ancestor_id not in ANCESTORS or not self.ancestor_revision:
            raise ValueError("NATIVE_STAGE_B_ANCESTOR_ID")
        if not _sha(self.rights_review_sha256):
            raise ValueError("NATIVE_STAGE_B_RIGHTS_HOLD")
        identity = digest_json(dict(ancestor_id=self.ancestor_id,
            ancestor_revision=self.ancestor_revision, files=dict(self.snapshot_files)))
        if trusted_rights.get(identity) != self.rights_review_sha256:
            raise ValueError("NATIVE_STAGE_B_RIGHTS_HOLD")
        root = Path(root).resolve(strict=True)
        files = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
        if files != set(self.snapshot_files) or not files:
            raise ValueError("NATIVE_STAGE_B_SNAPSHOT_INVENTORY_DRIFT")
        for rel, expected in self.snapshot_files.items():
            if not _sha(expected) or _file_sha(root / rel) != expected:
                raise ValueError("NATIVE_STAGE_B_SNAPSHOT_HASH_DRIFT:" + rel)
        return identity


def pack_reference(rgb, normal_prompt, color_prompt):
    """Upstream NORMAL:B,V then RGB:B,V. RGB already uses native crop."""
    if rgb.ndim != 4 or rgb.shape[1] != 3 or rgb.shape[0] < 1:
        raise ValueError("NATIVE_STAGE_B_SINGLE_FRONT")
    if min(rgb.shape[-2:]) < 8 or any(n % 8 for n in rgb.shape[-2:]):
        raise ValueError("NATIVE_STAGE_B_IMAGE_SIZE")
    if not rgb.is_floating_point() or not torch.isfinite(rgb).all() or not ((rgb >= 0) & (rgb <= 1)).all():
        raise ValueError("NATIVE_STAGE_B_IMAGE_RANGE")
    if (normal_prompt.ndim != 3 or normal_prompt.shape[0] != 6
        or normal_prompt.shape[-1] != 1024 or color_prompt.shape != normal_prompt.shape
        or not torch.isfinite(normal_prompt).all() or not torch.isfinite(color_prompt).all()):
        raise ValueError("NATIVE_STAGE_B_PROMPT_SHAPE")
    b = rgb.shape[0]
    images = (rgb * 2 - 1).repeat_interleave(6, dim=0)
    prompts = torch.cat((normal_prompt.repeat(b, 1, 1), color_prompt.repeat(b, 1, 1)))
    return torch.cat((images, images)), prompts


def unpack_reference_levels(outputs, *, batch_size, height, width):
    if len(outputs) != 3:
        raise ValueError("NATIVE_STAGE_B_LEVEL_COUNT")
    banks = []
    for item in outputs:
        images = item.images
        if (images.shape != (2 * batch_size * 6, 3, height, width)
            or not torch.isfinite(images).all() or not ((images >= 0) & (images <= 1)).all()):
            raise ValueError("NATIVE_STAGE_B_OUTPUT_SHAPE_OR_RANGE")
        normal, color = images.chunk(2, dim=0)
        banks.append((color.reshape(batch_size, 6, 3, height, width),
                      normal.reshape(batch_size, 6, 3, height, width)))
    return tuple(banks)


def load_native_stage_b_reference_v1(*, code_root, snapshot_root, pin,
                                     trusted_rights, device="cuda"):
    """Load the actual graph, without downloading or permitting partial weights.

    Research bootstrap only. The inherited weights have not been trained on the
    three semantic level targets. A qualified task checkpoint remains necessary.
    """
    root = verify_reference_checkout(code_root)
    identity = pin.verify(snapshot_root, trusted_rights=trusted_rights)
    if version("diffusers") != "0.27.2" or version("transformers") != "4.42.4":
        raise ValueError("NATIVE_STAGE_B_REFERENCE_ENVIRONMENT")
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        raise ValueError("NATIVE_STAGE_B_NATIVE_PIPELINE_CUDA_REQUIRED")
    snapshot = Path(snapshot_root)
    config = json.loads((snapshot / "unet/config.json").read_text())
    validate_native_config(config)
    # The native pipeline has literal .cuda() level constants: nondefault GPU
    # placement is not silently treated as equivalent.
    if torch.device(device).index not in (None, torch.cuda.current_device()):
        raise ValueError("NATIVE_STAGE_B_DEFAULT_CUDA_DEVICE_REQUIRED")
    sys.path.insert(0, str(root))
    try:
        native = import_module("multiview.models.unet_mv2d_condition")
        pipe_module = import_module("multiview.pipeline_multiclass")
        for name, module in tuple(sys.modules.items()):
            if name == "multiview" or name.startswith("multiview."):
                file = getattr(module, "__file__", None)
                if file and not Path(file).resolve().is_relative_to(root):
                    raise ValueError("NATIVE_STAGE_B_MODULE_ORIGIN_DRIFT:" + name)
        cls = native.UNetMV2DConditionModel
        unet, info = cls.from_pretrained(str(snapshot / "unet"),
            local_files_only=True, use_safetensors=True, output_loading_info=True,
            torch_dtype=torch.float16)
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("NATIVE_STAGE_B_WEIGHT_KEY_DRIFT")
        from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler
        from diffusers.pipelines.stable_diffusion.stable_unclip_image_normalizer import StableUnCLIPImageNormalizer
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection, CLIPTextModel
        def component(cls, sub, **kw):
            return cls.from_pretrained(str(snapshot / sub), local_files_only=True, **kw)
        half = dict(torch_dtype=torch.float16, use_safetensors=True)
        pipe = pipe_module.StableUnCLIPImg2ImgPipeline(
            feature_extractor=component(CLIPImageProcessor, "feature_extractor"),
            image_encoder=component(CLIPVisionModelWithProjection, "image_encoder", **half),
            image_normalizer=component(StableUnCLIPImageNormalizer, "image_normalizer", **half),
            image_noising_scheduler=component(DDPMScheduler, "image_noising_scheduler"),
            text_encoder=component(CLIPTextModel, "text_encoder", **half),
            unet=unet,
            scheduler=component(DDIMScheduler, "scheduler"),
            vae=component(AutoencoderKL, "vae", **half), num_views=6)
        pipe.to(device)
        unet.enable_xformers_memory_efficient_attention()
        for m in (unet, pipe.vae, pipe.image_encoder, pipe.text_encoder, pipe.image_normalizer):
            m.eval()
        prompts = tuple(torch.load(root / f, map_location="cpu", weights_only=True)
                        for f in PROMPT_FILES)
        return NativeStageBReferenceV1(pipe, prompts, identity)
    finally:
        sys.path.remove(str(root))


@dataclass
class NativeStageBReferenceV1:
    pipeline: object
    prompts: tuple
    ancestor_sha256: str

    @torch.no_grad()
    def sample_reference(self, canonical_rgb, *, generator):
        """Consume the full canonical front; return six square views per level.

        Known released input/output image operators now live in the existing
        native sampler owner. Caller must separately bind trained task weights.
        No inferred alpha, source camera or source truth is returned.
        """
        policy=getattr(self,"_verified_stage_b_canonical_input_policy",CANONICAL_INPUT_POLICY)
        cropped=stage_b_input_from_canonical_v1(canonical_rgb,resolution=1024,policy=policy)
        images, prompts = pack_reference(cropped, *self.prompts)
        h, w = images.shape[-2:]
        device = self.pipeline._execution_device
        outputs = self.pipeline(images.to(device, dtype=torch.float16), None,
            prompt_embeds=prompts.to(device), generator=generator,
            guidance_scale=3.0, output_type="pt", num_images_per_prompt=1,
            height=h, width=w, num_inference_steps=40, eta=1.0, num_levels=3)
        levels=unpack_reference_levels(outputs,batch_size=canonical_rgb.shape[0],height=h,width=w)
        return tuple(tuple(restore_square_view_bank_v1(x) for x in pair) for pair in levels)


# Native Factory data no longer requires SDXL time_ids/Plucker/model embeddings.
NATIVE_SHARED_FIELDS = ACTOR_FIELDS + (
    "factory_actor_truth_sha256", "dataset_manifest_sha256",
    "canonical_pose_program_sha256", "canonical_pose_state_sha256", "native_rig_binding_sha256",
    "canonical_front_rgb_sha256",
    "canonical_rgb_sha256", "target_cameras_sha256",
    "factory_base_render_recipe_sha256", "native_image_preprocess_sha256",
)
NATIVE_LEVEL_FIELDS = tuple(k for k in LEVEL_FIELDS if k != "rgb_sha256") + ("rgb_sha256",)


def native_bank_digest(rows):
    return digest_json(dict(schema=SCHEMA, stage=STAGE, members=[
        {k: v for k, v in row.items() if k != "factory_layer_bank_sha256"} for row in rows]))


WITHHELD_NATIVE_FACE_LEVEL = "WITHHELD_NATIVE_FACE_LEVEL"


def _verify_withheld_native_stage_b_member_v1(member, *, level, keys, requested_row):
    """A bank slot without an admitted render. It must not carry fake targets."""
    policy = member.get("factory_semantic_policy")
    if (not is_native_face_policy_v1(policy)
        or member.get("factory_render_contract_schema") != FACTORY_LAYER_SCHEMA
        or member.get("schema") != SCHEMA or member.get("stage") != STAGE
        or member.get("semantic_policy_sha256") != semantic_policy_digest(policy)
        or member.get("factory_actor_truth_sha256") != actor_truth_digest(member)
        or member.get("admission_status") != WITHHELD_NATIVE_FACE_LEVEL
        or member.get("semantic_level") != level
        or tuple(member.get("factory_layer_bank_member_keys", ())) != tuple(keys)
        or member.get("split") != requested_row.get("split")
        or member.get("source_geometry_inventory_independently_reviewed") is not True
        or member.get("source_native_face_membership_independently_reviewed") is not True
        or member.get("factory_native_face_selection", {}).get("level_valid", [])[level]
        or member.get("source_missing_geometry_synthesized_as_truth") is not False
        or member.get("generated_model_prediction_as_teacher") is not False
        or member.get("factory_full_valid_rgb_normal_alpha") is not False
        or member.get("source_3d_renders_independently_audited") is True
        or member.get("source_render_qualification_key") is not None
        or any(k in member for k in NATIVE_LEVEL_FIELDS)
        or (member.get("factory_image_supervision_scope") is not None and any(k in member for k in
            ("factory_image_supervision_review_sha256","factory_image_measurement_sha256","factory_render_receipt_sha256")))
        or any(not _sha(member.get(k)) or member.get(k) != requested_row.get(k)
               for k in NATIVE_SHARED_FIELDS)):
        raise ValueError("NATIVE_STAGE_B_WITHHELD_SLOT_AUTHORITY_DRIFT")


def qualify_native_stage_b_bank_v1(*, registry, key, canonical_front_rgb, canonical_rgb, rgb,
                                   normal_encoded_rgb, alpha, valid, target_cameras):
    """Bind real native source render bytes before using a teacher.
    The independent registry remains the authority, not this checker.
    """
    if canonical_rgb.ndim != 4 or canonical_rgb.shape[:2] != (1, 3):
        raise ValueError("NATIVE_STAGE_B_SINGLE_ACTOR_RECEIPT")
    h, w = canonical_rgb.shape[-2:]
    row=registry.get(key,{})
    input_policy=require_reference_framing_v8(row.get("canonical_input_policy",CANONICAL_INPUT_POLICY))
    if (h,w)!=stage_b_reference_hw_v1(h,policy=input_policy):
        raise ValueError("NATIVE_STAGE_B_REFERENCE_CROP_SHAPE")
    if input_policy==SQUARE_INPUT_POLICY and tuple(canonical_front_rgb.shape)!=(1,3,h,w):
        raise ValueError("NATIVE_STAGE_B_FULL_SQUARE_FRONT_REQUIRED")
    derived=stage_b_input_from_canonical_v1(canonical_front_rgb,resolution=h,policy=input_policy)
    if canonical_rgb.dtype!=derived.dtype or canonical_rgb.device!=derived.device or not torch.equal(canonical_rgb,derived):
        raise ValueError("NATIVE_STAGE_B_CANONICAL_CROP_REPLAY_DRIFT")
    if (rgb.shape != (1, 6, 3, h, w) or normal_encoded_rgb.shape != rgb.shape
        or alpha.shape != (1, 6, 1, h, w) or valid.shape != alpha.shape
        or not torch.all(valid == 1) or target_cameras.shape[:2] != (1, 6)):
        raise ValueError("NATIVE_STAGE_B_SOURCE_RENDER_SHAPE_OR_VALIDITY")
    for x in (canonical_rgb, rgb, normal_encoded_rgb, alpha):
        if not x.is_floating_point() or not torch.isfinite(x).all() or not ((x >= 0) & (x <= 1)).all():
            raise ValueError("NATIVE_STAGE_B_SOURCE_RANGE")
    row = registry.get(key, {})
    keys = row.get("factory_layer_bank_member_keys")
    if not isinstance(keys, (list, tuple)) or len(keys) != 3 or len(set(keys)) != 3 or key not in keys:
        raise ValueError("NATIVE_STAGE_B_BANK_MEMBERS")
    if row.get("admission_status") == WITHHELD_NATIVE_FACE_LEVEL:
        raise ValueError("NATIVE_STAGE_B_WITHHELD_SLOT_NOT_TRAINABLE")
    from .reference_pose_policy_v8 import reference_row_policy_v8
    members = [registry.get(k, {}) for k in keys]
    from .reference_image_supervision_v8 import (
        image_only_scope_v8,require_image_supervision_review_v8,IMAGE_LEVEL_FIELDS)
    image_only=image_only_scope_v8(row)
    policy=reference_row_policy_v8(row,registry)
    for i, (member_key, member) in enumerate(zip(keys, members)):
        if image_only_scope_v8(member)!=image_only:
            raise ValueError("FACTORY_AB_IMAGE_BANK_SCOPE_DRIFT")
        if member.get("canonical_input_policy",CANONICAL_INPUT_POLICY)!=input_policy:
            raise ValueError("NATIVE_STAGE_B_BANK_FRAMING_DRIFT")
        # Even a withheld level must belong to the same reviewed reference.
        if reference_row_policy_v8(member,registry)!=policy:
            raise ValueError("NATIVE_STAGE_B_BANK_REFERENCE_POLICY_DRIFT")
        if member.get("admission_status") == WITHHELD_NATIVE_FACE_LEVEL:
            _verify_withheld_native_stage_b_member_v1(
                member,level=i,keys=keys,requested_row=row)
            continue
        if image_only:
            require_image_supervision_review_v8(member,registry,stage="B")
        verify_factory_layer_row_v1(member,allow_image_only=image_only)
        level_fields=IMAGE_LEVEL_FIELDS if image_only else NATIVE_LEVEL_FIELDS
        native_face_policy = is_native_face_policy_v1(member.get("factory_semantic_policy"))
        if (member.get("schema") != SCHEMA or member.get("stage") != STAGE
            or member.get("admission_status") != AUTHORITY or member.get("semantic_level") != i
            or member.get("source_render_qualification_key") != member_key
            or tuple(member.get("factory_layer_bank_member_keys", ())) != tuple(keys)
            or member.get("split") not in ("TRAIN","VAL","UNSEEN_TEST")
            or member.get("split") != row.get("split")
            or member.get("canonical_reference_count") != 1
            or member.get("canonical_reference_is_full_front") is not True
            or member.get("canonical_input_policy")!=input_policy
            or tuple(member.get("canonical_crop_hw",()))!=(h,w)
            or member.get("canonical_pose_independently_replayed") is not True
            or member.get("reference_profile_not_product_slr") is not True
            or tuple(member.get("view_order", ())) != VIEWS
            or member.get("source_3d_renders_independently_audited") is not True
            or member.get("factory_full_valid_rgb_normal_alpha") is not True
            or (not native_face_policy and (
                member.get("factory_source_face_roles_complete") is not True
                or "UNKNOWN" in member["factory_role_presence"].values()))
            or member["factory_role_presence"] != row["factory_role_presence"]
            or any(not _sha(member.get(k)) for k in NATIVE_SHARED_FIELDS + level_fields)
            or any(member.get(k) != row.get(k) for k in NATIVE_SHARED_FIELDS)):
            raise ValueError("NATIVE_STAGE_B_BANK_AUTHORITY_DRIFT")
    if input_policy==SQUARE_INPUT_POLICY:
        if members[0].get("admission_status")!=AUTHORITY:
            raise ValueError("NATIVE_STAGE_B_FULL_ACTOR_COVERAGE_REQUIRED")
        if target_cameras.shape!=(1,6,13):
            raise ValueError("NATIVE_STAGE_B_SOURCE_CAMERA_SHAPE")
        if image_only:
            # Physical render screen-right/up/inward is left-handed. Do not
            # silently mirror into the separate virtual conditioning ABI.
            axes=target_cameras[...,3:12].reshape(1,6,3,3)
            if (target_cameras.dtype!=torch.float32 or not torch.isfinite(target_cameras).all()
                    or not (target_cameras[...,12]>0).all()
                    or not torch.allclose(axes@axes.transpose(-1,-2),torch.eye(3,device=axes.device),atol=1e-5,rtol=0)
                    or not (torch.linalg.det(axes)<-.99999).all()):
                raise ValueError("FACTORY_AB_IMAGE_PHYSICAL_CAMERA_DOMAIN")
        if row.get("semantic_level")==0 and not torch.equal(rgb[:,0],canonical_front_rgb):
            raise ValueError("NATIVE_STAGE_B_FULL_ACTOR_FRONT_DRIFT")
    expected = native_bank_digest(members)
    if any(m.get("factory_layer_bank_sha256") != expected for m in members):
        raise ValueError("NATIVE_STAGE_B_BANK_DIGEST_DRIFT")
    tensors = dict(canonical_front_rgb=canonical_front_rgb,canonical_rgb=canonical_rgb, rgb=rgb, normal_encoded_rgb=normal_encoded_rgb,
                   alpha=alpha, valid=valid, target_cameras=target_cameras)
    if any(row.get(k + "_sha256") != source_tensor_bytes_sha256_v2(v) for k, v in tensors.items()):
        raise ValueError("NATIVE_STAGE_B_SOURCE_TENSOR_DRIFT")
    return expected
