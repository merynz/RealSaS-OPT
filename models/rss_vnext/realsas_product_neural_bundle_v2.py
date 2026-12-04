from __future__ import annotations

"""Native trained two-source SDXL + MV-Adapter v2 + one shared H(x) ModelRelease.

This is NOT a rename of PairedEpsilon4ChannelLatentRow.v1.
Only trained A LoRA/conditioner/alpha and trained B native _ref/_mv/normal/
alpha heads are admitted. Base SDXL/MV-Adapter/VAE ancestors must be present
as exact SHA-pinned, locally verified deployment snapshots. No network
downloads, random-stage initialization, unqualified source 3D teacher or
fallback to a v1 latent-row stage are permitted.

The single ModelRelease archive contains the reconstruction and both trained
task checkpoints; pretrained upstream snapshots remain immutable dependencies
of the deploy, verified independently by their revisions and actual bytes.
"""

from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
import io
import os
import tempfile
import json
from typing import Any

import torch
from torch import Tensor, nn

from .inference_checkpoint_v1 import (
    checkpoint_payload_v2, load_inference_checkpoint_v1,
)
from .unified_character_model import (
    RSSvNextUnifiedCharacterModel, RSSvNextFrozenDINOv2,
)
from .realsas_sdxl_stage_a_sampler_v2 import (
    SDXLCanonicalTaskWeightsV2, load_exact_stage_a_task_weights_v2,
)
from .realsas_mvadapter_stage_b_sampler_v2 import (
    MVAdapterPairedTaskCheckpointV2, load_exact_stage_b_task_checkpoint_v2,
)
from .realsas_sdxl_mvadapter_pretrain_v1 import (
    StrongSDXLMVAdapterPinV1, load_pinned_sdxl_stage_a_unet_v1,
    load_official_pretrained_i2mv_stage_b_v1,
    verify_strong_pretrained_snapshots_v1,
)
from .realsas_mvadapter_sdxl_vae_pin_v1 import (
    PinnedMVAdapterSDXLVAEV1, bind_mvadapter_vae_to_pipelines_v1,
)

SCHEMA="RealSaS.RSSvNext.UnifiedNativeSDXLMVAdapterRelease.v2"
CONSTRUCTION_ABI="RealSaS.RSSvNext.SDXLMVAdapterPairedConstruction.v2"
AUTHORITY="TRAINED_NATIVE_GENERATION_CANDIDATE_NOT_PRODUCTPROOF"
_COMPONENTS=("reconstruction","stage_a","stage_b")
_MAX_BUNDLE_BYTES=15*1024*1024*1024
_DEPLOY_DIRECTORIES={
    "base_snapshot_dir":"REALSAS_SDXL_BASE_DIR",
    "adapter_snapshot_dir":"REALSAS_MVADAPTER_ADAPTER_DIR",
    "upstream_code_dir":"REALSAS_MVADAPTER_CODE_DIR",
    "snapshot_dir":"REALSAS_SDXL_VAE_DIR",
}


def _hex64(v:object)->bool:
    return type(v) is str and len(v)==64 and all(x in "0123456789abcdef" for x in v)


def _digest(path:Path)->str:
    h=sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_metadata(pin:object, keys:tuple[str,...])->dict:
    values=asdict(pin)
    for key in keys:
        if not values.pop(key,None):
            raise RuntimeError("RSS_VNEXT_NATIVE_V2_SNAPSHOT_PATH_REQUIRED")
    return values


def _rehydrate_pin(value:dict, *, kind:str, paths:dict[str,str]|None):
    if type(value) is not dict:
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_PIN_ABI")
    source=paths if paths is not None else os.environ
    if kind=="strong":
        cls=StrongSDXLMVAdapterPinV1
        required=("base_snapshot_dir","adapter_snapshot_dir","upstream_code_dir")
    elif kind=="vae":
        cls=PinnedMVAdapterSDXLVAEV1
        required=("snapshot_dir",)
    else:
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_PIN_KIND")
    from dataclasses import fields
    names={f.name for f in fields(cls)}
    if (
        any(k in value for k in required)
        or not set(value).issubset(names)
        or any(k not in value for k in names if k not in required)
    ):
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_PIN_METADATA_INVALID")
    locations={}
    for key in required:
        keyname=_DEPLOY_DIRECTORIES[key]
        setting=source.get(keyname)
        if type(setting) is not str or not setting:
            raise RuntimeError("RSS_VNEXT_NATIVE_V2_DEPLOY_SNAPSHOT_MISSING:"+keyname)
        target=Path(setting).expanduser()
        if target.is_symlink() or not target.is_dir():
            raise RuntimeError("RSS_VNEXT_NATIVE_V2_DEPLOY_SNAPSHOT_INVALID:"+keyname)
        locations[key]=str(target.resolve())
    pin=cls(**value,**locations)
    if kind=="strong":
        pin.validate_metadata()
    else:
        pin.verify()
    return pin


@dataclass(frozen=True)
class RSSvNextPinnedNativeSDXLMVBundleV2:
    model:RSSvNextUnifiedCharacterModel
    checkpoint_sha256:str
    image_size:int
    denoise_steps:int
    stage_a_unet:Any
    stage_a_vae:Any
    stage_a_scheduler:Any
    stage_a_conditioner:Any
    stage_a_alpha_head:Any
    stage_a_receipt:SDXLCanonicalTaskWeightsV2
    stage_b_pipeline:Any
    stage_b_task_heads:Any
    stage_b_receipt:MVAdapterPairedTaskCheckpointV2
    canonical_pose_queries:Tensor
    pose_program_sha256:str

    def prompt_conditioning(self)->tuple[Tensor,Tensor,Tensor,Tensor,Tensor]:
        pipe=self.stage_b_pipeline
        device=next(self.model.parameters()).device
        with torch.no_grad():
            # Both branches use the SAME frozen actual SDXL text encoder.
            rows=pipe.encode_prompt(
                prompt="",prompt_2="",device=device,num_images_per_prompt=1,
                do_classifier_free_guidance=True,
            )
        if type(rows) not in (tuple,list) or len(rows)!=4:
            raise RuntimeError("RSS_VNEXT_NATIVE_V2_FROZEN_TEXT_ENCODER_ABI")
        text,negative,pooled,negative_pooled=rows
        if (
            text.ndim!=3 or text.shape[0]!=1 or text.shape[2]!=2048
            or negative.shape!=text.shape
            or pooled.shape!=(1,1280)
            or negative_pooled.shape!=(1,1280)
            or any(not bool(torch.isfinite(t).all())
                   for t in (text,negative,pooled,negative_pooled))
        ):
            raise RuntimeError("RSS_VNEXT_NATIVE_V2_FROZEN_TEXT_EMBEDDINGS_INVALID")
        h=self.image_size
        time=torch.tensor(
            [[h,h,0,0,h,h]],device=device,dtype=text.dtype,
        )
        return text,pooled,time,negative,negative_pooled


def save_native_product_bundle_v2(
    path:str|Path,*,model:RSSvNextUnifiedCharacterModel,
    structural_checkpoint_bytes:bytes,
    stage_a_receipt:SDXLCanonicalTaskWeightsV2,
    stage_b_receipt:MVAdapterPairedTaskCheckpointV2,
    strong_pin:StrongSDXLMVAdapterPinV1,
    vae_pin:PinnedMVAdapterSDXLVAEV1,
    canonical_pose_queries:Tensor,pose_program_sha256:str,
    image_size:int=1024,denoise_steps:int=30,
    stage_a_lora_rank:int=16,
    stage_a_pose_dim:int=32,
    stage_a_hidden_dim:int=256,
    stage_a_queries:int=16,
    stage_a_heads:int=8,
)->str:
    """Create a single release only from ALREADY trained + signed task files."""
    stage_a_receipt.validate()
    stage_b_receipt.validate()
    strong_pin.validate_metadata()
    verify_strong_pretrained_snapshots_v1(strong_pin)
    vae_pin.verify()
    if (
        type(model) is not RSSvNextUnifiedCharacterModel
        or not isinstance(structural_checkpoint_bytes,bytes)
        or not structural_checkpoint_bytes
        or not _hex64(pose_program_sha256)
        or not isinstance(canonical_pose_queries,Tensor)
        or canonical_pose_queries.shape!=(1,2,stage_a_pose_dim)
        or not bool(torch.isfinite(canonical_pose_queries).all())
        or canonical_pose_queries.requires_grad
        or model.cfg.constructed_total_views!=0
        or stage_a_receipt.pretrained_unet_sha256!=strong_pin.base_unet_sha256
        or stage_b_receipt.pretrained_base_unet_sha256!=strong_pin.base_unet_sha256
        or stage_b_receipt.pretrained_mv_adapter_sha256!=strong_pin.adapter_weight_sha256
        or (stage_a_receipt.vae_checkpoint_sha256 != vae_pin.checkpoint_sha256)
        or (stage_b_receipt.vae_checkpoint_sha256 != vae_pin.checkpoint_sha256)
        or stage_a_receipt.qualified_corpus_sha256!=stage_b_receipt.qualified_corpus_sha256
        or any(type(n) is not int or n<1 for n in (
            stage_a_lora_rank,stage_a_pose_dim,stage_a_hidden_dim,
            stage_a_queries,stage_a_heads,
        ))
        or stage_a_hidden_dim%stage_a_heads
        or not 64<=image_size<=1024 or image_size%64
        or not 4<=denoise_steps<=80
    ):
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_RELEASE_TRAINING_OR_ARCHITECTURE_ABI")
    # An arbitrary reconstruction byte string is not a real one-carrier
    # ModelRelease. Verify complete model state equality BEFORE packaging,
    # including the source-vision adapter and every shared-expert parameter.
    try:
        decoded=torch.load(
            io.BytesIO(structural_checkpoint_bytes),
            map_location="cpu",weights_only=True,
        )
        expected=checkpoint_payload_v2(model)
    except (ValueError,TypeError,RuntimeError) as exc:
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_RECONSTRUCTION_CHECKPOINT_INVALID") from exc
    if (
        type(decoded) is not dict
        or set(decoded)!=set(expected)
        or any(decoded.get(k)!=expected[k] for k in expected if k!="model_state_dict")
        or type(decoded.get("model_state_dict")) is not dict
        or set(decoded["model_state_dict"])!=set(expected["model_state_dict"])
        or any(
            not isinstance(decoded["model_state_dict"][key],Tensor)
            or not torch.equal(
                decoded["model_state_dict"][key],
                expected["model_state_dict"][key],
            )
            for key in expected["model_state_dict"]
        )
    ):
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_RECONSTRUCTION_CARRIER_STATE_DRIFT")
    components={
        "reconstruction":structural_checkpoint_bytes,
        "stage_a":Path(stage_a_receipt.checkpoint_path).read_bytes(),
        "stage_b":Path(stage_b_receipt.checkpoint_file).read_bytes(),
    }
    blobs_sha={k:sha256(v).hexdigest() for k,v in components.items()}
    if (
        blobs_sha["stage_a"]!=stage_a_receipt.checkpoint_sha256
        or blobs_sha["stage_b"]!=stage_b_receipt.checkpoint_sha256
    ):
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_COMPONENT_HASH_DRIFT")
    package={
        "schema":SCHEMA,
        "authority":AUTHORITY,
        "architecture_id":model.architecture_id,
        "construction_abi":CONSTRUCTION_ABI,
        "source_observations":2,
        "generated_views":6,
        "generated_normals_are_source_truth":False,
        "image_size":image_size,
        "denoise_steps":denoise_steps,
        "pose_program_sha256":pose_program_sha256,
        "pose_queries":canonical_pose_queries.detach().cpu().float(),
        "stage_a_recipe":{
            "lora_rank":stage_a_lora_rank,
            "pose_dim":stage_a_pose_dim,
            "hidden_dim":stage_a_hidden_dim,
            "queries":stage_a_queries,
            "heads":stage_a_heads,
        },
        "stage_a_receipt":{k:v for k,v in asdict(stage_a_receipt).items()
                           if k!="checkpoint_path"},
        "stage_b_receipt":{k:v for k,v in asdict(stage_b_receipt).items()
                           if k!="checkpoint_file"},
        "strong_pin":_snapshot_metadata(
            strong_pin,("base_snapshot_dir","adapter_snapshot_dir","upstream_code_dir"),
        ),
        "vae_pin":_snapshot_metadata(vae_pin,("snapshot_dir",)),
        "component_bytes":components,
        "component_sha256":blobs_sha,
    }
    destination=Path(path).expanduser()
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,prefix="rss-native-v2-",suffix=".pt",delete=False,
    ) as tmp:
        scratch=Path(tmp.name)
    try:
        torch.save(package,scratch)
        if scratch.stat().st_size>_MAX_BUNDLE_BYTES:
            raise RuntimeError("RSS_VNEXT_NATIVE_V2_RELEASE_BYTE_BUDGET")
        os.replace(scratch,destination)
    finally:
        scratch.unlink(missing_ok=True)
    return _digest(destination)


def inspect_native_bundle_manifest_v2(package:dict,*,outer_digest:str)->dict:
    """Pure CPU schema/cross-hash court; no pretrained module is initialized."""
    expected={
        "schema","authority","architecture_id","construction_abi",
        "source_observations","generated_views",
        "generated_normals_are_source_truth","image_size","denoise_steps",
        "pose_program_sha256","pose_queries","stage_a_recipe",
        "stage_a_receipt","stage_b_receipt","strong_pin","vae_pin",
        "component_bytes","component_sha256",
    }
    if type(package) is not dict or set(package)!=expected:
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_RELEASE_MANIFEST_ABI")
    if (
        package["schema"]!=SCHEMA
        or package["authority"]!=AUTHORITY
        or package["architecture_id"]!=RSSvNextUnifiedCharacterModel.architecture_id
        or package["construction_abi"]!=CONSTRUCTION_ABI
        or package["source_observations"]!=2
        or package["generated_views"]!=6
        or package["generated_normals_are_source_truth"] is not False
        or not _hex64(outer_digest)
        or not _hex64(package["pose_program_sha256"])
        or type(package["image_size"]) is not int
        or not 64<=package["image_size"]<=1024
        or package["image_size"]%64
        or type(package["denoise_steps"]) is not int
        or not 4<=package["denoise_steps"]<=80
    ):
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_RELEASE_ARCHITECTURE_DRIFT")
    rec=package["stage_a_recipe"]
    if (
        type(rec) is not dict
        or set(rec)!={"lora_rank","pose_dim","hidden_dim","queries","heads"}
        or any(type(x) is not int or x<1 for x in rec.values())
        or rec["hidden_dim"]%rec["heads"]
        or rec["lora_rank"]>128 or rec["queries"]>256
    ):
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_CONDITIONER_RECIPE_DRIFT")
    query=package["pose_queries"]
    if (
        not isinstance(query,Tensor)
        or query.shape!=(1,2,rec["pose_dim"])
        or query.dtype!=torch.float32
        or query.requires_grad or not bool(torch.isfinite(query).all())
    ):
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_SOURCE_INDEPENDENT_POSE_ABI")
    a,b=package["stage_a_receipt"],package["stage_b_receipt"]
    strong,vae=package["strong_pin"],package["vae_pin"]
    if any(type(v) is not dict for v in (a,b,strong,vae)):
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_CHECKPOINT_METADATA_DRIFT")
    try:
        ra=SDXLCanonicalTaskWeightsV2(
            checkpoint_path="UNMATERIALIZED",**a,
        )
        rb=MVAdapterPairedTaskCheckpointV2(
            checkpoint_file="UNMATERIALIZED",**b,
        )
    except (TypeError,ValueError) as exc:
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_CHECKPOINT_METADATA_DRIFT") from exc
    if (
        a.get("schema")!=SDXLCanonicalTaskWeightsV2.__dataclass_fields__["schema"].default
        or b.get("schema")!=MVAdapterPairedTaskCheckpointV2.__dataclass_fields__["schema"].default
        or not all(_hex64(v) for v in (
            ra.checkpoint_sha256,rb.checkpoint_sha256,
            ra.pretrained_unet_sha256,rb.pretrained_base_unet_sha256,
            rb.pretrained_mv_adapter_sha256,
            ra.vae_checkpoint_sha256,rb.vae_checkpoint_sha256,
            ra.qualified_corpus_sha256,rb.qualified_corpus_sha256,
        ))
        or not isinstance(ra.trained_steps,int) or ra.trained_steps<1
        or not isinstance(rb.trained_steps,int) or rb.trained_steps<1
        or ra.pretrained_unet_sha256!=rb.pretrained_base_unet_sha256
        or ra.vae_checkpoint_sha256!=rb.vae_checkpoint_sha256
        or ra.qualified_corpus_sha256!=rb.qualified_corpus_sha256
        or ra.paired_conditioner_trained is not True or ra.alpha_trained is not True
        or rb.source_pair_trained is not True or rb.rgb_normal_pair_trained is not True
        or rb.alpha_trained is not True
        or rb.teacher_scope!="SOURCE_3D_RENDERED_NOT_GENERATED_TEACHER"
        or a.get("pretrained_unet_sha256")!=strong.get("base_unet_sha256")
        or b.get("pretrained_mv_adapter_sha256")!=strong.get("adapter_weight_sha256")
        or a.get("vae_checkpoint_sha256")!=vae.get("checkpoint_sha256")
        or b.get("vae_checkpoint_sha256")!=vae.get("checkpoint_sha256")
    ):
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_TRAINED_ANCESTRY_OR_TEACHER_DRIFT")
    blobs,digests=package["component_bytes"],package["component_sha256"]
    if (
        type(blobs) is not dict or set(blobs)!=set(_COMPONENTS)
        or type(digests) is not dict or set(digests)!=set(_COMPONENTS)
        or any(type(blobs[k]) is not bytes or not blobs[k]
               or len(blobs[k])>_MAX_BUNDLE_BYTES
               or sha256(blobs[k]).hexdigest()!=digests[k] for k in _COMPONENTS)
        or digests["stage_a"]!=ra.checkpoint_sha256
        or digests["stage_b"]!=rb.checkpoint_sha256
    ):
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_RELEASE_COMPONENT_CAS_DRIFT")
    return {
        "schema":SCHEMA,"construction_abi":CONSTRUCTION_ABI,
        "model_release_sha256":outer_digest,
        "stage_a_sha256":ra.checkpoint_sha256,
        "stage_b_sha256":rb.checkpoint_sha256,
        "source_3d_training_is_runtime_input":False,
        "trained_checkpoint_metadata_not_automatically_quality_proof":True,
        "native_upstream_snapshots_must_be_independently_verified":True,
        "product_revision_minted":False,
    }


def materialize_native_task_cache_v2(
    package:dict,*,cache_directory:str|Path,
)->dict[str,Path]:
    """Populate immutable SHA-named A/B weights from exact bundle bytes.

    The caller must have passed inspect_native_bundle_manifest_v2 first.
    Files are written with no-follow, private staging and atomic hard links,
    so another worker cannot replace a validated task checkpoint. Corrupt
    or symlinked existing entries ABSTAIN rather than being overwritten.
    """
    root=Path(cache_directory).expanduser()
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_TASK_CACHE_INVALID")
    result={}
    for key in ("stage_a","stage_b"):
        expected=package["component_sha256"][key]
        if not _hex64(expected):
            raise RuntimeError("RSS_VNEXT_NATIVE_V2_TASK_CACHE_DIGEST_DOMAIN")
        target=root/(expected+".pt")
        if target.is_symlink():
            raise RuntimeError("RSS_VNEXT_NATIVE_V2_TASK_CACHE_SYMLINK")
        if not target.exists():
            with tempfile.NamedTemporaryFile(
                dir=root,prefix=".rss-native-task-",suffix=".pt",
                delete=False,
            ) as temp:
                scratch=Path(temp.name)
                temp.write(package["component_bytes"][key])
                temp.flush()
                os.fsync(temp.fileno())
            try:
                try:
                    # O_EXCL-like publication: concurrent writers cannot
                    # replace a canonical SHA-addressed object.
                    os.link(scratch,target,follow_symlinks=False)
                except FileExistsError:
                    pass
            finally:
                scratch.unlink(missing_ok=True)
        if (
            not target.is_file() or target.is_symlink()
            or _digest(target)!=expected
        ):
            raise RuntimeError(
                "RSS_VNEXT_NATIVE_V2_TASK_CACHE_SHA_DRIFT:"+key,
            )
        result[key]=target
    return result


def load_native_product_bundle_v2(
    path:str|Path,*,expected_sha256:str,vision_encoder:nn.Module,
    device:str|torch.device="cpu",product_mode:bool=True,
    snapshot_directories:dict[str,str]|None=None,
)->RSSvNextPinnedNativeSDXLMVBundleV2:
    source=Path(path).expanduser()
    if (
        not source.is_file() or source.is_symlink()
        or source.stat().st_size>_MAX_BUNDLE_BYTES
        or _digest(source)!=expected_sha256
    ):
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_RELEASE_BYTES_DRIFT")
    payload=torch.load(source,map_location="cpu",weights_only=True)
    inspect_native_bundle_manifest_v2(payload,outer_digest=expected_sha256)
    from .realsas_product_neural_bundle_v1 import qualify_product_image_size_v1
    if product_mode:
        if type(vision_encoder) is not RSSvNextFrozenDINOv2:
            raise RuntimeError("RSS_VNEXT_NATIVE_V2_PRODUCTION_VISION_REQUIRED")
        qualify_product_image_size_v1(payload["image_size"])
    pin=_rehydrate_pin(
        payload["strong_pin"],kind="strong",paths=snapshot_directories,
    )
    vae_pin=_rehydrate_pin(
        payload["vae_pin"],kind="vae",paths=snapshot_directories,
    )
    verify_strong_pretrained_snapshots_v1(pin)
    vae_pin.verify()
    cache_root=os.environ.get("REALSAS_NATIVE_V2_TASK_CACHE","")
    if not cache_root:
        raise RuntimeError("RSS_VNEXT_NATIVE_V2_IMMUTABLE_TASK_CACHE_REQUIRED")
    exact_task_files=materialize_native_task_cache_v2(
        payload,cache_directory=cache_root,
    )
    from .realsas_sdxl_stage_a_source_training_v2 import SDXLCanonicalAlphaHeadV2
    from .paired_sdxl_lora_prior_v1 import RSSvNextTwoImageConditionerV1
    from .realsas_mvadapter_dual_reference_v2 import MVAdapterRGBNormalTaskHeadsV2
    from diffusers import DDIMScheduler
    use_device=str(device)
    param_dtype=torch.float16 if str(device).startswith("cuda") else torch.float32
    with tempfile.TemporaryDirectory(prefix="rss-native-v2-read-") as directory:
        root=Path(directory)
        files={
            "reconstruction":root/"reconstruction.pt",
            "stage_a":exact_task_files["stage_a"],
            "stage_b":exact_task_files["stage_b"],
        }
        files["reconstruction"].write_bytes(
            payload["component_bytes"]["reconstruction"],
        )
        model=load_inference_checkpoint_v1(
            files["reconstruction"],
            expected_sha256=payload["component_sha256"]["reconstruction"],
            vision_encoder=vision_encoder,device=device,product_mode=False,
        )
        if product_mode and model.tessa.material_domain.record_codec is not None:
            raise RuntimeError("MATERIAL_RECORD_NATIVE_TRIAL_NOT_PRODUCT")
        if not getattr(model,"construction_requires_generated_multiview",False):
            raise RuntimeError("RSS_VNEXT_NATIVE_V2_SHARED_H_RECONSTRUCTION_NOT_SIX_VIEW")
        if (
            model.cfg.constructed_total_views!=0
            or model.cfg.iris.image_token_dim!=getattr(
                model.vision,"output_dim",model.cfg.iris.image_token_dim,
            )
        ):
            raise RuntimeError("RSS_VNEXT_NATIVE_V2_SHARED_H_DIMENSION_DRIFT")
        recipe=payload["stage_a_recipe"]
        a=SDXLCanonicalTaskWeightsV2(
            checkpoint_path=str(files["stage_a"]),**payload["stage_a_receipt"],
        )
        b=MVAdapterPairedTaskCheckpointV2(
            checkpoint_file=str(files["stage_b"]),**payload["stage_b_receipt"],
        )
        a.validate()
        b.validate()
        a_unet=load_pinned_sdxl_stage_a_unet_v1(
            pin,lora_rank=recipe["lora_rank"],
        )
        conditioner=RSSvNextTwoImageConditionerV1(
            source_dim=model.cfg.iris.image_token_dim,
            pose_dim=recipe["pose_dim"],hidden_dim=recipe["hidden_dim"],
            queries=recipe["queries"],heads=recipe["heads"],
        )
        alpha_head=SDXLCanonicalAlphaHeadV2()
        load_exact_stage_a_task_weights_v2(
            unet=a_unet,conditioner=conditioner,
            alpha_head=alpha_head,receipt=a,
        )
        pipe=load_official_pretrained_i2mv_stage_b_v1(
            pin,device=use_device,dtype=param_dtype,
        )
        vae=bind_mvadapter_vae_to_pipelines_v1(
            vae_pin,stage_b_pipeline=pipe,
            device=use_device,dtype=param_dtype,
        )
        task_heads=MVAdapterRGBNormalTaskHeadsV2()
        load_exact_stage_b_task_checkpoint_v2(
            pipe=pipe,task_heads=task_heads,receipt=b,
        )
    # Receipts already point at persistent, exact-SHA immutable task files.
    # No temporary path may escape the loaded bundle lifetime.
    a.validate()
    b.validate()
    a_unet.to(device=device,dtype=param_dtype).eval()
    conditioner.to(device=device,dtype=param_dtype).eval()
    # Both alpha heads explicitly cast latent inputs to FP32 in their
    # forward passes. Keeping the alpha-head convolutions FP32 is therefore
    # REQUIRED for dtype parity with source training even on FP16 GPU.
    alpha_head.to(device=device,dtype=torch.float32).eval()
    task_heads.to(device=device,dtype=torch.float32).eval()
    return RSSvNextPinnedNativeSDXLMVBundleV2(
        model=model,
        checkpoint_sha256=expected_sha256,
        image_size=payload["image_size"],denoise_steps=payload["denoise_steps"],
        stage_a_unet=a_unet,stage_a_vae=vae,
        stage_a_scheduler=DDIMScheduler.from_pretrained(
            pin.base_snapshot_dir,subfolder="scheduler",local_files_only=True,
        ),
        stage_a_conditioner=conditioner,stage_a_alpha_head=alpha_head,
        stage_a_receipt=a,stage_b_pipeline=pipe,
        stage_b_task_heads=task_heads,stage_b_receipt=b,
        canonical_pose_queries=payload["pose_queries"].to(device=device,dtype=param_dtype),
        pose_program_sha256=payload["pose_program_sha256"],
    )


__all__=[
    "SCHEMA","CONSTRUCTION_ABI","AUTHORITY",
    "RSSvNextPinnedNativeSDXLMVBundleV2",
    "save_native_product_bundle_v2","inspect_native_bundle_manifest_v2",
    "load_native_product_bundle_v2",
    "materialize_native_task_cache_v2",
]
