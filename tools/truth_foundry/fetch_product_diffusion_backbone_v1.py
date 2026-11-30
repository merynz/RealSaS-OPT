"""Acquire the selected product A/B Diffusers snapshot; no inference or fitting."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
from huggingface_hub import HfApi,snapshot_download

REPO="cagliostrolab/animagine-xl-4.0"
REVISION="2b7c1b397761bf5bd3cc42e5b39ec99314a75a96"
UNET="unet/diffusion_pytorch_model.safetensors"
ALLOWED=("model_index.json","README.md","scheduler/*","unet/*.json","unet/*.safetensors",
         "vae/*.json","vae/*.safetensors","text_encoder/*.json","text_encoder/*.safetensors",
         "text_encoder_2/*.json","text_encoder_2/*.safetensors","tokenizer/*","tokenizer_2/*")

def run(root):
    from models.rss_vnext.realsas_sdxl_mvadapter_pretrain_v1 import (
        PRODUCT_BASE_REPO,PRODUCT_BASE_REVISION,pinned_source_tree_sha256_v1,_sha256_file,
    )
    if (REPO,REVISION)!=(PRODUCT_BASE_REPO,PRODUCT_BASE_REVISION):raise RuntimeError("PRODUCT_PIN_DRIFT")
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    dst=root/"animagine-xl-4.0"/REVISION
    api=HfApi();info=api.model_info(REPO,revision=REVISION,files_metadata=True)
    if info.sha!=REVISION:raise RuntimeError("UPSTREAM_REVISION_DRIFT")
    snapshot_download(REPO,revision=REVISION,local_dir=dst,allow_patterns=list(ALLOWED),ignore_patterns=["*.bin","*.ckpt","*.pkl","*.pickle","*.pt"])
    verified={}
    for file in info.siblings:
        if file.lfs is None:continue
        p=dst/file.rfilename
        if p.is_file():
            actual=_sha256_file(p)
            if actual!=file.lfs.sha256:raise RuntimeError("UPSTREAM_LFS_HASH_DRIFT:"+file.rfilename)
            verified[file.rfilename]=actual
    required=(UNET,"vae/diffusion_pytorch_model.safetensors","text_encoder/model.safetensors","text_encoder_2/model.safetensors")
    if not all(x in verified for x in required):raise RuntimeError("PRODUCT_DIFFUSERS_WEIGHT_MISSING")
    model=json.loads((dst/"model_index.json").read_text());cfg=json.loads((dst/"unet/config.json").read_text())
    if model["_class_name"]!="StableDiffusionXLPipeline" or cfg["in_channels"]!=4 or cfg["out_channels"]!=4 or cfg["cross_attention_dim"]!=2048 or cfg["addition_embed_type"]!="text_time":raise RuntimeError("PRODUCT_DIFFUSERS_ABI")
    receipt=dict(schema="BUSTED.ProductDiffusionBackboneAcquisition.v1",base_repo=REPO,base_revision=REVISION,base_snapshot_dir=str(dst),base_unet_sha256=verified[UNET],base_tree_sha256=pinned_source_tree_sha256_v1(dst,suffixes=(".safetensors",".json",".txt",".md",".model")),verified_lfs=verified,license_id="creativeml-openrail++-m",commercial_review_issued=False,training_started=False)
    raw=(json.dumps(receipt,indent=2,sort_keys=True)+"\n").encode();report=root/("ANIMAGINE_ACQUISITION_"+sha256(raw).hexdigest()+".json")
    if report.exists():
        if report.read_bytes()!=raw:raise RuntimeError("ACQUISITION_RECEIPT_DRIFT")
    else:
        with report.open("xb") as f:f.write(raw)
    print(report,flush=True)
    return receipt

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);a=p.parse_args();run(a.root)
