from __future__ import annotations

"""Build a SHA-sealed, Python-source-only private Pieta V6 runtime snapshot.

Called only on authenticated private GitHub Actions checkout. No GitHub
credentials, LFS assets, training truth, checkpoints, notebooks, or model
weights enter the bundle. It is intentionally independent of Colab auth.
"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import zipfile

SCHEMA = "BUSTED.PrivatePietaSourceSnapshot.v1"
ARCHIVE = "BUSTED_PIETA_PRIVATE_RUNTIME_SOURCE_V6.zip"
RECEIPT = "BUSTED_PIETA_PRIVATE_RUNTIME_SOURCE_V6.receipt.json"
INTERNAL = "__BUSTED_PRIVATE_SOURCE_MANIFEST.json"
INCLUDE_ROOTS = ("models/", "compiler/", "tools/", "canonical/", "rendering/", "runtime/", "physics/", "mechanics/", "historical/model_sources/")
COMPILER_VENDOR = "compiler/vendor/realsas_v05_current_execution_closure.b64/"
MAX_FILE_BYTES = 12 * 1024 * 1024
MAX_TOTAL_BYTES = 180 * 1024 * 1024
MAX_FILES = 20000


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tracked_sources(repo: Path) -> list[str]:
    candidates=subprocess.check_output(["git", "ls-files", "-z"], cwd=repo).decode("utf-8").split("\0")
    result=[]
    for rel in candidates:
        if not rel:
            continue
        is_python=rel.endswith(".py") and rel.startswith(INCLUDE_ROOTS)
        is_vendor=rel.startswith(COMPILER_VENDOR) and (rel.endswith(".b64") or rel==COMPILER_VENDOR+"manifest.json")
        if not (is_python or is_vendor):
            continue
        if not rel.startswith(INCLUDE_ROOTS):
            continue
        path=PurePosixPath(rel)
        if path.is_absolute() or ".." in path.parts or rel.startswith("."):
            raise RuntimeError("BUSTED_PRIVATE_SOURCE_INVALID_RELATIVE_PATH")
        if (path.parts[0] in ("tests", "experiments")
                or any(p.startswith(".") for p in path.parts)):
            continue
        result.append(rel)
    result.sort()
    if not 2 <= len(result) <= MAX_FILES:
        raise RuntimeError("BUSTED_PRIVATE_SOURCE_EMPTY_OR_OVERSIZED")
    required={
        "models/rss_vnext/unified_character_model.py",
        "models/rss_vnext/contracts.py",
        "models/rss_vnext/mira_sparse_source_fsq_v1.py",
        "models/rss_vnext/pieta_source_mira_decoder_court_v1.py",
        "tools/training/busted_pieta_unified_gpu_preflight_v6.py",
        "historical/model_sources/geppetto/reference_strength_v1/geppetto_reference_strength_no_learned_slot_v1.py",
    }
    if not required.issubset(result):
        raise RuntimeError("BUSTED_PRIVATE_SOURCE_RUNTIME_MODULE_MISSING:"+str(sorted(required-set(result))))
    vendor_manifest=repo/(COMPILER_VENDOR+"manifest.json")
    if not vendor_manifest.is_file():
        raise RuntimeError("BUSTED_PRIVATE_SOURCE_COMPILER_VENDOR_MANIFEST_MISSING")
    vendor=json.loads(vendor_manifest.read_text(encoding="utf-8"))
    if vendor.get("scope")!="CURRENT_IRIS_TO_COMPILER_EXECUTION_CLOSURE":
        raise RuntimeError("BUSTED_PRIVATE_SOURCE_COMPILER_VENDOR_SCOPE_MISMATCH")
    vendor_names={COMPILER_VENDOR+"manifest.json"}
    for part in vendor.get("part_records",[]):
        name=part.get("name","")
        if not name.startswith("part_") or not name.endswith(".b64") or "/" in name:
            raise RuntimeError("BUSTED_PRIVATE_SOURCE_COMPILER_VENDOR_PART_UNSAFE")
        payload=(repo/(COMPILER_VENDOR+name)).read_bytes()
        if len(payload)!=part["chars"] or sha(payload)!=part["sha256"]:
            raise RuntimeError("BUSTED_PRIVATE_SOURCE_COMPILER_VENDOR_PART_MISMATCH")
        vendor_names.add(COMPILER_VENDOR+name)
    if not vendor_names.issubset(result):
        raise RuntimeError("BUSTED_PRIVATE_SOURCE_COMPILER_VENDOR_PART_MISSING")
    return result


def build(repo: Path, output_dir: Path) -> dict:
    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if len(commit)!=40 or not all(c in "0123456789abcdef" for c in commit):
        raise RuntimeError("BUSTED_PRIVATE_SOURCE_BAD_GIT_SHA")
    output_dir.mkdir(parents=True,exist_ok=True)
    paths=_tracked_sources(repo)
    files=[]
    total=0
    output=output_dir/ARCHIVE
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=8, allowZip64=True) as archive:
        for rel in paths:
            full=repo/rel
            if not full.is_file() or full.is_symlink():
                raise RuntimeError("BUSTED_PRIVATE_SOURCE_NONREGULAR_FILE:"+rel)
            data=full.read_bytes()
            total+=len(data)
            if len(data)>MAX_FILE_BYTES or total>MAX_TOTAL_BYTES:
                raise RuntimeError("BUSTED_PRIVATE_SOURCE_SIZE_LIMIT")
            files.append({"path":rel,"size":len(data),"sha256":sha(data)})
            info=zipfile.ZipInfo(rel,(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=(0o644<<16)
            archive.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=8)
        manifest={
            "schema":SCHEMA,
            "source_repository":"merynz/RealSaS-OPT",
            "source_git_commit":commit,
            "archive_entry_count":len(files),
            "uncompressed_source_bytes":total,
            "files":files,
        }
        info=zipfile.ZipInfo(INTERNAL,(1980,1,1,0,0,0))
        info.compress_type=zipfile.ZIP_DEFLATED
        archive.writestr(info,json.dumps(manifest,sort_keys=True,separators=(",",":")).encode()+b"\n",compress_type=zipfile.ZIP_DEFLATED,compresslevel=8)
    receipt={
        "schema":SCHEMA,
        "source_repository":"merynz/RealSaS-OPT",
        "source_git_commit":commit,
        "archive_name":ARCHIVE,
        "archive_sha256":sha(output.read_bytes()),
        "archive_bytes":output.stat().st_size,
        "archive_entry_count":len(files),
        "uncompressed_source_bytes":total,
        "contains_training_truth":False,
        "contains_pretrained_backbone":False,
        "contains_credentials":False,
        "colab_github_token_required":False,
        "a100_40gb_gpu_trial_enabled":True,
        "minimum_gpu_vram_guard_gib":38.0,
        "runtime_gpu_peak_must_be_measured":True,
        "pieta_sparse_mira_product_codec_identity_import": "models.mira.skin_fsq_codec_v6",
    }
    (output_dir/RECEIPT).write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("BUSTED_PRIVATE_SOURCE_SNAPSHOT_READY",json.dumps(receipt,sort_keys=True))
    return receipt


if __name__ == "__main__":
    if len(sys.argv)!=3:
        raise SystemExit("usage: python build_private_source_bundle_v1.py REPO_ROOT OUTPUT_DIR")
    build(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
