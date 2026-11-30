from __future__ import annotations

"""Exact RSS.vNext architecture config sidecar for independent Compiler readers.

The Compiler needs a TESSA codec, 3D witness geometry and relation-slot schema
matched to the ONE inference checkpoint. It must never guess the topology
quantizer bins or read a second, unrelated IRIS/TESSA release. This small
sidecar is signed by the inference receipt, source-parent index and checkpoint
sha; it grants no output or model-quality authority.
"""

from dataclasses import asdict
from hashlib import sha256
import json
from typing import Any

from .contracts import RSSvNextConfig
from .inference_checkpoint_v1 import _load_config, _historical_config_defaults_v1

SCHEMA = "RealSaS.RSSvNext.UnifiedModelConfigArtifact.v1"
MAX_BYTES = 64 * 1024


def _digest(cfg: RSSvNextConfig) -> str:
    payload=asdict(cfg)
    if payload.get("surface_base_color_enabled") is False:
        payload.pop("surface_base_color_enabled")
    return sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf8")).hexdigest()


def matches_model_config_digest_v1(cfg: RSSvNextConfig, expected: str) -> bool:
    """Match current config or an exact historical default-only projection.

    A migrated legacy config may be compared to its immutable original CAS
    identity. Nondefault new policies can NEVER be erased to match old bytes.
    New exports always use the full current config digest.
    """
    if type(cfg) is not RSSvNextConfig or not _sha(expected):
        return False
    payload=asdict(cfg)
    for missing in _historical_config_defaults_v1():
        if any(payload.get(k)!=v for k,v in missing.items()):
            continue
        raw={k:v for k,v in payload.items() if k not in missing}
        digest=sha256(json.dumps(raw,sort_keys=True,separators=(",",":"),
            ensure_ascii=True).encode("utf8")).hexdigest()
        if digest==expected:
            return True
    return False


def _sha(value: Any) -> bool:
    return type(value) is str and len(value) == 64 and all(
        char in "0123456789abcdef" for char in value
    )


def encode_rss_vnext_unified_model_config_v1(
    cfg: RSSvNextConfig, *,
    checkpoint_sha256: str,
) -> bytes:
    if type(cfg) is not RSSvNextConfig or not _sha(checkpoint_sha256):
        raise RuntimeError("RSS_VNEXT_CONFIG_ARCHIVE_PARENT_INVALID")
    cfg.validate()
    payload = {
        "schema": SCHEMA,
        "checkpoint_sha256": checkpoint_sha256,
        "unified_model_config_sha256": _digest(cfg),
        "config": asdict(cfg),
        "product_authority": False,
    }
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("utf8")
    if len(raw) > MAX_BYTES:
        raise RuntimeError("RSS_VNEXT_CONFIG_ARCHIVE_RESOURCE_LIMIT")
    return raw


def decode_rss_vnext_unified_model_config_v1(
    raw: bytes, *,
    expected_checkpoint_sha256: str,
    expected_config_sha256: str,
) -> RSSvNextConfig:
    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_BYTES:
        raise RuntimeError("RSS_VNEXT_CONFIG_ARCHIVE_RESOURCE_LIMIT")
    if not _sha(expected_checkpoint_sha256) or not _sha(expected_config_sha256):
        raise RuntimeError("RSS_VNEXT_CONFIG_ARCHIVE_EXPECTED_PARENT_INVALID")
    try:
        payload = json.loads(raw.decode("utf8"))
    except (UnicodeError, ValueError) as exc:
        raise RuntimeError("RSS_VNEXT_CONFIG_ARCHIVE_JSON_INVALID") from exc
    if (
        type(payload) is not dict
        or set(payload) != {
            "schema", "checkpoint_sha256", "unified_model_config_sha256",
            "config", "product_authority",
        }
        or payload["schema"] != SCHEMA
        or payload["product_authority"] is not False
        or payload["checkpoint_sha256"] != expected_checkpoint_sha256
        or payload["unified_model_config_sha256"] != expected_config_sha256
    ):
        raise RuntimeError("RSS_VNEXT_CONFIG_ARCHIVE_PARENT_OR_AUTHORITY_DRIFT")
    try:
        cfg = _load_config(payload["config"])
    except (TypeError, ValueError, RuntimeError) as exc:
        raise RuntimeError("RSS_VNEXT_CONFIG_ARCHIVE_CONFIG_INVALID") from exc
    # A historical sidecar's SHA-256 covers its original JSON config
    # before the exact 3-key ABI migration. Recompute over those original
    # bytes rather than mutating its checksum and falsely reporting drift.
    raw_cfg=payload["config"]
    # _load_config has already admitted exact historical key sets only.
    legacy=type(raw_cfg) is dict and set(raw_cfg)!=set(asdict(cfg))
    if legacy:
        def raw_digest(value):
            return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),
                ensure_ascii=True).encode("utf8")).hexdigest()
        candidates={raw_digest(raw_cfg)}
        # Hat B emitted an exact config with a disabled appearance flag but
        # its digest intentionally omitted that default. Preserve those bytes
        # after adding Hat A's fields; never erase an enabled flag.
        if raw_cfg.get("surface_base_color_enabled") is False:
            candidates.add(raw_digest({k:v for k,v in raw_cfg.items() if k!="surface_base_color_enabled"}))
    else:
        candidates={_digest(cfg)}
    if expected_config_sha256 not in candidates:
        raise RuntimeError("RSS_VNEXT_CONFIG_ARCHIVE_CONFIG_DIGEST_DRIFT")
    return cfg


__all__ = [
    "SCHEMA", "MAX_BYTES",
    "encode_rss_vnext_unified_model_config_v1",
    "decode_rss_vnext_unified_model_config_v1",
]
