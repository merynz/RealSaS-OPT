from __future__ import annotations

"""RSPOSE04 independent, lossless float64 frame payloads.

This is resident compressed clip playback, not HTTP/disk range streaming.
No temporal predictor or dependency on a preceding frame.
"""
import struct
from .rss_vnext_texture_archive_codec_v1 import _rle

POLICY="CANONICAL_XYZ_F64_INDEPENDENT_FRAME_BLOCKS_V1"
MAX_STORED=64*1024*1024
MAX_DECODED=256*1024*1024


def encode_pose_frame_v1(raw:bytes)->bytes:
    if type(raw) is not bytes or len(raw)%24 or not 72<=len(raw)<=65536*24:
        raise RuntimeError("RSS_POSE_FRAME_CODEC_DOMAIN")
    mode,payload=0,raw
    run=_rle(raw)
    if len(run)<len(payload):mode,payload=1,run
    shuffled=b"".join(raw[i::8] for i in range(8))
    run=_rle(shuffled)
    if len(run)<len(payload):mode,payload=2,run
    return struct.pack("<II",mode,len(payload))+payload
