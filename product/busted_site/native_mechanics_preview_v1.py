from __future__ import annotations

"""Opt-in loopback-only canonical pose preview. No persistence or proof minting."""
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
import math
import re
import secrets

from product.living_compile.common import LivingCompileError
from compiler.realsas_compiler_core.mechanics_control_solver_v1 import ControlTransformIRV1
from compiler.rss_vnext.workers.rss_vnext_native_preview_package_v1 import (
    reopen_rss_vnext_native_preview_package_v1, _make_pose_binary,
)

MAX_ARCHIVE=64*1024*1024
TTL=900
PREFIX="/api/native-mechanics-preview/"


class NativeMechanicsPreviewV1:
    def __init__(self, root: Path):
        self.root=root.resolve(strict=True)
        if not self.root.is_dir():
            raise LivingCompileError("RSS_LIVE_PREVIEW_ROOT_REQUIRED")
        self.lock=Lock()
        self.session=None

    def dispatch(self, route, body):
        if type(body) is not dict:
            raise LivingCompileError("RSS_LIVE_PREVIEW_BODY")
        with self.lock:
            try:
                if route==PREFIX+"open":
                    return self._open(body)
                if route==PREFIX+"pose":
                    return self._pose(body)
                raise LivingCompileError("RSS_LIVE_PREVIEW_ROUTE")
            except LivingCompileError:
                raise
            except Exception as exc:
                # Do not disclose local filesystem addresses.
                raise LivingCompileError("RSS_LIVE_PREVIEW_CANONICAL_REJECTION") from exc

    def _open(self, body):
        if set(body)!={"name","sha256"}:
            raise LivingCompileError("RSS_LIVE_PREVIEW_OPEN_DOMAIN")
        name,digest=body["name"],body["sha256"]
        if (type(name) is not str or not re.fullmatch(r"[^/\\\x00]{1,200}\.rss",name,re.I)
            or type(digest) is not str or not re.fullmatch("[0-9a-f]{64}",digest)):
            raise LivingCompileError("RSS_LIVE_PREVIEW_OPEN_DOMAIN")
        target=(self.root/name).resolve(strict=True)
        if target.parent!=self.root or not target.is_file():
            raise LivingCompileError("RSS_LIVE_PREVIEW_FILE_SCOPE")
        with target.open("rb") as f:
            raw=f.read(MAX_ARCHIVE+1)
        if not 12<=len(raw)<=MAX_ARCHIVE or sha256(raw).hexdigest()!=digest:
            raise LivingCompileError("RSS_LIVE_PREVIEW_ARCHIVE_IDENTITY")
        # Replay the exact byte snapshot once. No mutable source path is
        # retained in the session or used by subsequent solve requests.
        with TemporaryDirectory(prefix="rss-live-") as directory:
            snapshot=Path(directory)/"source.rss";snapshot.write_bytes(raw)
            state=reopen_rss_vnext_native_preview_package_v1(snapshot)
        rig,mesh=state["rig"],state["mesh"]
        if not 1<=len(rig.controls)<=256 or len(rig.joints)>4096 or len(rig.constraints)>4096:
            raise LivingCompileError("RSS_LIVE_PREVIEW_CONTROL_BUDGET")
        positions=[v.P for v in mesh.vertices]
        limit=4*max(1.e-4,max(max(p[i] for p in positions)-min(p[i] for p in positions)
                            for i in range(3)))
        token=secrets.token_urlsafe(32)
        self.session=(token,monotonic()+TTL,state,limit)
        return 200,{"schema":"RSS_LIVE_PREVIEW_V1","session":token,"archive_sha256":digest,
            "translation_limit":limit,"product_revision_minted":False,
            "controls":[{"id":c.canonical_control_id,"kind":c.control_kind} for c in rig.controls],
            "frames":[[asdict(x) for x in group] for group in state["control_frames"]]},"application/json"

    def _pose(self,body):
        if set(body)!={"session","frame","translations"}:
            raise LivingCompileError("RSS_LIVE_PREVIEW_POSE_DOMAIN")
        session=self.session
        if (session is None or monotonic()>session[1] or type(body["session"]) is not str
            or not secrets.compare_digest(body["session"],session[0])):
            raise LivingCompileError("RSS_LIVE_PREVIEW_SESSION_EXPIRED")
        _,_,state,limit=session
        frame=body["frame"];updates=body["translations"]
        if (type(frame) is not int or not 0<=frame<len(state["control_frames"])
            or type(updates) is not dict or len(updates)>256):
            raise LivingCompileError("RSS_LIVE_PREVIEW_POSE_DOMAIN")
        rig=state["rig"];allowed={c.canonical_control_id for c in rig.controls}
        authored={c.canonical_control_id:c for c in state["control_frames"][frame]}
        for cid,v in updates.items():
            if (cid not in allowed or type(v) is not list or len(v)!=3
                or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>limit for x in v)):
                raise LivingCompileError("RSS_LIVE_PREVIEW_TRANSLATION_DOMAIN")
            authored[cid]=replace(authored.get(cid,ControlTransformIRV1(cid)),
                                  translation=tuple(float(x) for x in v))
        # Existing rotations/scales and other controls survive. Canonical
        # solver, LBS and camera projection are exactly the archive path.
        controls=tuple(authored[k] for k in sorted(authored))
        pose,_=_make_pose_binary(state["mesh"],rig,state["skin"],(controls,),state["virtual_camera"])
        return 200,pose,"application/octet-stream"
