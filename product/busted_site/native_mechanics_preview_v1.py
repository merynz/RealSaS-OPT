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
import numpy as np

from product.living_compile.common import LivingCompileError
from compiler.realsas_compiler_core.mechanics_control_solver_v1 import (
    ControlTransformIRV1, control_world_transforms_v1,
)
from compiler.realsas_compiler_core.playback_full_surface_v3 import (
    qualify_camera_v3, project_points_xyz_v3,
)
from compiler.rss_vnext.workers.rss_vnext_native_preview_package_v1 import (
    reopen_rss_vnext_native_preview_package_v1, _make_pose_binary, CANONICAL_POSE_STORAGE, STREAMED_POSE_STORAGE,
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
                if route==PREFIX+"handles":
                    return self._handles(body)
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

    def _authored(self,body):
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
        return state,tuple(authored[k] for k in sorted(authored))

    def _pose(self,body):
        state,controls=self._authored(body)
        pose,_=_make_pose_binary(state["mesh"],state["rig"],state["skin"],(controls,),state["virtual_camera"],
                                 canonical_storage=state["manifest"].get("pose_storage_policy") in (CANONICAL_POSE_STORAGE,STREAMED_POSE_STORAGE),
                                 frame_block_storage=state["manifest"].get("pose_storage_policy")==STREAMED_POSE_STORAGE)
        return 200,pose,"application/octet-stream"


    def _handles(self,body):
        if set(body)!={"session","frame","translations","view"}:
            raise LivingCompileError("RSS_LIVE_PREVIEW_HANDLE_DOMAIN")
        state,authored=self._authored({k:v for k,v in body.items() if k!="view"})
        cameras=state["virtual_camera"]
        cameras=cameras if isinstance(cameras,(list,tuple)) else [cameras]
        view=body["view"]
        if type(view) is not int or not 0<=view<len(cameras):
            raise LivingCompileError("RSS_LIVE_PREVIEW_HANDLE_VIEW")
        camera=qualify_camera_v3(cameras[view],view_id=f"V{view}",view_index=view)
        rig=state["rig"]
        world=control_world_transforms_v1(rig,authored)
        translations={c.canonical_control_id:c.translation for c in authored}
        # Orthographic drag plane through the existing world-space control.
        # Parent transform is pp + pr @ ((rest + local translation - parent_rest) * ps).
        # Invert exactly that linear map; never move the deform joint directly.
        pixel=2.*camera.half_extent/camera.resolution
        axes=np.stack((np.asarray(camera.right)*pixel,-np.asarray(camera.screen_up)*pixel),axis=1)
        handles=[]
        for c in rig.controls:
            cid=c.canonical_control_id
            p,_,_=world[cid]
            q=project_points_xyz_v3(np.asarray(p)[None,:],camera)[0]
            if not (q[2]>0 and 0<=q[0]<=camera.resolution and 0<=q[1]<=camera.resolution):
                continue
            parent=c.parent_canonical_control_id
            if parent is None:
                local_axes=axes
            else:
                _,pr,ps=world[parent]
                if not np.isfinite(ps).all() or np.any(ps<=1.e-8):continue
                local_axes=(pr.T@axes)/ps[:,None]
            if not np.isfinite(local_axes).all():continue
            handles.append({"id":cid,"xy":q[:2].tolist(),"depth":float(q[2]),
                            "translation":list(translations.get(cid,(0.,0.,0.))),
                            "local_per_pixel":local_axes.tolist()})
        return 200,{"schema":"RSS_LIVE_SCREEN_PLANE_HANDLES_V1","frame":body["frame"],
                    "view":view,"resolution":camera.resolution,
                    "handles":handles,"product_revision_minted":False},"application/json"
