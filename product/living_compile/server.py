from __future__ import annotations

import argparse
import json
import mimetypes
import posixpath
import urllib.parse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .authoring import save_user_layer
from .common import Json, LivingCompileError, bundle_path, finite, load_product, load_proof, within
from .runtime import runtime_clips, runtime_frame
from .scene import build_scene


def _qualified_original_native_path(root: Path) -> Path:
    """Export authority applies to path references AND raw .rss blob reads.

    Only existing source-bound PASS packages may be referenced; user-edited
    layers are never silently treated as a newly qualified ProductRevision.
    This is not native byte/ABI identity qualification.
    """
    layers = root.parent / f"{root.name}.user" / "layers"
    if layers.is_symlink() or (layers.is_dir() and any(layers.glob("*.json"))):
        raise LivingCompileError("EXPORT_USER_EDITS_REQUIRE_COMPILER_REQUALIFICATION")
    product = load_product(root)
    proof = load_proof(root, product)
    if proof.get("overall_status") != "PASS":
        raise LivingCompileError("EXPORT_PRODUCT_PROOF_PASS_REQUIRED")
    native = within(root, "native/realsas_runtime.rss")
    if not native.is_file():
        raise LivingCompileError("proof-gated native .rss package is not present in this output root")
    return native


@dataclass
class LivingCompileApplication:
    static_root: Path

    @classmethod
    def default(cls) -> "LivingCompileApplication":
        return cls(Path(__file__).resolve().parent / "static")

    def static_bytes(self, request_path: str) -> tuple[bytes, str]:
        if request_path == "/":
            relative = "index.html"
        else:
            relative = posixpath.normpath(request_path.lstrip("/"))
            if relative.startswith("../"):
                raise LivingCompileError("unsafe static path")
        path = within(self.static_root, relative)
        if not path.is_file():
            raise LivingCompileError(f"static asset not found: {relative}")
        # ES module and WebAssembly MIME types must not depend on host
        # /etc/mime.types or registry configuration.
        mime = {".js": "text/javascript", ".mjs": "text/javascript",
                ".wasm": "application/wasm"}.get(path.suffix.lower())
        return path.read_bytes(), mime or mimetypes.guess_type(path.name)[0] or "application/octet-stream"

    def dispatch(self, method: str, target: str, body: Json | None = None) -> tuple[int, Json | bytes, str]:
        parsed = urllib.parse.urlparse(target)
        query = urllib.parse.parse_qs(parsed.query)
        if method == "GET" and (parsed.path == "/" or parsed.path.startswith("/static/")):
            data, content_type = self.static_bytes("/" if parsed.path == "/" else parsed.path[len("/static"):])
            return 200, data, content_type
        if method == "GET" and parsed.path == "/api/living/scene":
            return 200, build_scene(bundle_path((query.get("bundle") or [None])[0])), "application/json"
        if method == "GET" and parsed.path == "/api/runtime/clips":
            return 200, runtime_clips(bundle_path((query.get("bundle") or [None])[0])), "application/json"
        if method == "GET" and parsed.path == "/api/runtime/frame":
            root = bundle_path((query.get("bundle") or [None])[0])
            clip = (query.get("clip") or [""])[0]
            t = finite((query.get("time") or [0.0])[0], field="time")
            return 200, runtime_frame(root, clip, t), "application/json"
        if method == "GET" and parsed.path == "/api/blob":
            root = bundle_path((query.get("bundle") or [None])[0])
            rel = (query.get("path") or [""])[0]
            path = within(root, rel)
            # The generic asset endpoint must not bypass the product export gate.
            # Resolve aliases/symlinks first; any RSS is either the exact
            # qualified original package or rejected as undeclared.
            if path.suffix.lower() == ".rss":
                native = _qualified_original_native_path(root)
                if path != native:
                    raise LivingCompileError("EXPORT_UNDECLARED_RSS_BLOB_FORBIDDEN")
            if not path.is_file():
                raise LivingCompileError(f"bundle asset not found: {rel}")
            return 200, path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if method == "POST" and parsed.path == "/api/living/edit-layer":
            if not isinstance(body, dict):
                raise LivingCompileError("JSON request body required")
            return 200, save_user_layer(bundle_path(body.get("bundle")), body), "application/json"
        if method == "POST" and parsed.path == "/api/export":
            if not isinstance(body, dict):
                raise LivingCompileError("JSON request body required")
            root = bundle_path(body.get("bundle"))
            native = _qualified_original_native_path(root)
            return 200, {"schema_version": "RealSaS.LivingCompileExportRef.v1", "package_path": str(native), "authority": "EXISTING_PROOF_GATED_NATIVE_RUNTIME"}, "application/json"
        if method == "GET" and parsed.path == "/api/project":
            return 200, {
                "schema_version": "RealSaS.ProductStudioCapabilities.v1",
                "product_name": "RealSaS Studio",
                "mode": "OPEN_EXISTING_COMPILED_CHARACTER",
                "compile_available": False,
                "compile_blocker": "PRODUCTREVISION_MODELRELEASE_INFERENCE_BINDING_OPEN",
                "stages": ["INPUT", "SHAPE", "MESH", "RIG", "SKIN", "GRAPHICS", "ANIMATION", "PROOF"],
                "latency_targets": {
                    "preview_seconds_max": 30,
                    "market_bar_full_compile_seconds_max": 180,
                    "canonical_goal_full_compile_seconds_max": 60,
                },
                "authority": {
                    "existing_bundle_inspection": True,
                    "user_edits_require_requalification": True,
                    "runtime_preview_requires_proof_pass": True,
                    "compile_from_ui": False,
                },
            }, "application/json"
        if method == "POST" and parsed.path in {"/api/input/upload", "/api/project", "/api/compile/start", "/api/compile"}:
            raise LivingCompileError("compile-from-UI is not yet bound to the production inference graph; open an existing compiled character instead")
        if method == "GET" and parsed.path == "/api/compile/status":
            raise LivingCompileError("no UI-owned compile job exists; production inference orchestration is not bound yet")
        raise LivingCompileError(f"unsupported route: {method} {parsed.path}")


def make_handler(app: LivingCompileApplication):
    class Handler(BaseHTTPRequestHandler):
        server_version = "RealSaSStudio/1"

        def _handle(self) -> None:
            try:
                body = None
                if urllib.parse.urlsplit(self.path).path.startswith("/api/native-mechanics-preview/"):
                    # Local authoring API is never a cross-origin endpoint.
                    host = str(self.headers.get("Host") or "")
                    parsed_host = urllib.parse.urlsplit("http://" + host)
                    if (parsed_host.hostname not in ("127.0.0.1", "localhost", "::1")
                        or parsed_host.username or parsed_host.password
                        or parsed_host.path or parsed_host.query or parsed_host.fragment
                        or str(self.headers.get("Origin") or "") != "http://" + host
                        or self.headers.get_content_type() != "application/json"
                        or self.client_address[0] not in ("127.0.0.1","::1")):
                        raise LivingCompileError("RSS_LIVE_PREVIEW_LOOPBACK_ORIGIN_REQUIRED")
                if self.command in {"POST", "PUT", "PATCH"}:
                    length = int(self.headers.get("Content-Length") or 0)
                    if length < 0 or length > 8 * 1024 * 1024:
                        raise LivingCompileError("request body exceeds 8 MiB")
                    raw = self.rfile.read(length) if length else b""
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                status, payload, content_type = app.dispatch(self.command, self.path, body)
            except LivingCompileError as exc:
                status, payload, content_type = 400, {"error": type(exc).__name__, "message": str(exc)}, "application/json"
            except Exception as exc:
                status, payload, content_type = 500, {"error": type(exc).__name__, "message": str(exc)}, "application/json"
            data = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type + ("; charset=utf-8" if content_type.startswith("text/") or content_type == "application/json" else ""))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            allowed_origin = self._allowed_public_origin()
            if allowed_origin and self.path.startswith("/api/"):
                self.send_header("Access-Control-Allow-Origin", allowed_origin)
                self.send_header("Vary", "Origin")
            self.end_headers(); self.wfile.write(data)

        def _allowed_public_origin(self) -> str | None:
            expected = str(getattr(app, "public_origin", "") or "")
            incoming = str(self.headers.get("Origin") or "")
            return expected if expected and incoming == expected else None

        def do_OPTIONS(self) -> None:
            expected = self._allowed_public_origin()
            if expected is None or not self.path.startswith("/api/"):
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", expected)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Vary", "Origin")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = _handle
        do_POST = _handle

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[realsas-studio] {self.address_string()} - {fmt % args}")

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    app = LivingCompileApplication.default(); server = ThreadingHTTPServer((host, int(port)), make_handler(app))
    print(f"RealSaS Studio: http://{host}:{port}")
    print("Open an existing compiled character bundle. Full compile remains fail-closed until production inference binding is complete.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RealSaS Studio product/editor shell")
    parser.add_argument("--host", default="127.0.0.1"); parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv); serve(args.host, args.port); return 0


if __name__ == "__main__":
    raise SystemExit(main())
