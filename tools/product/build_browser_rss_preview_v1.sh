#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
out="${1:-$root/product/busted_site/static/wasm}"
mkdir -p "$out"
build_target() {
  local environment="$1" filename="$2"
  em++ "$root/runtime/realsas_cpp/src/rss_vnext_browser_preview_v1.cpp" \
  -std=c++17 -O2 -fexceptions --no-entry \
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT="$environment" \
  -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=33554432 -sMAXIMUM_MEMORY=536870912 \
  -sFILESYSTEM=0 -sDISABLE_EXCEPTION_CATCHING=0 \
  '-sEXPORTED_FUNCTIONS=["_malloc","_free","_rss_browser_open","_rss_browser_render","_rss_browser_close","_rss_browser_error","_rss_browser_width","_rss_browser_height","_rss_browser_frames","_rss_browser_views","_rss_browser_rgba","_rss_browser_unknown","_rss_browser_gpu_prepare","_rss_browser_gpu_pose","_rss_browser_gpu_data","_rss_browser_gpu_size","_rss_browser_gpu_opaque","_rss_browser_gpu_dense_texel_bytes","_rss_browser_gpu_release_texels","_rss_browser_gpu_page_count","_rss_browser_gpu_total_texel_bytes","_rss_browser_gpu_page_offset","_rss_browser_gpu_load_page","_rss_browser_clear_live_pose","_rss_browser_set_live_pose"]' \
  '-sEXPORTED_RUNTIME_METHODS=["UTF8ToString"]' \
  -o "$out/$filename.mjs"
}
# Emscripten 3.1.74 emits a top-level Node createRequire import when
# node is included in an ES6 environment list. Never ship that glue to browsers.
build_target worker rss_preview_v1
if [[ "${RSS_BUILD_NODE_REFERENCE:-0}" == 1 ]]; then
  build_target node rss_preview_node_v1
fi
# Reject bare Node imports in the actual deployable glue, not in authored JS.
if grep -Eq "from[[:space:]]*['\"](node:)?(module|fs|path|url)['\"]" "$out/rss_preview_v1.mjs"; then
  echo "RSS_BROWSER_NODE_IMPORT_FORBIDDEN" >&2; exit 1
fi

