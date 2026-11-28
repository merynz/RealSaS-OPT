#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
out="${1:-$root/product/busted_site/static/wasm}"
mkdir -p "$out"
em++ "$root/runtime/realsas_cpp/src/rss_vnext_browser_preview_v1.cpp" \
  -std=c++17 -O2 -fexceptions --no-entry \
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=worker,node \
  -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=33554432 -sMAXIMUM_MEMORY=536870912 \
  -sFILESYSTEM=0 -sDISABLE_EXCEPTION_CATCHING=0 \
  '-sEXPORTED_FUNCTIONS=["_malloc","_free","_rss_browser_open","_rss_browser_render","_rss_browser_close","_rss_browser_error","_rss_browser_width","_rss_browser_height","_rss_browser_frames","_rss_browser_views","_rss_browser_rgba","_rss_browser_unknown","_rss_browser_gpu_prepare","_rss_browser_gpu_pose","_rss_browser_gpu_data","_rss_browser_gpu_size","_rss_browser_gpu_opaque","_rss_browser_clear_live_pose","_rss_browser_set_live_pose"]' \
  '-sEXPORTED_RUNTIME_METHODS=["UTF8ToString"]' \
  -o "$out/rss_preview_v1.mjs"
