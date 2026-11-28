# Graphics runtime capacity acceptance — 2026-11-28

## Qualified regression, not production fit

At head 07a3b3fca3d65900e53a35b03490fd5ca7ff7a10:
- Site court 46188057911: four Node/reference cases and two real Chromium cases passed (software WebGPU adapter and local canonical pointer drag).
- Unified court 46188057835: 1684 passed, 25 skipped; native Mesa GL software conformance 1 passed. Real CUDA and external-source suites remain separately qualified.
- No hardware frame-time or unseen-character admission follows from these tests.

## Real workload preflight

Run `python -m tools.demo.audit_rss_vnext_native_workload_v1 ACTOR_ROOT --clip 0 --resolution 1024 --samples 9 --out LOCAL.json`.
Consumes hash-bound native geometry and complete recorded pose chunks, never modifies inputs, never relabels a native/source mesh as a learned canonical mesh. Diagnostic Y-up camera envelope is not a source-camera witness. Tile candidate count is a bounding-box count, not actual subpixel layer depth. Output remains local; no source assets or rights-held evidence are included in this repository.

Current explicit limits must be checked jointly: 32768 faces, 128 MiB packed resident texels, 64 MiB browser archive, 64 MiB pose transport, device storage binding limits and 32 hits per subpixel. Limits are refusal conditions, not quality targets.

## Capacity work order

1. Pose representation: retain one posed XYZ per canonical vertex in canonical space, derive each virtual projection on demand from qualified camera; do not store eight replicated projected copies. Keep legacy archive reader, version new payload, independently validate projected coordinates and native pixels. No change to rig/skin/attachment authority.
2. Texture representation: separate immutable chart addressing from texel storage. Current five words per texel, per-triangle fixed allocations can exhaust the GPU budget before face limits. Measure support occupancy and preserve source/conflict/generated semantics; consider lossless sparse support storage and page residency before introducing lossy quantization. Cross-page depth must stay global. Never clamp or silently evict a contributing page.
3. Dense mesh admission: only increase resource caps after bounded allocation and overflow tests. Actual source topology count is workload evidence, not a required learned topology. Do not decimate or change canonical address semantics to make a benchmark pass.
4. Benchmark a locally supplied valid new-format archive on real hardware, measure varied poses and yaw (not repeated identical pose only), separate loading, solver, projection/binning, upload, dispatch/status and canvas presentation. Record device/browser/driver, resolution, memory, p50/p95 and rejected frames. Software CI remains conformance only.

Until a real product-bound archive and physical GPU are available, this court cannot report final product acceptance or 60 FPS.
