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

## Support-aware resident texels

Shared native/WebGPU packer retains each active RGBA lane and all five support/conflict bits; inactive color bytes are irrelevant to display sampling and normalized to zero. Immutable archive texture bytes and CPU proof/reference path are unchanged. An 8x8 block uses the smallest of constant, 4-bit palette, 8-bit palette, or sparse support+color storage; page-level dense fallback prevents expansion. Shader address lookup has bounded word loads and no page eviction. Packed bytes and dense baseline are reported separately; browser releases the second packed WASM copy after static upload. This is a GPU residency encoding, not a compressed archive codec or streaming solution. Logical packed residency cap remains 128 MiB (and device limits); transient allocator peaks and hardware decode cost are not qualified.

Isolated local C++ pack/decode test (mirrored implementation, ASan/UBSan): four block modes, odd dimensions, multipage address offsets, tight budget and overflow; 127280 randomized texels verified. Mixed 32x8 synthetic page: 5120 -> 1076 bytes. No real Faputa atlas available; never extrapolate that ratio to real assets. Next: actual native/browser shader conformance, lossless sparse archive transport and capacity-aware admission; do not silently evict pages that might contribute to global depth.

## Independent pose frame blocks (RSPOSE04)

Eight-view canonical f64 storage now supports a separate independent frame-block policy. Each record contains u32 mode, u32 payload length, and exact raw XYZ, byte-run or eight-lane byte-shuffled byte-run payload (strict smallest choice). Stored payload cap 64 MiB; decoded equivalent cap 256 MiB; existing 512 frame and canonical vertex/face caps unchanged. Native and WASM validate all frames and camera projections at admission one at a time; cache only one decoded canonical frame and one projected view. No temporal dependency, no change to mechanics or canonical IDs. Compressed clip bytes remain resident. This is not disk/HTTP range streaming and does not remove whole-archive load or decoded texture limits.

Local isolated Python mirror: all 129 receipt/hash-verified source poses, selected 25904 referenced vertices, 33338 selected faces; source float32 positions promoted to f64, every frame round-tripped byte-identically. Including hypothetical header/faces/cameras: 80599708 -> 43706369 bytes. This source workload exceeds current face cap, has rights hold, and is not a compiled or qualified puppet. No claim of equivalent ratio for true f64 solver results or real runtime timings. No source asset committed. Current CI exercises active product replay, legacy parity, cache bound, local edits and browser worker. Real external clip storage/range reads and integrity-bound chunk addressing are still needed.

## Dense paged address capacity, not dense product admission

The Graphics/source-RGB consumer, global generated donor pass, paged UV producer/transport, virtual camera and native pose serializers, C++ page parser and GL/WASM preview address bounds now accept up to 65536 canonical faces (per-page max 4096, up to 64 pages, existing 65536 vertex cap). Same-H appearance lattice retains 1048576 query cap with existing subdivision selection. TESSA default mesh extraction/raw mesh admission remain unchanged; no claim of larger learned topology support. Existing CAS, decoded texture, resident GPU, archive, tile and hit caps remain unchanged. The active paged Graphics producer and independent replay reject a provably impossible decoded texture budget before UV baking using the same conservative lower bound (18 bytes/texel without generated donor, 25 with, plus 24/face; adaptive minimum 16px nonoverlapping chart, fixed page rectangle otherwise). Lower bound below cap is not acceptance.

Local source geometry receipt hash rechecked: 33338 selected faces, 25904 selected referenced vertices, 64539 native faces. Fixed 32px product plan at 1024px page dimension: 33 pages, at least 814.83 MiB decoded texture with generated donor. Even hypothetical all-16px compact charts: 204.24 MiB with generated, 147.27 MiB without; both exceed 128 MiB decoded preview gate. At 65536 faces corresponding generated lower bounds 1601.50 and 401.50 MiB. No reduction of chart density or quality asserted. Synthetic native stress regression uses intentionally shared UV charts and offscreen filler faces, not real bake or learned topology: parser checks highest face/vertex index 65535 and cross-page depth swap, rejects 65537 faces, GL checks pixels and unknown against CPU. Test added, exact head CI required. Next blocker is sparse/page-local decoded texture representation and bounded residency/loading, rather than another global cap increase.
