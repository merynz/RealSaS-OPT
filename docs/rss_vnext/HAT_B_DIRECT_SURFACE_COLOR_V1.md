# Hat B — camera-independent source color candidate V1

The multi-view worker and its sealed output are unchanged. Direct sampling is
an additional derivative, not a replacement for camera/ray supervision.

## Real witness

Assassins Dance, scope 045396db5e24f520f0f0, native reference pose.
Direct source sampler commit f2ee94d442232f90d97566076b604ea07ed8eece.
Input sealed eight-view candidate artifact:
58eb270678fab6e5996374636df84077542d888967f09fc3fdbd8a5a42a9f3fd.
Direct output artifact:
5ca27ee46ab485839f4adbadf800bc000b7e0b96b20aa9730abed9d2f3c9fd31.

- 22,349 selected source faces; all supported and nondegenerate in this sample.
- 65,536 deterministic interior queries; one per face first, then area-weighted
  additional queries. 1,012 more distinct faces than eight-view candidate.
- At all 65,536 preexisting witness addresses, independent direct sampling
  matches linear RGB exactly and preserves material ID.
- Exact FP32 conflicts in union of sampled witness and direct points: 0.
- Frame transport max error 2.979e-8; numeric display frame only.
- Local CPU tests: 5 passed. Remote blob verified against tested local file.
- Teacher admission, model batch binding and training started remain false.

## Near-surface diagnostic (not a qualification)

On the union of 65,536 direct queries and 65,536 existing multi-view queries,
find for each direct query the nearest sample with a different material ID
using per-material scipy.spatial.cKDTree. Measure max-channel absolute
linear RGB difference. Nine materials; minimum cross-material sample
distance 0.00019663084 in normalized display-frame units.

| radius | direct queries with nearest distinct material in radius | of those, RGB delta >= 0.1 |
|---:|---:|---:|
| 1e-5 | 0 | 0 |
| 1e-4 | 0 | 0 |
| 1e-3 | 320 | 186 |
| 1e-2 | 15525 | 7113 |

These are sample-neighbour statistics, not intersecting-surface counts.
They may include legitimate material boundaries; same-material texture
discontinuities and unobserved near-coincident surfaces remain unresolved.
Do not mask from an arbitrary distance threshold or issue coordinate-field
qualification from this diagnostic.

## Policy

Keep source view witnesses, direct surface color, generated 6-view
conditioning and render-domain targets distinct. No source teacher enters
model observation conditioning. The direct candidate still requires a pinned
multi-view witness for V1 cross-check, and the material policy remains V1
opaque / constant or explicit bilinear-repeat source texture only.
No facial articulation in V1. Upper/lower native cameras remain a separate
potential render family; canonical Y-up and six generated view ABI unchanged.
Full First97 run, independent frame/address admission, C/E loss integration,
UV bake and deterministic presentation shader are not completed.
