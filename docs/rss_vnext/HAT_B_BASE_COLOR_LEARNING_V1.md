# Hat B — native base-color learning V1 integration boundary

Base: b57702e50c29216b5b36fd43cd2f1d9f061957d3.
This is an opt-in objective module, not an activated training phase.

## Scope

- SurfaceBaseColorProjectionV1: LayerNorm(H) + Linear(H,3), sigmoid produces straight linear RGB.
- Existing Graphics 5-channel ABI and material opacity remain unchanged.
- Target schema: FP32 query_xyz, barycentric, rgb_linear [1,Q,3];
  int64 native_face/material_id [1,Q]; bool valid [1,Q]; Q <= 65536.
- Model observation encoding occurs before loss; native coordinates are loss-only.
- Launcher-owned registry must bind exact tensor digests, stage, source scope,
  source asset, native receipt, replay artifact, frame, rights and coordinate
  address qualifications, observation binding and generation checkpoint.
- Missing target or empty qualified mask skips loss; unqualified supplied
  target fails closed. No new checkpoint or global admission is issued.
- Coordinate query FP32 including triplane sampling (carrier cast to FP32
  retains gradient). Full IRIS CUDA/AMP integration test remains pending.

## Real-data precision witness

Assassins Dance scope 045396db5e24f520f0f0, AZ000, native reference pose,
573774 replay-valid hits; base color artifact SHA256
15ef27ffebaef12871e43ed66d9b151306ab78f46884ebef18b6ee36a154ded4.
Computed barycentric native reference points from indexed triangles, then
applied camera display center/scale. Display frame is a numeric candidate,
NOT independent canonical/rest qualification. Compared unique coordinate
groups after quantization (RGB conflict > 5e-5 linear, max channel range).

| Coordinates | Unique groups | Duplicate groups | Conflicting groups | Conflicting hits | Max RGB range |
|---|---:|---:|---:|---:|---:|
| FP32 | 573774 | 0 | 0 | 0 | 0 |
| FP16 | 573370 | 404 | 375 | 750 | 1 |
| BF16 | 523893 | 45352 | 42700 | 89873 | 1 |

Exact equality within one view is not a proof of global coordinate-field
compatibility, near-surface separation, hidden texel coverage or canonical
pose validity. Do not activate candidate targets from this witness.

## Integration handoff to Hat A

Shared seams intentionally not edited yet:
- contracts.py / unified_character_model.py: optional versioned projection
  registered before optimizer creation; historical configuration and
  checkpoint digest migration must be explicit.
- Stage C S-LRM driver: call objective after observation-only encoding using
  same scene_triplanes; add weighted loss and receipt registry, not teacher
  as observation; preserve existing RGB/normal/depth/alpha/semantic.
- Stage E structural trainer: canonical qualified native targets; same H,
  no direct gradient to old RGB, AXIS or MIRA from this objective. Update
  product_seeded_phase_ownership_v1 and checkpoint/optimizer receipts.
- Stage D and A/B diffusion: no base-color loss in first version.
- Existing structural training can proceed when independently admitted,
  without appearance targets. No global training admission change.

Local CPU tests: 10 passed on Torch 2.10.0+cpu using mock shared-H query,
including missing/empty masks, receipt drift, target gradient refusal,
C/E projection gradient and isolated head gradients, optimizer ownership
and BF16 carrier / FP32 coordinate path. No full model or Actions suite run.

Next: qualified frame and address binder using native face+barycentric,
coverage across all actors, then coordinated Stage C/E activation and full
model gradient/checkpoint regression. No shader/UV bake migration yet.
