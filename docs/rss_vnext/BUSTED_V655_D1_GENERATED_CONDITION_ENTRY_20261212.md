# V65.5 D1 — generated-conditioning boundary and TRELLIS address replay (2026-12-12)

Continuation from 2f0201f481b9d8a1400923f04b322634644504c8
and BUSTED_V655_SLR_INSTANCE_ACTUAL_20261212.md. A/B/C candidate
mechanisms preserved; no previous source court rerun. D1 before
D2 actual upstream and D3 generated decoder. This is not training.

## Actual defects and changes

eab3feb09387a7cffb35d1e54884913e7d2be8d2:
tools/truth_foundry/native_factory_raw_condition_v8.py,
prepare_raw_condition_proposal_candidate_v8 imported TrellisShapeRuntimeV1
from the producer although class is defined in trellis2_shape_runtime_v1.py.
Corrected import, no new owner.

9b964502f3a918ef3fd449c038ce6eb92174b7f7:
models/rss_vnext/material_domain_v1.py record_flow_memory_v1 checks
ANATOMICAL_REFERENCE_V1 path requires one original RGBA and original
token view, no original calibrated camera, six generated priors and
consistent scene/source/camera authority. First original image digest
must still match proposal. SOURCE_BIND_V1 legacy branch unchanged.
Raw and aligned banks and predicted frame token retained; no teacher
extent, topology, joint count or skin as condition input. Existing
production callers must satisfy the single-original policy; full suite
compatibility is not yet verified.

d404fac0bdff4ed58e39dfebccd266a753d7b451:
models/rss_vnext/trellis2_shape_producer_v1.py:
trellis2_latent_grid_map_v1 and verify_trellis2_shape_evidence_v1,
existing producer invokes exact evidence replay. Original and predicted
canonical RGBA bytes, quantized canonical bytes, request budget and
seed, frozen proposal, source revision/manifest, preprocessing digest,
actual resolution/stride and both affine maps checked. Does not
independently attest processed RGB, loaded weights, semantic
registration, latent receptive field, rights or actual quality.
Preserves STRIDE16_CELL_CENTER_IN_UPSTREAM_AABB_TRIAL policy. No change
to raw mesh, no hole fill or remesh, no source target conditioning.
No replacement renderer, codec, model or compiler.

## Local mathematical court

Exact extracted trellis2_latent_grid_map_v1 readback FNV64
7902a539b4108c46, 726 characters, matches locally executed function.
Torch CPU FP64, independent direct cell-center calculation and inverse
affine for 8192 addresses each, seeded random with replacement;
not a coverage census of every grid cell. Explicit nontrivial
positive-determinant affine, not learned actor alignment.

| Grid | Address observations | Max coordinate abs error | Max recovered grid-index abs error |
|---|---:|---:|---:|
| 32 | 8192 | 3.3306690738754696e-16 | 7.105427357601002e-15 |
| 64 | 8192 | 3.3306690738754696e-16 | 2.1316282072803006e-14 |
| 96 | 8192 | 4.440892098500626e-16 | 2.842170943040401e-14 |

6 invalid maps rejected (resolution 0, bool resolution, reflected
frame, singular/homogeneous-invalid frame, trainable frame, NaN).
Local GRID_MATH.json SHA256
25091167cdc3cebea94dfbff5ae162e52f7a79c19093a9eea9c41c72f9674527.
Empirical cross-model alignment remains open: the mesh_to_a map is
an explicit caller input, not a learned or independently verified
TRELLIS/IRIS registration. Do not infer correctness from invertibility.

## Targeted CPU court (pending user execution)

032b663241e7a5bf3b1d094eabfe2974afe4b1ec adds
tests/models/test_rss_vnext_v655_d1_generated_condition_v1.py:
stride-grid reference, rehashed grid corruption and evidence mutation,
actual raw proposal import guard, real tiny unified model H -> record
memory with native camera basis and synthetic prior tensors. Test
vision encoder is the existing patch test encoder; no DINO, real
Stage A/B sampler or actual TRELLIS inference. Original-only token
isolation, prior sensitivity, five raw banks plus four aligned banks
and one frame token, inverse/plane addresses, source provenance
mutations and dual bank budget. No optimizer.
Local BUSTED_V655_D1_GENERATED_CONDITION_CPU.ipynb SHA256
80311936177ee4a3108d5fceaa961c087fd6d919106865d731a46a28db453285
pins exact test commit above and existing actual actor front RGBA
MyDrive/BUSTED_V655_VROID_F07_F04_F05_COURT/20261212T121022345500Z/
4522828981943316565/L0/V0.png
Drive 1d2endRRidMseba2EgLZUSA3QjL2myzXQ SHA256
f3c5268dffda5424fca8f83692eaa8362972a508670444e23bea4998f5ea31fa.
Image is a diagnostic original only; no other views or native
geometry read. Notebook syntax and schema verified locally, not run.
Full repo checkout locally blocked by DNS. No CI triggered.
Fresh CPU Colab; outputs MyDrive/BUSTED_V655_D1_GENERATED_CONDITION_COURT/<run>.
Run new test file, existing record_condition and raw_condition tests,
and previously only isolated instance-binding tests on exact repo.
Record PASS or explicit HOLD, not automatically admit.

## Next action / open gates
1. Read D1 CPU status and PYTEST.log; fix actual owner defects. Do
   not claim H execution success before actual run.
2. D2: locate independently pinned TRELLIS.2 official local snapshot,
   runtime dependency/CUDA environment, suitable GPU and qualified
   A/B artifact availability. Drive name search TRELLIS returned
   no results, not proof that no checkpoint exists. Prior source
   render is not predicted A. If only direct-original diagnostic
   inference is possible, label separately and do not mint A/B or
   product execution receipt. Measure actual shape and registration
   across different actors, inspect visually and mathematically.
   Check GPU feasibility before expensive weight download.
3. D3: generated H/G/P to TESSA record, structure and free latent
   execution; actual model quality vs untrained plumbing distinct.
   Keep native D/native Z, native D/sampled Z, sampled D/sampled Z
   experiments independent. No target geometry/graph copied into
   generated inference. Do not hide free structure failure with
   proposal recovery.
4. E generated native runtime, F integrated Factory, G real
   model F/B and mini overfit (Pieta + Knight + one distinct actor).
   Stage C E2/E3 actual model ablation remains open, do not activate
   E3 by default. VAL not TRAIN; no teacher/training/merge.
