# Hat B -> Hat A: native Stage A/B training input handoff

Scope: first working training, not appearance research or renderer development.
A reference HEAD: 82dc6f41ba3f585860e51b7ebaad17b7cd536e67.
B implementation HEAD preceding this document: b8ddda6393d662ae4872e2e14b6fe14c7cc74f88.
Neither shared closure, A, nor main was modified or merged.

## Training choice
New A/B backbone: cagliostrolab/animagine-xl-4.0 at
2b7c1b397761bf5bd3cc42e5b39ec99314a75a96; actual SDXL Diffusers weights.
Use select_product_pretrained_pin_v1, then existing A LoRA and B native
MV-Adapter loaders. No silent legacy-base fallback for the product launch.
tools/truth_foundry/fetch_product_diffusion_backbone_v1.py acquires and
checks the revision-pinned weights. Actual model acquisition/forward and
independent license review are still required. Existing DINO/CLIP and
native VAE/adapter pins remain separate. Do not claim dual-reference
RGB+normal task weights trained before optimizer updates.

First training render family: FLAT_UNLIT -> FLAT_UNLIT. Existing beauty may
enter only via independently reviewed same-family source/target receipts.
No PBR -> anime conversion. Native default reference pose is a candidate,
not automatically an independently reviewed canonical pose.

## Numeric population materialization

Run from the merged repository root, in the existing training preparation
environment, without rerunning native teachers:
```bash
python -m tools.truth_foundry.first97_stageab_render_batch_v1 \
  --manifest "$DRIVE/BUSTED_FIRST97_SCOPE_UNION_V1/MANIFEST.json" \
  --native-root "$DRIVE/BUSTED_FIRST97_NATIVE_TRUTH_v1" \
  --baseline "$DRIVE/BUSTED_FIRST97_NATIVE_TEACHER_EXECUTION_ec312c9_fd1fe0e1975a/native_teachers" \
  --recovery "$DRIVE/BUSTED_FIRST97_NATIVE_TEACHER_HOLD_RECOVERY_bc95426_e988c2e5ce33/recovered_families" \
  --output "$DRIVE/BUSTED_FIRST97_STAGEAB_RENDER_CANDIDATES_V1" --all
```
Use one worker per output root. The 98 scopes/97 sources remain unchanged.
B reuses six existing unlit RGBA + geometric normals + alpha and exact camera
transport. A samples one actual clip pose, uses the same unlit material
family and existing first-hit rasterizer. No source pose/camera metadata
conditions Stage A. Current A restriction: opaque double-sided, in-frame
poses and exact rest ownership replay. B may succeed independently of A.
Holds are sealed, not converted to all-true labels. New root if retrying
with a changed operator. No independent qualification issued by the worker.

## Actual numeric package
First actor Assassins Dance, scope 045396db5e24f520f0f0:
- Native manifest SHA: 1bdcda9b6532bc8844f497e5317b394a0188b2e35fa5490975e560476a405e23.
- Native receipt: c69b72ccf2ae90bd0ddee95b28aa5626d97b5980f40e7e9c407a9d75b54efcd3.
- Canonical frame: b31b1d66de2add93c02b4431351ab9c22e4cbf15afd81fb4e20709036c6b2c71.
- A actual clip=0, chunk=40, row=1; time 0.3335937447845936 seconds.
- A report: 9fa831b445823cd3687654f3a3a070631967d8b9283375d7e9ecb2b904a2d14d.
- B report: e030f1ab0cc6e9de9f32f6f4f9dac8bcf57f7f2a4597d567618e3fa19cd0afc8.
- A archive: 760697b4db10718d13985f9993b263b4913f1d87b98d64366afb63d69693a80d.
- B archive: 4e1a15eaf4f0a1b203e6b9a3b59637a5e1c982cbc3e5be0a3fdc99da8936b726.
- Actor seal: ba06d417cabecac3c5fa38b6f5644006844381d843a309524719fb67babb2d03.
- A/B canonical RGBA and corresponding validity masks exactly equal.
- Six B cameras, 1024px, 0 alpha quantization error, geometric normal
  max component difference <3e-8. A rest face ownership exact both views,
  max RGB u8 difference 1. Both trainer masks are entirely false.
- Local reproduction used identical repository A/B worker and material
  sampler code with the extracted existing rasterize function (not the
  entire compiler module import graph). Re-running the sealed worker
  reused the exact result. 1/98 measured here, NOT a completed corpus.
- Numeric package exported in conversation as
  BUSTED_FIRST97_STAGEAB_ASSASSINS_DANCE_CANDIDATE.zip (not uploaded to
  the user's Drive). SHA256 0eb763382c882f733fa6e33ef9dad5e0119df1149e6bd7ca0dc1e1ec294ab450.

## Existing model batch and ownership
product_native_stageab_batch_binding_v1.py binds independently reviewed
Stage A disk package to frozen DINO tokens, canonical RGBA, target masks,
pose query and text conditioning; B to canonical RGBA, RGB, normal, alpha,
pixel masks, FP32 virtual camera bank and controls. Existing stage court
checks exact tensor bytes. Animagine adds the previously unbound
conditioning hashes (A text and token validity, A/B time IDs).
No review or tensor registry is self-issued. Actual frozen encoder outputs
and independently reviewed mask/registry remain required for real batches.

Before common model construction set surface_base_color_enabled=True.
Head registered as graphics_base_color, initially frozen. Keep existing
graphics_channels=5, no independent H or encoder. A and B changes overlap
exactly contracts.py, unified_character_model.py, inference_checkpoint_v1.py
(as compared to P0 closure b57702e50c29216b5b36fd43cd2f1d9f061957d3).
Keep A's refined AXIS configuration and B's opt-in head plus chronological
checkpoint defaults. B also updates architecture_digest and config sidecar /
inference receipt consistency, and the A/B trainer/source court.
No native geometry, rig, skin, SLR or component teacher identity changed.

## Regression and blockers
Learning court at a7694ba: 79 passed, 19 warnings, run 46478112911.
New population entrypoint locally exercised on first actual scope and
resumed; not part of that prior full CI. Need combined A+B regression.

Remaining gates, do not mark complete:
1. Finish numeric A/B population on admitted TRAIN subset, no additional
   visual study. The appearance compact worker currently has only a partial
   Drive population (41 actor folders at last check).
2. Independent source rights, canonical pose/frame, appearance family
   and pixel-mask reviews; exact cohort manifest and real encoder tensor
   receipts; actual Animagine/MV/VAE/DINO weights in training environment.
3. C/E base-color qualification and loss/optimizer ownership integration
   remain pending; registered head alone is not an active objective.
4. Combined A+B court, GPU admission and real optimizer step.
Training_started=false. No merged or production-qualified release claim.


## Update: C/E appearance training integration

Implementation HEAD c0ff4725f671293ccce8382931b22c3902f587f2.
New `surface_base_color_phase_v1.BaseColorPhaseV1` snapshots the independently
qualified loss registry and weight, binds the live observation, manifest,
generation checkpoint, scope/source/native receipt identity, checks fresh
optimizer ownership and per-batch gradient reachability. Disabled path keeps
prior objective policy digest; a missing optional teacher is not a zero RGB label.

- C: RealSaSSLRMBatchV1 receives target/binding/admission key; trainer uses
  the same encoded scene_triplanes and adds weighted L1 after existing losses.
  build_real_pilot_slrm_phase_v1 accepts native_base_color_weight and
  trusted_native_base_color_registry, activates head only before fresh AdamW.
  Active target requires paired original two-source product conditioning.
  Independent render row must carry matching scope and native_receipt_sha256.
- E: same fields on RSSvNextStructuralTrainingBatch, same weighted objective
  on product state, per-microbatch gradient audit and checkpoint policy pin.
  Independent generated conditioning receipt must carry matching scope and
  native_receipt_sha256 in addition to existing source and checkpoint bindings.
  The native source asset must match seeded TESSA source teacher.
  E2-E5 opt-in only; E1 geometry bootstrap remains unchanged. Initially only
  WEIGHTED_SUM (including existing per-microbatch accumulation) is supported
  when this loss is active; nonlinear multitask routing must not silently omit
  this loss. D codec unchanged. Per-asset missing color is allowed, but
  provided unqualified / empty color is rejected.
- No loss registry issuer is added. Do not derive a trusted receipt by
  copying a candidate report's numeric mask. C/E head remains optional/frozen
  until independent review is complete.
- Legacy Stage C synthetic actual shared-model optimizer test passed in
  run 46481084334 (103 passed, one constructor-bypass test fixture failed
  due to missing disabled phase initialization). The fixture is updated.
  Current combined C/E court run 46481809140; check actual conclusion.
- Exact A/B common paths against shared base are still contracts.py,
  inference_checkpoint_v1.py and unified_character_model.py. B also changes
  training_engine.py; retain these C/E changes in coordinated merge and
  recheck A's current head before merging. No writes to A or main.
- Population preparation and independent reviews, actual pretrained acquisition,
  actual GPU forward/backward and common cohort sealing are still required.
  Appearance notebook had 47 published scope folders at the last check,
  not 47 independently admitted teachers.
