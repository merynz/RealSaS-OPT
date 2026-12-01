# Factory × Stage B / S-LRM contract closure increment

Status: REVIEW_CANDIDATE_NOT_FROZEN. Dispatch=false, teacher_admission=false.
Base: c0d52dfc4149a3dab97f89c37cd11ba8d805666e. Reference: hyz317/StdGEN f1b0c822689dc2539c774bb73090a67c66e2e766.

## Source records (not network caches)
- Preserve native actor/face/corner addresses, native material/UV, evaluated canonical state and source/rights hashes. Semantic selection uses verified face/instance ownership, not mesh/primitive names. UNKNOWN is neither background nor absent.
- For each selected keep-set, same canonical state and camera bank, record ordered view IDs, intrinsics/extrinsics, projection, crop/fit, image dimensions, row-major per-view layout, RGB composite convention, straight RGB/material opacity/coverage separately, world normal convention and first-hit metric depth, source face ID and validity per objective. Do not invent missing hidden surfaces. Distinguish absent role from unresolved role and unsupported alpha.
- Stage B reference uses one canonical front, six views, joint RGB+normal generation, three level-conditioned outputs. Upstream pipeline_multiclass.py 554–653: independent level loop, common initial latent, class target vector, image latent concatenation, CFG. Existing MV-Adapter path has two references and independent six-view groups per modality; cross-domain attention and level conditioning are not proven equivalent. Main Stage B migration remains open.
- Stage C input in upstream infer_slrm.py 109–126, 175–198: six level0 RGB images resized 320x320, camera16. Normal predictions used for refinement, not source GT. Preserve actual camera projection and ordering when adapting to camera13; no invented equivalence.
- S-LRM Eq 4–11 uses shared field, NeRF full then selective semantic rendering, then semantic equivalent SDF + mesh raster. Existing realsas_joint_slrm_render_v1.py and realsas_slrm_training_driver_v1.py remain owners; no duplicate architecture.
- Stage C LPIPS input must be a real ordered raster, not arbitrary ray microbatch. New NeRF receipt includes lpips_image_hw=[H,W]. Stage3 uses receipt-pinned stage3_hw and actual camera count. Partial RGB: identical neutral white substitute in both inputs, no gradient on invalid pixels, exclude fully unknown images; full qualified images remain exact ordinary LPIPS. This is a masked-input adaptation, NOT proof of equivalence to unmasked perceptual loss or source authority for invalid RGB.
- Open: all-role Stage2/3 admission, exact semantic field/selection, signed vs open mesh extraction, smooth vs geometric normals, raster parity, Stage B level/diffusion/attention, original single-image consumer migration. No model qualification, no freeze or worker dispatch from this increment.

## Evidence and limitations
Three local CPU operator tests (convolution proxy, not pretrained LPIPS) passed. Repo tests added but not executed here. Real GPU and whole-repo regression pending. No raw source bytes copied into Git.
