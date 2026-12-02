# Native Stage B reference / Factory closure increment — 2026-12-02

Status: RESEARCH_BOOTSTRAP_NOT_QUALIFIED. Factory freeze=false, teacher admission=false,
product release=false. Starting point 83b52b525e0deab5bcb8cf7f8062aacb74375ee7.
Reference source: hyz317/StdGEN f1b0c822689dc2539c774bb73090a67c66e2e766,
infer_multiview.py and multiview/pipeline_multiclass.py. Original general-purpose
Era3D ancestor: pengHTYX/MacLab-Era3D-512-6view, published UNet config and
model_index.json. The separately published ortho variant is a candidate,
not verified against the original general checkpoint in this increment.

## Governing rule
Reference mechanism is the baseline, deviation needs an actual product/data reason
or measured failure. Never replace the native graph with an approximate residual
or reinterpret a model choice silently. Factory and the architecture are developed
together: distinguish native information retained from model-specific supervision.
Do not begin serial actor standardization until the joint contract is frozen.

## Implemented
- Actual upstream native UNet and multiclass pipeline, external pinned code and fixed
  prompt blobs, local snapshot inventory/hash, independently reviewed rights receipt.
- Strict native configuration and UNet key admission; exact 8 input/4 output,
  self_rowwise, sparse multiview and joint modality graph. No MVAdapter fallback.
- Actual upstream sampling call (40 DDIM steps, CFG3, eta1, three levels).
  NORMAL-major then RGB-major flattening; output restored to separate RGB/normal banks.
  The semantic one-hot vector occupies the second 1024 dimensions of class conditioning
  in the upstream code; it is not the old SDXL learned context token.
- Native Factory source bank binds all three level receipts, source actor, canonical state,
  appearance and semantic selection, same six camera order, exact render tensor hashes,
  and complete validity. Legacy SDXL time_ids and Plucker controls are not required.
  No generated prediction is admitted as source truth. Preserve the actual camera
  parameters and native render convention; the exact preprocessing/camera policy is OPEN.
- Four CPU regression tests added for modality packing, config drift, rights HOLD,
  and source bank integrity. Tests have NOT been executed in this increment.

## Explicit open items
- StdGEN's complete multiclass training recipe is not published. Era3D training
  code is available, but its pose regression, image noise embedding, conditioning dropout,
  SNR weighting, optimizer/EMA and scheduler must be reconciled with the StdGEN
  multiclass adaptation before a native training path is qualified. The ancestor alone
  is not trained for the three semantic levels. Current sampler is diagnostic only.
- The general checkpoint includes elevation/focal regression; the separately released
  ortho checkpoint removes these modules. Do not silently strip them, guess the
  original StdGEN training ancestor variant, or substitute anime task weights.
- Era3D GitHub README declares AGPL-3.0 including downstream pretrained model use;
  the HF model card labels weights Apache-2.0. Independent rights review is mandatory
  before product use. No upstream code or weights copied to the repository.
- Native class/module dependency and full component checkpoint compatibility,
  prompt tensor deserialization, GPU/xformers, actual 512/768/1024 sizes, native
  preprocessing, full task optimizer and Stage A->B->C integration unverified.
  General checkpoint native 512 graph must not be confused with a trained
  1024 multiclass checkpoint.
- StdGEN++ paper describes dual branch LoRA, coarse-to-fine extraction, hole loss
  and facial texture decomposition. Full public code not located. Preserve the
  stated mechanisms; mark paper-derived implementations separately. Hole-loss
  target sign notation vs BCE target domain remains ambiguous; do not silently
  pick an interpretation or apply to genuine open surface boundaries.
- SDF/UDF choice remains OPEN; no component authority removed. The existing P0
  sparse scope path remains available but not presumed necessary for all actors.
- No actor standardization or data admission, no main merge, no Actions run.
  Container repository checkout failed due to DNS; GitHub connector writes verified.
