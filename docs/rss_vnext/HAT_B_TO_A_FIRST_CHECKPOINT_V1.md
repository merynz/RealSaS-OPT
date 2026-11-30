# Hat B -> Hat A: first shared checkpoint / appearance handoff

Reference A head inspected: 05386c970bf39e4b2369fffc4cab6e0d615fc589.
No writes to A, shared P0 closure or main. CPU and GPU appearance courts passed
at their respective earlier heads 003b006 and 96ccc2e. They are not a current
full-model admission or physical-GPU performance proof.

## Before first common checkpoint

On the merged, independently verified architecture, explicitly set
`dataclasses.replace(cfg, surface_base_color_enabled=True)` before model
construction and before any optimizer construction. Do not add this module
to a live optimizer. Registered name: `graphics_base_color`. It is the
existing SurfaceBaseColorProjectionV1 (LayerNorm + Linear(h,3)), consumes
only shared H, has no independent encoder, and starts frozen. The existing
five-channel graphics, opacity, AXIS/MIRA and conditioning ABI remain distinct.
Do not unfreeze until the corresponding stage objective is admitted.
The default false preserves the old state_dict layout. Structural/SLRM
architecture_digest drops ONLY the new false key to preserve the earlier
digest, while enabled config hashes differently.

B changes contracts.py, unified_character_model.py, training_engine.py,
inference_checkpoint_v1.py. A also changed the first two and inference
checkpoint historical defaults. Resolve in a coordinated merge: preserve
A's axis_coordinate_policy / axis_root_policy fields and implementation,
append B's opt-in field/validation, register at the end of model __init__,
and prepend surface_base_color_enabled=False to A's chronological missing-key
list before its axis additions. If B-only checkpoints are ever released,
their distinct config key set needs explicit historical handling; none
are released by this work. Do not remove the A axis policies from the
architecture digest. Other config serialization consumers still need
combined-head audit. Do not claim migration of a live training optimizer.

## Qualification before activation

`native_base_color_materialized_binding_v1.bind_materialized_base_color_v1`
requires two independently issued registries:
- Materialized review, keyed by actor scope, source, dataset manifest,
  native receipt, canonical frame and exact candidate report/NPZ hashes.
  Independent rights/frame/address qualification hashes and explicit
  loss-only reviewed-mask .npy SHA256 required.
- Stage objective row (C_SLRM or E_STRUCTURAL) with live conditioning/source
  and generation-checkpoint identity and all six exact target tensor hashes.

No review is issued by the loader. Numeric candidate trainer mask must be
all false, reviewed mask must be a nonempty subset of numeric candidates;
exact FP32 RGB conflicts among selected rows are rejected. Near-surface
compatibility is not derived from exact collision checks alone. No source
RGB, UV address or teacher coordinates enter input conditioning; the target
is loss-only. Real pilot direct files without trusted review all reject.

Local binding tests: 11 passed, matching remote module/test blobs.
Registration regression is added; actual unified-model CI still required.
Remaining: independent coordinate-field/appearance review issuance,
stage C/E live binding, phase-specific gradient and optimizer ownership,
checkpoint-pinned objective policy, full merged-head regression. A can
complete structural admission meanwhile. Never mark appearance admission
or training started merely because the corpus worker is running.
