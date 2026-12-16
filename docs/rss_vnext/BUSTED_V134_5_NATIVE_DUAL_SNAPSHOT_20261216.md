# V134.5 — persistent native dual MIRA candidate
Date: 2026-12-16. Parent: V134.4, 2d1a0402ff8202f3165822335166768a49f3deaa.

## Existing owner and boundary
V134's real RSSvNextSkinCoupler now has hard FSQ plus two continuous indexed
latents. The legacy Compiler discrete replay only transports FSQ, so using it
for the dual path would silently discard its learned relation. Keep that path
for its existing historic consumers; do NOT fallback to it for the dual mode.

The actual checked projected graph-first objective exposes the precise native
fit decoder arguments as `native_dual_snapshot_inputs`. No source weights are
included in that record. `seal_native_dual_snapshot_v1` is a deliberate,
pre-optimizer snapshot operation, not a per-step training save. It verifies
hard support and predicted skin parity on the current live MIRA owner, then
writes a typed uncompressed NPZ to bytes. The caller must supply the actual
parent checkpoint hash from independently resolved checkpoint bytes.

- Vx16 continuous vertex code and Jx16 continuous joint code, FP32.
- Jx4 hard FSQ IDs, int64. No re-quantization.
- Predicted vertex context/XYZ and native-order joint hidden/pivots.
- Exact fit face incidence, original selected vertex and face rows, and
  parent-first native joint action order; no nearest matching.
- Source/record/projection/sequence/adapter/actor-domain identity; actual MIRA
  state, archive byte pin and per-tensor hashes. No skin matrix is persisted.

The existing Compiler discrete skin replay module adds an explicitly distinct
native dual snapshot candidate entry, using the same actual MIRA decoder in
frozen CPU eval mode. Caller must independently supply trusted archive and
checkpoint pins, expected actor identity and pair budget. It reproduces skin
with no source weight or encoder input, validates simplex/cap and exact fit
support, and returns the raw prediction and a non-admitting receipt. Numeric
fit parity is checked at seal; independent replay reports its decoded digest,
not a cross-device numerical equality claim.

## OPEN and non-claims
This is SOURCE_ENCODED_NATIVE_FIT, not image-conditioned generation. No
alternative decoder or fifth expert. No new target, mask, optimizer, source
qualification or corpus rewrite. Existing raw Factory material is preserved;
model-specific latent materialization must be regenerated per frozen checkpoint.
No independent byte-to-loaded-model checkpoint loader or CAS registry
dispatch migrated yet; the consumer owns that trust boundary. Native stage
quality, GPU/real actor replay, cross-device numeric measurement, actual
free graph/address-conditioned latent prediction, TOKEN/FLOW stage, canonical
bind/TRS/skin runtime and Proof admission remain OPEN. Do not use this snapshot
as an executable puppet or generated latent certificate.

CPU regression: actual MIRA fit/transport/replay, source encoder forbidden,
shape/address/budget/checkpoint/decoder drift and changed tensor rejection.
