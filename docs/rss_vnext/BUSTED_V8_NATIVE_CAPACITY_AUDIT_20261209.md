# V8 capacity audit before GPU

Baseline: Asuka V5 actual CPU parameter inventory on 8ff49076a67530b580adc388f460abf7018b3467.
978,759,263 parameters (without external DINO), 66,795,792 native trainable.
IRIS 276,875,978; legacy TESSA 571,446,272; AXIS 29,359,788;
MIRA 4,284,208; FLOW 11,832,752. The numbers are sizes, not evidence of fit quality.

Selected next-pilot preset: make_busted_native_capacity_config_v8().
No production weights exist for the new graph. Historical exact configs
remain replayable, not a second selected product architecture.

- IRIS: unchanged 1024 x 16 scene trunk and H=384. DINO remains external.
- TESSA: remove unconsumed legacy token graph and legacy vertex AE allocation
  for native-only config; preserve canonical indexed records and all source
  addresses. Native coupling depth 3 -> 6, record code 128 -> 256,
  articulation code 32 -> 64 (+3 coordinate), relay queries 32 -> 128.
  Keep .25 spacing and 32 slots until measured real actor capacity warrants
  change. No lost vertices or faces.
- AXIS: 384 x 8 -> 512 x 12, 8192 event slots with 1024 joint pointers;
  6 basic events/joint plus grammar reserve. Native sequence hashes must be
  rebuilt/checked with exact new config, not relabeled.
- MIRA: 256 -> 512 hidden, 4 coarse/8 fine reciprocal rounds retained.
  K=12 matches admitted native support cap instead of 8. No fabricated
  influences; finite support remains learned. Four FSQ tokens and 625
  symbol vocabulary retained; actual rate-distortion needs TOKEN-stage test.
- FLOW: independently 768 x 12, 12 heads; retain H-width raw memory for
  pose/edit owners, project all rows to wider velocity trunk only.
  Structure mixture components 8 -> 32. No cell clipping or new fake
  support. Shifted independent Poisson counts and iid cell multiplicities
  remain an explicit structural-distribution limitation. Widening is not
  proof that this distribution family is sufficient.
- Existing shared mechanisms, latent coupling and loss owners remain;
  checkpoint schema and exact architecture hash change, no stale model
  state accepted.

Required before GPU: exact-head regression, full production CPU inventory,
source/AXIS identity reconciliation, actual binder and external F16 review,
no-grad objective, then true optimizer/VRAM test. Native readiness still
held by Asuka V5 external material registry and A/B reference rekey.
Asuka alone cannot prove unseen capacity. Dense Pieta and contrasting
rigs must test event count, record occupancy, surface/skin support,
FSQ rate-distortion, free topology and FLOW generation. Audit forward
activation cost on full banks; chunking is not a claim of reduced FLOPs.
No training admission or claim of measured new parameter count in this PR.


## Downstream capacity correction

Selected profile now uses four pose-context and four edit-context layers,
with independent full observation reads. Pose consumes predicted joint
pivots, parent/child offsets, graph messages and joint self-attention before
the existing 6D rotation/root translation head; native pose target identity
and exact FK/LBS are unchanged. The pose owner prefix includes pose_context;
the edit-owned fuse remains separate. Edit reads every selected vertex
against the observation bank instead of its global mean; action scoring is
also deepened. Bounded displacements, alternatives and actual mechanics
replay remain unchanged. Neutral initialization is retained.

FLOW structure replaces independent Poisson counts and one global cell
marginal with an eight-mode actor mixture. Each mode predicts both counts
and a 32-component full-support integer-cell distribution. The exact
mixture likelihood is decomposed into P, J|P and multiset|P,J terms,
with the existing normalized cell loss; free generation samples one shared
mode before both counts and cells. Conditional iid occupancy within a mode
is still a limitation, explicitly not a claim of complete structure quality.
The diagnostic reports mixture count variance and conditional support
mass/expected recall at native counts without feeding those counts to the
product sampler. No stale checkpoint migration of learned weights.

These changes are pre-training capacity/design corrections, not proof of
generalization. Full-size count, gradient and actor replay must be measured
again; earlier V5.1 outputs cover only the prior exact commit.
