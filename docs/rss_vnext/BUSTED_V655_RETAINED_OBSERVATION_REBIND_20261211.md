# V65.5 — retained source observation rebind (2026-12-11)

After actual orientation rebind 15/15 (1a082d5), avoid redundant Blender
rendering if the previous source-up observations are the same physical
camera and selected source geometry. Keep original render and ray receipts
and actual image bytes immutable. The exact old source-world cameras are
the observation authority; the new chart camera is their transported
representation, not a relabelled or newly measured render.

Actual prior source-up court:
https://drive.google.com/drive/folders/1qHymPBlTQpJZxW_iUzEsg9hx7biH9dg7
RESULTS byte SHA256 6a28d057b78a703f920f94fe372d8c5fc9e0391fa3a9d167fdd680bde7886437
14 successful actors, Link initially failed Blender Euler projection.
Link retry:
https://drive.google.com/drive/folders/1hzdn7kSih22UecZY_Ng_T25KmrDJrHSj
RESULTS byte SHA256 8c2eef0e81dab3e8f4bfcac0bff3801c0f1d37ccb3eb5041c41cddd730f301d6
Use exact retained Link retry plan, not failed original. Combined 15/15
source observations, 90 RGB and 90 normal views, 17783221 geometric hits.
No re-render on successful actors.

Independent actual SK290 experiment on downloaded selected new binder
f037273c7b5e8df44bfb46d263b6228107f319645984cd343ce0bc5b4f3736dd,
retained F05 plan 3b5250740f1ec957b544866a7fad03faee693fa809903e09710331a156be7cba,
F05_JOIN and F05_ARRAYS: max source XYZ -> new chart L2
4.847302891456678e-16; all six transported camera directions within
2.220446049250313e-16, origins/frusta within 1.7763568394002505e-15
of new candidate camera bank. Actual front GEOMETRIC_0.npz byte SHA256
947358d7919ae326d170b54847879f941943c6fbb13870e66c1405106c5752af.
Replayed every 154615 front hit in new chart with source depth / scale:
max abs 5.349887199912473e-15. Actual V0.png/N0.png bytes match render
receipt, both RGBA 512 square, alpha mismatch 0. Visual pair inspected:
front face, shield, feet upright; original normal orientation and
transparent holes preserved. This is an independent local numerical
check, not a full repository owner run. Other 14 actors not yet rebound
for observations.

Implementation 944e62590fe0b46ef0e80003a98689c9e3f2ff6d:
tools/truth_foundry/native_trs_observation_rebind_candidate_v1.py.
Verify immutable F00/source addresses, new binder, frame/structural and
transport lineage pins, prior selected source state and render plan.
Transport original source cameras with exact chart similarity. Compare
all source vertices, all six projected pixel positions, depth scaling,
normal basis and independently reconstructed candidate cameras.
Verify all retained RGB/normal PNG byte hashes and alpha equality;
verify every old geometric/render stack file hash, original actor face
addresses and replay every retained hit in new chart. Preserve original
source ray arrays/tie masks and receipt; chart depth conversion explicit.
No invented new pixel-footprint teacher. Typed diffuse RGB stays typed.
Tests 6d1dada343679aac51f947bbed58aa66c7a50c4f:
proper similarity, camera/pose drift, camera order rejection. New tests
not executed locally.

BUSTED_V655_RETAINED_OBSERVATION_REBIND_CPU.ipynb byte SHA256
be65f779ecae1efa66f551e95b8caef5d0d5e38f8ddd8f3dd6c2c6c344b7521d,
pinned 6d1dada. Exact previous rebind/structural and prior upright
results byte pins; checks per-actor image/ray bytes and produces a
six-view RGB+normal review atlas, new observation-binding identity,
transported cameras, original source paths. Actor-specific HOLD on
any discrepancy; rerender only if physically different/invalid,
never repeat successful actors. Output:
MyDrive/BUSTED_V655_RETAINED_OBSERVATION_REBIND_COURT/<run>.
Syntax/nbformat validated; not executed. No Blender, GPU, F00 import,
optimizer or model execution.

IRIS: existing ObservationAnatomicalFrameHeadV1 predicts translation
and log scale under an aligned orientation convention. Its supervision
requires independently aligned CanonicalGridAdapterV1. Current camera
transport establishes source projection, NOT independent IRIS/TRELLIS
grid alignment, generated view teacher, or live H. Do not derive grid
truth from arbitrary native bbox, do not mint registry. IRIS grid,
F04 reveal, per-joint FRAME/DOF, attachment/constraint remain open
before native capacity/mini-training. All admission flags false.
