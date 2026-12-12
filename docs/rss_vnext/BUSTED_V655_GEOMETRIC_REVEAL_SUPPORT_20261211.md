# V65.5 — Separate SLR semantics from geometric reveal support (2026-12-11)

Owner clarification: hidden geometry is the primary StdGEN-derived Stage B
layered reconstruction goal. Native SLR role/instance semantics also support
mechanical conditioning, but are not the same truth. A known garment with no
underlying anatomy is not semantically unknown. Missing source geometry cannot
be a negative completion teacher. No change to the passed semantic role
binding (15/15, 67687 known roles, 238917 withheld, zero instance pairs,
synthetic tests exit 0, no real-actor forward/backward).
Actual SLR run: https://drive.google.com/drive/folders/1nya8A89OKhjWzElk6JtOpoeij0yaWCW-

Keep immutable native surfaces and original addresses. No forced separation
of topology or completion of missing geometry. Distinguish:
* membership reviewed in/out, membership not resolved;
* new guaranteed retained geometric centre hit;
* nearest possibly retained hit unresolved;
* no possibly retained source hit on that ray (NOT anatomy missing);
* ambiguous ray geometry;
* independent expected anatomical support/completeness (not yet reviewed).
A missing retained hit may be entirely appropriate for a loose garment or
external weapon. Geometry-only rays ignore alpha, backface culling and pixel
footprint; never issue rendered target or admission. No assumption of
ground-truth complete anatomy based on bounds alone.

Implementation 95e69244c7352a818444a757277969ecf7524462:
tools/truth_foundry/native_trs_reveal_support_candidate_v1.py.
Replays existing structural candidate and F04 interval membership receipt,
actor-scope native indices, selected TRS reference coordinates and existing
six-camera bank. Original native face IDs in ray maps. First possibly retained
hit must be guaranteed to certify reveal; no skipping unresolved nearer hits.
Tie/parallel rays withheld; no inferred semantic role, no admission.
128-square geometry-only diagnostic; no new RGB/normal render. Tests
81b6551a364081528f7d5ea7b092a01337a1fe5a cover seven states, nested levels,
unresolved nearer hits and invalid order. Full repo execution pending.

Actual local SK290 independent NumPy projected-triangle raster using selected
binder d8cecf1258bc33384dba02495296310db29d506096cdff756fb62e06239702fa,
all record array pins verified, ordered faces verified, explicit actor scope
17148 faces excluding two scene faces. 6 x 128 x 128 pixel centres. This is
an independent local reproduction, not the repository owner runtime:
L1: 83111 no full source hit, 7758 retained foreground, 853 guaranteed new
hits (650 distinct revealed faces), 6575 no possible retained hits, 7 ambiguous.
L2: 83111 no full hit, 7758 unresolved foreground, 853 unresolved new hit,
6575 no possible retained hits, 7 ambiguous; zero guaranteed reveal faces.
All 14134 host faces have interval [1,2], not proof of absent anatomy.
Atlas visually inspected: weapon silhouette removal leaves purple background,
shield occlusion yields green revealed host. No missing-anatomy conclusion.

Notebook BUSTED_V655_REVEAL_SUPPORT_CPU.ipynb, pinned 81b6551,
SHA256 c7d0db7fe4c9f221752c64f39335cff8ea2f34f4f5e96e77118cb8111825cf46.
Embedded exact REFINED_REVIEW_INPUT.json (byte SHA256
b952f198481f21a94fe68ea9896be27841fe02f7aada5a789458953a583c7746);
uses prior exact F00, selected TRS and structural pins. Outputs
MyDrive/BUSTED_V655_REVEAL_SUPPORT_COURT/<UTC run>, per-actor ray state atlas,
map arrays/identity and per-level counts. Syntax/format checked only.
No training, optimizer, GPU, raw import or broad scan. Next use results to
select actual isolated host/garment geometry reviews and independently
qualify valid reveal regions, distinguish known missing and unresolved.
Core native model F/B diagnostic need not wait for all optional reveal channels.
