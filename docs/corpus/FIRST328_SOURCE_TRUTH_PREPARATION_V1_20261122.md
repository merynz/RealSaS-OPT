# BUSTED First328 — native evidence preparation and source-rights policy

**Authority:** cohort intake and evidence gathering only. **Not:** first optimizer
step, teacher qualification, mesh/rig/skin parity, full semantics, physics truth,
or training-ready statement.

## Fixed cohort and role separation

The first campaign uses **328 unique Sketchfab model page UUIDs**:
310 previously registered selections plus 18 new unique links. The 13
duplicate links in the 31-link user message do not increase the cohort.

The *previously registered 310* have the following pretriage:
- 213 humanoid core rig candidates
- 83 non-humanoid primary-scope sources (keep as separate morphology lane)
- 10 special-morphology review
- 3 auxiliary-only donors
- 1 mixed pack needing separate scene entities

These are **source page counts**, not verified character or independent rig
counts. Separating a pack may generate multiple subjects; same-character
skins and uploads should share a split group to prevent leakage. The 18
new sources are still morphology/name hints, not confirmed native structures.
The user owns TRAIN/VAL/TEST subject-family assignment. No automatic split.

The actual roster is frozen as
`canonical/corpora/BUSTED_FIRST328_SELECTION_ROSTER_v1.json`.
It preserves source UUID, original record ID, URL, morphology lane and
provenance. No raw source assets or licensed meshes are checked into Git.

## Rights policy — publisher declaration unless explicit contrary evidence

- Accept declared **CC0, CC BY, MIT** for selection and source preparation
  unless a concrete contrary use restriction is found. Record attribution
  where applicable; publisher statements are the default, not a demand for
  reconstructing title provenance across the internet.
- Explicit **NoAI** (visible model tag **or page metadata**) and explicit
  incompatible terms exclude that source from training. Never silently
  override a confirmed user/author NoAI declaration.
- No license declaration is not CC0/CC BY: fetch the source declaration.
- The earlier 310-source court recorded **77** `BLOCKED_EXPLICIT` flags
  mapped to `RIGHTS_BLOCKED_EXPLICIT_NOAI`. They are **claims to reconcile**,
  not automatically permanent exclusions nor automatically false. Look for
  concrete source-page tag/meta evidence. If full page/meta inspection shows
  no NoAI and a permitted declared license, release the old flag.
- Sketchfab supports account-level NoAI protection through page metadata
  **without a visible model tag**. Therefore "no visible tag" is *not*
  a reliable negative observation. A single page+metadata check suffices.
- A page rights check can be stored in optional file
  `BUSTED.First328RightsObservations.v1` containing a `by_source_uuid`
  mapping. Per source provide `source_page_checked`, `evidence_url`,
  `evidence_sha256` (verified original snapshot bytes), `evidence_file`
  (relative path under MyDrive), `declared_license`,
  `explicit_noai` and `explicit_incompatible_condition`. Explicit
  exclusion needs source evidence. A page-checked entry requires a
  readable, hash-matching local snapshot; NoAI metadata detected in that
  snapshot cannot be declared absent. Missing check means not proven absent.

This is an operational source-selection rule, not a legal opinion or a
guarantee of third-party intellectual-property title.

## Evidence contracts (same indexed M* and shared H(x))

| Authority family | Source observation → teacher obligation |
|---|---|
| Provenance / entities | original archive SHA and source license; scene root(s), node graph, mesh owner; do not count skins/objects as characters |
| Coordinates / cameras | original local/world TRS, up axis and invertible source-to-canonical matrix, bind-space convention, unknown metric scale preserved; original pair of RGBA views; teacher 6/8 views strictly separated from input |
| Geometry | indexed vertices/faces/normals/UV/texture, materials, open boundaries and component topology; UDF for open sheets; SDF sign only for independently checked watertight outward solids |
| IRIS SLR / region | reviewed source-face surface roles, patch axes, region co-membership; source garment/armor/hair/skin layering and occlusion independent of mechanics ownership |
| Graphics | source appearance, RGB/alpha, depth, camera rays, visibility/occlusion, pose-time layer order with independent render/camera parity; no false 2D drawable/edit-cut from region labels |
| AXIS | native hierarchy and deform/helper bones, source joint order, bind rest, sockets, parented accessories, constraints, IK/FK/controller programs **when actually authored** |
| MIRA | exact source native indexed skin weights, inverse-bind matrices, bone-to-mesh/chain correspondence, zero-weight masks, per-vertex validity; M* face-barycentric transport after TESSA |
| Motion / mechanics | native action/clip FPS/timebase, per-frame joint transforms and world vertex positions, independently replayed deformation / LBS, actual authored single-control interventions, garment/wing/tail/hair secondary rig |
| Physics | explicit physical properties/solver/contact when authored or independently measured; XPBD runtime defaults are **policy**, never retroactively labeled source truth |
| Product | source teachers stay off H(x) input; two original RGBA images condition training; teacher-free held-out results, final M* rendering post-physics, .rss editor roundtrip and ProductProof are independent gates |

The current model's output domain is one canonical indexed M* and the
IRIS/TESSA/AXIS/MIRA shared-H reconstruction carrier. **No new teacher
mesh, new student input view, global SDF for open cloth or invented
attachment** is allowed.

Sparse source-truth admission is **per family**. A fully verified rig+skin
with no authored IK should supply rig/skin losses, and IK masks remain
UNKNOWN. It need not be removed from all training. Similarly an open
cloth sample can teach UDF and layering even if signed SDF is not
available. The trainer's final acceptance is **not** established by the
First328 script.

## Existing reusable source evidence, not re-derived

Private Drive originals:
- `BUSTED_310_ADAPTIVE_TRUTH_COURT_v1/per_asset/<source>/REPORT.json`
  (310 reports: 233 source candidates, 77 with rights flags; source numeric
  audits and SLR candidates **not** teachers)
- `BUSTED_SOURCE_SCENE_ENTITY_v1/per_asset/<source>/SCENE_ENTITY_REPORT.json`
  (310 processed; 307 original source graphs verified, 316 rigged assembly
  candidates, 632 unskinned object candidates; **0** final entities admitted)
- `BUSTED_310_ADAPTIVE_TRUTH_COURT_v1/per_asset/<source>/
  SLR_SURFACE_CANDIDATES.json` and `MECHANICS_SEMANTIC_CANDIDATES.json`
  are speculative curation inputs, not accepted Semantic/attachment.
- Source native archives, pose numeric v7 and casebooks from
  `BUSTED_NATIVE_SOURCE_TRUTH_v7`, `BUSTED_SOURCE_TRUTH_v9`,
  `BUSTED_SOURCE_WITNESS_v9_2`, and `BUSTED_HAND_PICKED_NATIVE_INBOX`.

No re-download of a source already byte-verified is necessary. The
new 18 should use the same source archive/scene/camera/pose forensic path;
if unavailable through Sketchfab, record availability and continue
other candidates. In particular Faputa has an author-linked Blender file
in the supplied Drive folder, and its full native graph is a high-value
source to audit separately.

## Operator

From a private repository checkout on Colab or WSL, with MyDrive mounted:

```bash
python tools/corpus/prepare_first328_evidence_v1.py \
 --roster canonical/corpora/BUSTED_FIRST328_SELECTION_ROSTER_v1.json \
 --drive-root /content/drive/MyDrive \
 --output /content/drive/MyDrive/BUSTED_FIRST328_EVIDENCE_v1
```

This is **read-only** over input/source Drive folders. It creates:
- `per_source/<ID>/EVIDENCE_REPORT.json`: pinned evidence input hashes
  and per-family state/next admissible gate. All teacher flags false.
- `EVIDENCE_TASK_QUEUE.csv`: one missing/unfinished gate per family
  with priority and exact source reference, facilitating bulk processing.
- `SUMMARY.json`: rights intake state distribution and evidence-family
  coverage; **zero** teacher admission claims.

Optional `--rights-evidence /path/to/BUSTED_First328RightsObservations.json`
is a source-snapshot-backed rights override. Use `--max-sources 10` to
smoke-test before full run. There is no GPU work in this operator.

## Next stages (without repeating the existing 310 analysis)

1. Reconcile source rights flags by inspecting visible tag + metadata and
   preserve permitted publisher declarations; no blanket 77 bans.
2. Acquire missing 18 source archives from provider-authorized routes,
   hash them, and append independent source scene/entity reports.
3. Qualify original rig, deform/helper bones, native rest/bind,
   inverse-bind matrices, weights and source pose by isolated Blender/glTF
   replay; extract signed/unsigned geometry by *component*.
4. Derive candidate SLR/Graphics layers from source faces/materials,
   then batch-review actual ambiguous taxonomy/attachment relations.
   No full manual audit of all unambiguous faces.
5. Seal exact source-to-one-M* barycentric/face alignment, native pose
   parity, original camera/ray/visibility and per-family teacher registry
   receipts. Separate native authored IK/physics from derived runtime.
6. User selects TRAIN/VAL/TEST grouping; then verified prior A/B/C/D
   checkpoints and qualified E-phase sources permit a real GPU training
   admission. Never declare a training run complete from source counts.

## Status as of this change

**328 source links frozen; existing 310 numeric/scene audits reused;
0 first328 teacher batches newly qualified, 0 trained examples or
optimizer steps executed by this change.**
