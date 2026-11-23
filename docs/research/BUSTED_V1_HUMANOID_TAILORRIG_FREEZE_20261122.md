# BUSTED v1 — Humanoid core + arbitrary auxiliary anatomy (product freeze)

Decision: 2026-11-22. Branch: `feature/humanoid-tailorrig-v1-grounding-20261122`.

## Accepted v1 character domain

BUSTED v1 targets characters with a **humanoid primary kinematic core**.
This is more precise than *bipedal*: two-legged birds and dinosaurs alone
are not humanoid, while an angel or demon with wings is still in-scope.

**All attached or anatomically connected secondary parts are in scope**:
garments, capes, skirts, robes, armor, swords, staffs, shields,
hair, long accessories, wings, tails, horns, tentacles or extra arms
attached to the humanoid core. "In scope" means the architecture must
not reject these solely by their category; it is **not** an unsupported
claim that any such example already passes source-free inference.

Standalone nonhumanoid/quadruped/dragon anatomy is deferred to a later,
separately trained Generic Compiler with its own model release.
Both compilers should emit the same canonical editable `.rss` puppet ABI.
No requirement to force the future Generic training distribution into
BUSTED v1 AXIS/MIRA.

## Reference division and critical non-equivalence

- **StdGEN / StdGEN++** is the 3D exterior + layered surface/appearance
  reconstruction reference for IRIS/SLR/TESSA/Graphics.
- **TailorRig (SIGGRAPH Asia 2026; arXiv:2611.02902)** is the
  *humanoid* rigging/skinning target, **not** simply a name for the present
  AXIS CHAIN grammar plus a MIRA chain loss. Its method includes:
  body-template alignment, per-vertex multi-category semantics,
  label-conditioned auxiliary bone-chain generation,
  hierarchical joint/chain skeleton encoding,
  and two-level hierarchical skinning informed by mesh geometry.
- AXIS V6 currently generates a causal typed rig/skin/control program,
  includes CHAIN and mechanical PART, and can run cached causal decoding.
- MIRA V6 retains discrete FSQ SkinTokens and has a trainable chain
  mixture and qualified source-native chain/skin loss.
- These are **partial correspondences**, not a TailorRig-quality trained
  implementation. Retaining the SkinTokens codec is not proof of
  preserving TokenRig's generic performance.
- Body-template compatibility, 21-class per-vertex semantic training,
  label-conditioned auxiliary generation, verified geodesic-aware
  skinning, source-real skinning quality, and independent behavioral
  proof remain explicit open feature gates. A matching field name,
  an isolated module, a gradient unit test, or a green CI job
  cannot satisfy an unseen quality gate.

## Semantic taxonomy is learned from real independent sources

The source census output under
`canonical/HUMANOID_V1_SOURCE_TAXONOMY_BASELINE_20261122.json`
shows a source inventory, not semantic labels. Counts are over an
**unfiltered source pool**, not over reviewed humanoids. Current
verified semantic-label support is 0 classes; this does not mean 0
potential classes exist in native assets.

The census builder
`tools/truth_foundry/build_humanoid_taxonomy_census_v1.py`
accepts (a) native CSV name hints, (b) explicit licensed and
independently reviewed per-source semantic label statistics.
It records distinct lineage-group coverage, rather than counts of
near-duplicate assets. The output is **always non-admitting**;
signed review metadata alone is not proof that the source and license
receipt bytes exist. A separate Truth Foundry must check actual bytes.

Do **not**:
- invent 20/21 labels to fill a vocabulary;
- treat a `Wing_L`, `cape` or `cloth` name as semantically qualified;
- infer physical pin/cloth/material or attachment from surface labels;
- project source truth to a mismatched TESSA mesh without verified transport;
- collapse `UNKNOWN` into `body` or an auxiliary negative;
- treat a label's lack of observations as proof the category is absent.

We may choose fewer than 21 classes. The vocabulary version and
class-to-index binding must be pinned to every model checkpoint and
training manifest *before* the classifier and label embedding shape is
fixed; it must not be dynamically rebuilt inside a training epoch.

The four IRIS presentation roles remain **separate** from any
anatomical/garment rigging class ontology.

## Stage order that a real TailorRig-derived v1 must satisfy

One user-visible puppet, one final canonical M*, no second hidden
rigger or untracked rebind:

1. Source input (two RGBA) -> generated views -> shared H.
2. IRIS/SLR/StdGEN-style surface layers -> TESSA refines M*.
3. **BODY**: predict an aligned, template-compatible humanoid core
   with explicit root/body skeleton correspondence. Body alignment
   takes M* and its full local H; source body joints are teacher-only.
4. **SEMANTIC**: on final M* vertices, classify
   independently source-qualified body/auxiliary classes with UNKNOWN
   mask. At inference only the model's prediction may condition rigging.
5. **AUXILIARY**: given predicted body + requested/predicted eligible
   categories, synthesize one or many causal auxiliary CHAIN/PART paths,
   preserve host-attachment provenance, allow branches and joints
   shared at a root without merging distinct part ownership.
6. **MIRA**: source-matched final M*, complete body + aux skeleton;
   two-level chain/group then within-group skin, optional
   source-qualified geodesic structure. Verify sparse hard FSQ
   inference replay == train forward, on the same joint order.
7. Mechanics Kinematics -> optional Physics -> Graphics -> `.rss`.
   A wing strut with membrane may have separate kinematic/XPBD
   ownership, with independent source/editor approval.

Implementation status of #651 (no model-release claim):
- BODY: source/template-hash-bound mesh/bone cross-attention and
  topology-aware parent/child graph refinement now generate aligned
  BODY proposal positions on final M*. AXIS free decoder locks the
  aligned prefix and preserves parent pointers; sparse source-verified
  native body-joint positions and transverse projection supervise it.
  Locked body JOINT kind/xyz/parent logits are removed from generic
  AXIS CE so the trainer does not optimize a second conflicting source
  for those forced decisions.
- AUXILIARY: model-predicted taxonomy tokens now condition the AXIS
  causal context. An optional artist selection masks unrequested
  auxiliary tokens; selecting ZERO auxiliaries prevents auxiliary
  JOINT generation after the locked body prefix.
- CHAIN/PART: existing source-qualified causal chain/part emission
  and MIRA chain mixture remain intact. Selecting a category does
  NOT YET prove that generated auxiliary joints/chains correspond to
  that exact category: category-per-chain teacher supervision and
  held-out intervention tests are still outstanding.
- Runtime: product uses a template frozen into the checkpoint config.
  TailorRig's arbitrary user-specified body template at run time
  is not yet equivalent; it needs explicit template editing + source-free
  authoring checks. The normal two-source route is unchanged.

We **must not** describe this as a TailorRig-equivalent production
model until the remaining auxiliary category-to-chain binding and
real-source benchmark gates pass.

## Release gates (must be independently evidenced)

- [ ] Verified humanoid core template correspondence and pose validation.
- [ ] Reviewed, licensed, split-safe vertex-level semantic class truth
      statistics and pinned class index schema.
- [ ] Body-template alignment trained, inferred and objectively benchmarked.
- [ ] Qualified semantic gradients through classifier **and** auxiliary
      generation, with no teacher features exposed at inference.
- [ ] Auxiliary chain structure/placement qualified on held-out garment,
      winged-humanoid, extra-limb and tail-bearing humanoid examples.
- [ ] Geodesic/chain group two-stage skinning measured against
      source-real posed surfaces; leakage and contact residuals reported.
- [ ] Training resume/token/hash contract parity under conditional labels.
- [ ] End-to-end no-teacher two-input flow, exact M* identity,
      native 2D appearance, IK/attachments, XPBD, .rss round-trip,
      independent ProductProof.
- [ ] Source-rights review and commercial model release admission.

References: TailorRig https://arxiv.org/abs/2611.02902 ;
StdGEN++ https://arxiv.org/abs/2601.07660 ;
existing product
`docs/research/RSS_VNEXT_MECHANICAL_SEMANTICS_CLOSURE_20261119.md`.
