# BUSTED v1 — end-to-end humanoid + auxiliary product admission audit (2026-11-22)

> Scope: the nine-role `platform/internal/capability/contracts/product_capabilities_v1.json`
> product graph, `main` plus explicit unmerged PR branches, runtime and Trainer.
> Audited baseline: PR #651 head `4eaaac4ceb7ef8458deedb509434fb76a099f18e`.
> This is a source/connectivity audit, NOT a complete scientific, GPU, licensing
> or source-native character ProductProof. Nothing below grants release authority.

## Frozen product promise

Two original uncalibrated character images → shared H(x) with independent
source and generated-view provenance → **one** indexed M* with CLOSED and OPEN
surface components → StdGEN-style layered surface/color/visibility evidence and
TailorRig-style humanoid-body template / auxiliary semantics / causal chains /
hierarchical skin → **one** rig, skin, Mechanics and Graphics authority →
controllable/retargeted motion + optional declared XPBD cloth/secondary
simulation → same posed geometry to eight 2D cameras → editable persistent
component/instance ownership, edit/save/reopen, independently admitted .rss.

Semantic component/instance editing is required. Learned **editable drawables**
are NOT a product requirement. Internal runtime fragment IDs and drawing order
are rendering implementation details, not independent editable object IDs.

## Audit classification

- **ACTIVE_CONNECTED**: actually entered by a catalog executor, imported or
  exercised by its runtime consumer. This does not mean trained or qualified.
- **OPEN_P0**: needed to make the frozen v1 promise, and absent/incomplete or
  not joined into the active product path.
- **RESEARCH_OR_DEFERRED**: intentionally alternative, source-restricted,
  abandoned by a later decision, diagnostic or not required for v1.
- **PASS_NEEDS_EXTERNAL**: executable contract/source test exists; real GPU
  checkpoint, source-native teacher or unseen certification still missing.

| Boundary | What is connected today | Admission gap / priority |
| --- | --- | --- |
| Input | `product.input` v3 accepts PNG/JPEG/WEBP and retains exact original CAS; conditioned RGBA uses letterbox, not source-camera invention | **OPEN_P0 for opaque uploads:** downstream raw Mesh static court requires **observed nonempty/nonfull source alpha**, so currently JPEG/opaque background can be valid Input but cannot qualify a mesh. Need source-bound foreground extraction or explicit artist mask with uncertainty and authority checks; NEVER treat opaque source background as character silhouette. Also license/view integrity |
| Diffusion A/B | `product.shape` v4 executes old pinned `RSSvNextPinnedDiffusionStageV1` in `realsas_product_neural_bundle_v1.py`; paired SDXL/MV-Adapter V2 implementations exist | **OPEN_P0:** qualified pretrained snapshots, true A/B task training and a *new versioned bundle/inference adapter*. PR #644 adds a GPU launcher only, not this active bundle |
| Vision | **INTEGRATED ON THIS BRANCH:** transplanted #649 DINOv2-L/14 Reg4 to the #651 unified humanoid H(x), 1024-D IRIS, 1024 diffusion / 448 ViT, exact backend checkpoint version; active v4 imports the patched v3 vision factory | **PASS_NEEDS_EXTERNAL:** real locally pinned pretrained Large, model checkpoint migration/retraining, measured GPU. Source/static and mock unit tests do not qualify unseen vision quality |
| Shared H(x) | Two source tokens conditioned directly with six generated RGB/normal cameras on ONE scene; IRIS/TESSA/AXIS/MIRA proposal fanout | **PASS_NEEDS_EXTERNAL:** actual fitted weights, source-only C→D→E training and teacher/inference parity |
| Layered geometry | **INTEGRATED ON #661 (CPU):** signed/CLOSED and multi-UDF OPEN TESSA components in one M*, with new `CanonicalComponentSurfaceTopology` court requiring indexed boundaries and continuous face-island ownership; canonical triangles/edges cannot weld different component IDs | **OPEN_P0:** multi-OPEN still defaults one without validated weights; multiple independent CLOSED garment/armor shells, persistent source-semantic component *instance* identity and edit-save-reopen mapping are unproven; topology court does not learn semantics |
| Humanoid semantics | PR #651 adds body template, predicted body/aux vertex categories, AXIS category conditioning and joint/CHAIN/PART owner proposal | **OPEN_P0:** approved final taxonomy & real supervised fit. Default auxiliary label vocabulary can be empty; model-predicted `wing` / `cape` cannot be claimed from code alone |
| Rig | `product.rig` v4 replays the same AXIS causal proposal, canonical indexed mesh, humanoid part witnesses and strict Compiler gates | **PASS_NEEDS_EXTERNAL:** source rig, auxiliary roots, skeleton topology and body-template placement; subject-level wing/cape acceptance |
| Skin | `product.skin` v4 replays pinned embedded MIRA FSQ hard weights on the exact M*/joint order, with hierarchical/geodesic head in PR #651 | **PASS_NEEDS_EXTERNAL:** native posed deformation and no cross-surface weight bleed on cloth/wing/body, real A100 throughput |
| Attachments | Canonical anchors, held/holder face candidate model, socket transforms, controlled grip operators; **no proximity-only source truth** | **OPEN_P0:** learn/prove sword-to-hand grip, wing root/body host and cloth shoulder pin from addressed source and/or explicit artist-approved policy; preserve instance & host ownership through editor and .rss |
| Mechanics | Canonical Rig/Skin rest/control solver, runtime FK/IK and optional joint/surface XPBD can execute on the same M*; native pose bridge exists | **OPEN_P0:** explicit policy/admission for automatic/artist-authored garment & wing domains, collision/contact source authority, moving body/cloth tests. PR #561 is optional swept-BVH/edge CCD enhancement, NOT the basic missing XPBD solver |
| Motion | CLIP-FIRST: `product.motion` v2 now accepts native extracted `MotionSourceClip.v2` and prior `SourceRigMotion.v1` with exact source-joint→canonical FK binding; glTF/GLB source animation materializer handles absolute glTF TRS. Added auxiliary motion-readiness court, source-preserving ROOT descent layer and live XPBD→native 8-view bridge. Old procedural wing flaps are explicit fallback, NOT default | **OPEN_P0:** source-validated rig↔source wing mapping, arbitrary user-defined body template, true AXIS FK control coverage on learned wing joint paths, large-library selection/rights, temporal clip blending, native source-pose/2D proof and XPBD cloth/wind |
| Graphics | **INTEGRATED ON #661 (CPU):** `product.graphics` now joins exact Shape v4 generated six-RGB virtual-camera CAS with two independent original source RGB layers + same-H inference. Virtual z-buffer projects Stage B colors only into uncovered canonical UV texels. `RSUVT003` C++ native/edited-preview and independent `product.proof` replay preserve 4-way pixel provenance (UNKNOWN=0, SOURCE=1, H-INFERRED=2, GENERATED-ONLY=3) | **PASS_NEEDS_EXTERNAL / OPEN_P0:** real task-trained Stage B 2-view multi-view RGB/normal weights, high-resolution multi-atlas, appearance and pose-dependent occlusion on real unseen wing/cloth/motion. Generated RGB remains inference not source or certified material truth |
| ProductProof | Role checks and exact CAS/lineage replay; FAIL-closed criteria for source pose, pixel, contact, native parity, edit consequences and model release | **OPEN_P0:** real unseen full-pipeline subject, GPU trained checkpoints, independently verified edits and persistent .rss roundtrip |
| Studio/site | Source/editor exists in branch/PR #445, platform gateway and motion controls tested separately | **OPEN_P0:** reconcile candidate site branch with current private `main`, no mock compile; persist component/instance selection (not transient graphical fragments) |

## Why every unmerged PR is NOT a P0

- **#649 Large DINO**: v1 model-choice requirement. **CODE TRANSPLANT INTO THIS BRANCH** includes exact Large class, checkpoint backend, 1024-D IRIS and v3 factory called by active v4. **OPEN_P0 external** pretrained Large weight review, GPU and source-trained ModelRelease; do not blindly merge original #649 into #651.
- **#644 SDXL A/B GPU pilot**: trained native A/B target dependency. **OPEN_P0 integration and source/GPU gate**; launcher by itself does not bind product ModelRelease.
- **#651 Humanoid TailorRig++/multi-OPEN**: active intended v1 reconstruction scope, still **draft** until exact checkpoint/source train.
- **#561 swept BVH / edge CCD**: **DEFERRED/OPT-IN optimization** unless character collision proves mandatory; current XPBD is already callable from live runtime.
- **#484 StdGEN InstantNeRF / nvdiffrast alternatives**: **RESEARCH HOLD**, notably NVIDIA nvdiffrast license restrictions; do not silently switch commercially intended renderer or 80→96 triplane width.
- **#573 sparse MIRA regularizer**: optional training ablation; only promote after controlled source-valid comparison.
- **#572 corpus coverage**: important data preparation, **not** an independent product model.
- **#445 BUSTED site**: product frontend requirement, not a second inference pipeline. Requires gateway/canonical editor migration audit.
- Old generic morphology, Cat UV/drawable ownership, old calibrated eight-observation paths and Truth Foundry drafts remain **HISTORICAL/DIAGNOSTIC** unless a specific, still-needed independent capability can be safely reintroduced into the current contracts. Do not bulk-merge old branches.

## Behavioral ProductProof scenario: winged armored swordsman descending

A *previously unseen* 2D-art warrior with two original inputs must produce:

1. Body-template-compatible humanoid core, correct component OPEN/CLOSED
   assignments for body, cloak, armor, two wings and sword.
2. Independently addressable semantic/geometric component or instance IDs,
   preserved across mesh refinement, rig/skin and edit/save/reopen.
3. AXIS articulated wing auxiliary chains attached at *correct* body hosts,
   and MIRA weights confined to their rightful surfaces. No false wing/body
   weight diffusion or frozen wing sheet.
4. Sword's orientation + 6D grip frame attached at the correct hand socket;
   tracked accurately under a moving body.
5. Garment or cape offset from body with nonpenetrating, properly pinned
   freely moving parts; visible regions keep source-faithful artwork.
6. Time-based simultaneous **vertical body descent + wing flapping** supplied
   primarily by a REAL admitted and retargeted flying clip with only an
   artist-authored ROOT descent overlay; coupled to XPBD response of
   garment with gravity, wind/body acceleration as explicitly specified
   runtime policy. No fake aerodynamics implied by category label.
7. For each posed instant, same M*/rig/skin and source-bound appearance
   projected to eight virtual yaw directions. Test mid-animation occlusion,
   raised/hidden cloth and weapon grip; not just rest silhouette.
8. Exact backend CAS, native C++ graphics, editor save/reopen,
   source permissions and independent ProductProof.

Passing a synthetic triangle/chain CPU regression, one selected pose, a
source silhouette court, a six-view diffusion sample or only a static
renderer does **not** satisfy this scenario.

## Research reference integrity

- **StdGEN**: https://github.com/hyz317/StdGEN
  (`slrm/models/lrm_mesh.py`, `slrm/models/encoder/dino_wrapper.py`,
  `refine/mesh_refine.py`). Strong reference for joint geometry/color/3D
  semantics and staged body→clothing→hair surface refinement, not an
  editable rig/attachment/physics implementation. Repo code Apache-2.0;
  published checkpoint/distribution rights must be reviewed separately.
- **TailorRig**: https://arxiv.org/abs/2611.02902 and
  https://huggingface.co/datasets/tencent/TailorRig . Research reference
  for user-selected body template, category-conditioned auxiliary chains
  and chain→bone skin weights, **not** a proven production drop-in.
  Official `Tencent/TailorRig` GitHub repository was not publicly
  retrievable during this audit. The released dataset states
  **academic-research-only**, so do not train the commercial BUSTED product
  on it without appropriate permission. Use independently rights-approved
  source material to implement clean-room principles.

## Development / integration admission policy

New work is accepted only after proving all applicable transitions:
`source → teacher → training optimizer → serialized checkpoint →
product.shape → Compiler evidence fanout → canonical identity →
runtime Mechanics/Graphics → ProductProof/Studio`. If a step lacks a
required teacher, model, licence or GPU environment, record a named
**BLOCKED** result instead of fabricating success. A test that only imports
a research module cannot close a production P0.

Next integration order: (1) real CLIP-FIRST source library + a source-bound
winged Quaternius/GLTF motion retarget onto canonical AXIS; test all auxiliary
FK controls and original-source pose. (2) TailorRig++ source-trained humanoid
part/category, body template, wing host, MIRA weights and motion compatibility.
(3) pretrained/GPU Large and SDXL/MV-Adapter A/B bundle integration.
(4) moving multi-layer 2D appearance, Stage B RGB→UV, native 8-view parity.
(5) independently admitted source-trained unseen ProductProof/Studio.

## Newly detected missing producer-consumer edge: Stage B RGB → Graphics UV

`product.shape` persists Stage B six generated RGBA and normal maps as typed
`RealSaS.RSSvNextGeneratedConditioningViews`. The current active
`product.graphics` invokes `compile_rss_vnext_uv_texture_atlas_v1`
with **only** two original source image-plane candidates plus same-H vertex
RGB logits. The atlas documentation and code explicitly leave uncovered
source texels UNKNOWN; no Stage B generated-view camera donor is consumed.

**CODE-CLOSED ON PR #661 (CPU, current exact-head CI required):** six generated
RGB/alpha/camera CAS views project to M* unknown UV texels through native virtual
z-buffer. Original source color remains highest authority. Generated-only
inferred color is distinct from neural inferred or source color, with C++
versioned RSUVT003 and independently rebuilt ProductProof UV CAS.
**STILL OPEN P0:** trained task checkpoint; generated predicted normal
consistency/camera depth hard cross-view evaluation, 4K+ canonical face
multi-atlas paging, real-art style retention, 8-way native moving pose pixel
parity and truly source/artist qualified semantic component ownership.

## Additional product intake boundary: opaque 2D artwork

`rss_vnext_uncalibrated_upload_v1.py` explicitly accepts JPEG/WebP/PNG,
including no alpha. The raw mesh court `_observed_alpha` in
`rss_vnext_raw_mesh_admission_v1.py` rejects sources without observed alpha
or with full/empty foreground. This is a real product conversion gap for
arbitrary artist artwork, not evidence of missing 3D teacher. A product mask
producer must preserve original bytes, label foreground as `DERIVED_UNCERTAIN`,
record artist/segmentation provenance, and avoid promoted source-observed
visibility without independent qualification. Until then nontransparent
artwork may fail closed at `product.mesh` despite upload acceptance.

## 2026-11-22 — Clip-first retarget priority and TailorRig++ quality gates

**Revised product decision**: Existing real animation library before procedural
wing motion. Do not make `humanoid_explicit_wing_descent_motion_v1.py` the
default flying source; retain it as opt-in authored fallback/diagnostic only.

### Verified clip-first source-to-product route

- Source inventory and license → actual FBX/glTF/Blender action curves →
  `RealSaS.MotionSourceClip.v2` (no source mesh/rig/skin becomes puppet).
- `source_motion_clip_v2_bridge_v1.py` → `SourceRigMotion.v1` (source
  skeleton kept solely for correspondence and source motion).
- **New** `motion_library_retarget_preflight_v1.py`: batch all materialized
  catalog entries, classify unmapped/unsupported/retargetable with the EXACT
  product retargeter, optionally check every requested AXIS auxiliary joint has
  an explicit source clip track and target FK control. No name-only guesses,
  implicit fallback or fabricated success. This is a report, NOT product.motion.
- `product.motion` v2: consume selected source clip plus explicit
  `ControlMotionRetargetBinding.v1` and optional `humanoid_auxiliary_motion_coverage`
  via the actual `source_motion_to_controls_v1.py` and canonical Motion gate.
- `source_clip_vertical_descent_layer_v1.py`: preserve imported/retargeted
  wing curves and apply only optional artist-approved root travel; no generated
  wing flap. `rss_vnext_motion_xpbd_native_playback_v1.py` drives the same
  Rig/Skin/XPBD/Graphics M*.
- **Still OPEN_P0**: materialize the actual 380+ *cataloged* KayKit/Quaternius
  animation files on a trusted licensed runner and produce exact source hashes,
  compatible clip semantic tags, rest-frame source→target correspondence and
  target wing/garment/weapon controls. A source manifest count alone is not
  an imported retargeted clip count. Most library clips are ordinary human
  movement and cannot furnish flying/wing bones absent from their source rigs.

### TailorRig research parity vs BUSTED v1 requirements

The 2026 TailorRig paper's key method components are
**template mesh↔body alignment**, category-specific semantic grounding,
causal auxiliary chain generation and hierarchical chain→bone skinning.
BUSTED #651 implements candidate equivalents (learned template alignment,
label-aware grounding, causal AXIS PART/CHAIN, MIRA reciprocal 4/8 attention
and graph-geodesic source masked losses). This is NOT evidence of identical
pretrained performance or an automatically rigged, retargetable wing/cape.

**No-behavioral-PASS-without these exact gates**:

1. Actual source-qualified anatomy labels, BODY template + correct wings/cape
   spatial labels and source-native joint/chain/part hierarchy, with UNKNOWN
   masking and source train/unseen disjointness.
2. Generated auxiliary joint **count**, rest positions, parent/body attachment
   roots, category/part/chain ownership and source-motion controllable FK
   coverage; missing or invented joints ABSTAIN.
3. Same indexed M* hard-FSQ and hierarchical chain/bone weights with source
   held-out LBS pose errors, boundary weight bleed, unattached cloth support,
   and transformed shape on both CLOSED and OPEN surfaces.
4. Held/holder **addressed** grip/pin/host witnesses for sword, wing shoulder
   and cape/garment mounting. A semantic label or graph geodesic alone never
   qualifies an attachment.
5. A real imported flying/wing source clip actually retargets to all required
   wing joints, with exact control lineage and root-motion policy, plus
   Mechanics/XPBD and posed eight-view 2D appearance. No procedural flap is
   allowed to mask a failed retarget experiment.
6. Independent genuine source-trained checkpoint, optimizer gradient flow,
   C→D→E checkpoint carry, final hard codec Compiler replay, renderer parity
   and edit/save/reopen ProductProof. The zero genuinely TRAINING_READY
   labeled category census at the earlier PR baseline is a DATA blocker,
   not proof that loss functions are connected with real supervision.

**BUSTED++ differentiation beyond TailorRig**: multi-OPEN and CLOSED source
reconstruction from two images and shared StdGEN-style H(x), persistent
semantic/geometric instance ownership, typed rigid equipment attachment,
IK + secondary XPBD and editable 2D-presentation puppet under motion.
TailorRig-style skinning does NOT, by itself, solve these additional tasks.

## Compiler/trainer/runtime capacity vs SK190 Pieta source stress target

The retrieved Pieta source preparation reports 55,794 native vertices,
72,781 source triangles, 10 parts and 495 source skin joints. These figures
are **source truth**, not an automatically accepted canonical M* budget.

- `models/rss_vnext/humanoid_skin_capacity_v1.py` caps dense geodesic
  vertex×joint pairs at 8,000,000. Feeding all Pieta's SOURCE joints as
  output deform joints would mean 55,794 × 495 = 27,618,030 pairs, and
  **must fail closed**. Source armature controller vs deform-joint reduction,
  sparse part-aware palette selection, chunked evaluation and GPU memory
  parity are future P0s. Do not fake an 8M PASS by truncating tail joints.
- `compiler/rss_vnext/workers/rss_vnext_uv_texture_atlas_v1.py` currently
  caps 4,096 canonical faces and one ≤2,048² texture atlas. Source Pieta's
  72,781 triangles cannot be imported unchanged as one atlas. An explicit
  canonical LOD/face-parent witness, per-page UV addresses, multi-atlas
  C++ renderer transport and component identity edit roundtrip are needed.
  Simply increasing a capacity constant is NOT a quality-preserving fix.
- The current connected-component OPEN/CLOSED court checks canonical indexed
  surface ownership, not model-learned wing or garment identity. A synthetically
  closed tetrahedron and two separate OPEN components pass; cross-component
  weld, nonmanifold hem and disconnected-instance aliases abstain. This
  **does not** certify multi-component real character geometry.
