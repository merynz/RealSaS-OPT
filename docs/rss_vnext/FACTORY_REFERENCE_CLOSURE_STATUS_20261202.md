# Reference-native closure checkpoint — 2026-12-02

Scope: StdGEN / StdGEN++ reconstruction, Factory truth boundaries, and compiler appearance integration. This is an implementation checkpoint, **not a Factory freeze, training admission, production release, or claim of complete reference parity**. Draft PR [#756](https://github.com/merynz/RealSaS-OPT/pull/756). Source code audited against StdGEN `f1b0c822689dc2539c774bb73090a67c66e2e766`; StdGEN++ private code is unavailable.

## Work completed on this branch

- A: single-reference SD2.1 ReferenceNet reconstruction/training candidate; separate from legacy paired-input graph.
- B: native Era3D-derived multiclass denoiser/sampler and task trainer, phase schedule, source-only supervision, checkpoint export/resume, strict task loading. Public ancestor training choices are labelled candidates, not asserted as unpublished StdGEN++ hyperparameters.
- C: native DINO/InstantNeRF/LoRA128 representation; independent radiance and mesh readouts; render-only NeRF and signed mesh phases; physical-grid FlexiCubes, hole objective, sparse coarse-to-fine candidate, isolated cloth/hair halo. Source topology is not required to be watertight for render targets.
- Construction: single-front A -> B -> body task execution candidate; all five semantic extraction levels; source-free predicted-head crop and separate head branch with explicitly qualified camera/frame inputs. Body/head overlap experiment is not an accepted final seam.
- Refinement: released continuous-remeshing optimizer wrapper and body-only candidate, ExplicitTarget and multiview projection. Generated guidance is not native truth.
- Appearance: actual single-front archive, empty unobserved back storage slot, generated normal-support heuristic and calibrated-camera generated UV donor through existing paged atlas. Source RGB keeps priority. No second observation fabricated.
- Compatibility: legacy checkpoint default-only migration; canonical architecture digest authority in config/receipt readers; loss inventory aligned to implemented weights; temporary standalone workflow removed to preserve existing CI budget.

## Verified execution

Earlier reference CPU run: **32 passed** plus compileall, [46879029224](https://github.com/merynz/RealSaS-OPT/actions/runs/46879029224), at `109f3e304544d5181ae1437b74bcd089db69b944`. First unified run: 1784 passed, 7 failed, 27 skipped; source gate 266 passed, 1 failed; governance and platform also failed. Subsequent commits address reported checkpoint/config digest, loss inventory, test dependency and workflow budget/concurrency causes. Do not count those fixes as verified unless the replacement run passed.

Replacement CI snapshot at code commit `44fc61863fc534f706ccd7c92cfaea808b3c5cbb`:

| Workflow | State | Run |
|---|---|---|
| current-mainline-ci | in_progress | [46881188991](https://github.com/merynz/RealSaS-OPT/actions/runs/46881188991) |
| RSS vNext unified product and compiler integration court | in_progress | [46881189295](https://github.com/merynz/RealSaS-OPT/actions/runs/46881189295) |
| model-mainline-source-gate | success | [46881189042](https://github.com/merynz/RealSaS-OPT/actions/runs/46881189042) |
| platform-go-contract-v1 | success | [46881188841](https://github.com/merynz/RealSaS-OPT/actions/runs/46881188841) |

CPU checks do not establish pretrained checkpoint compatibility, GPU training, or actual actor performance.

## Blocking work — not closed

| Gate | Required closure evidence |
|---|---|
| Rights / ancestry | Independent approved license/weight receipts for exact task ancestors. Era3D repository vs weight metadata licensing requires resolution. Actual strict weight loads and shape/key/gradient parity on target environment. |
| Native training | Real A/B/S-LRM training with qualified source banks, held-out splits, resumable finite updates and task checkpoint export/reload. No actual task checkpoint minted here. |
| Stage3 recovery | Reference zero-sign training repair is not product geometry. Implement/qualify a training-only recovery policy with proven present scope; distinguish absent/unknown; measure gradient and density initialization. Current empty-field HOLD is not recovery parity. |
| Camera/render | Qualify orthographic/perspective conventions, actual camera16 and camera13 mapping, normal/depth/raster AA equivalence and LPIPS weights on real data. |
| Extraction / head | Actual highres GPU resources, thin geometry/small components coverage and holes. Resolve head crop/extent ambiguity and local adaptive seam without global-resolution loss. |
| Refinement | Qualify exact remesh/ExplicitTarget schedule and actual normal/alpha guidance; protect meaningful topology, material and future mechanical attachments. |
| Appearance | Real original alpha/segmentation and calibration receipts, observed vs generated vs inferred coverage, transparent/material ownership, hidden-surface and UV replay. Facial animation out of V1; geometry/texture quality remains required. |
| Geometry policy | G1 reference baseline vs G2 highres/hole vs G3 hybrid SDF/UDF controlled same-actor comparison, including open/thin garments, hair/fur, equipment and posed mechanics. No UDF removal without evidence. |
| Factory | Review actual heterogeneous actors, source-derived canonical frames, role presence, per-layer truth, head normalization and independent render banks. No synthetic teacher promotion or mass actor preparation before freeze. |
| Unified product | Bind native geometry/240-D field to TESSA/AXIS/MIRA and current product compiler with learned/measured correspondence, not arbitrary remap. Existing construction/UV candidates do not replace active product dispatch; release requires end-to-end single-input puppet proof. |

Main remains unchanged. No automatic merge, release, Factory freeze or training admission from this checkpoint. The original parity ledger remains the detailed row inventory; this file supersedes its older implementation/CI snapshot but does not waive its gates.
