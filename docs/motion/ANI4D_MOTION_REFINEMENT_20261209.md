# Ani4D-inspired motion refinement — 2026-12-09

Status: **IMPLEMENTED REVIEW CANDIDATES; full CPU court, real-actor and visual evidence OPEN.**
Reference: [Ani4D, arXiv:2612.06393](https://arxiv.org/abs/2612.06393), rotation read-out, shape refinement and temporal optimization. This is an independent adaptation to the existing Motion/Mechanics owner, not an import of Ani4D's neural reconstruction architecture.

## Existing owner and caller

KEEP SourceRigMotion.v1, explicit anatomical anchor correspondence, rest-frame transport, skipped-ancestor folding, target control chart, canonical motion qualification, twist replay and contact binding. No changes to IRIS/TESSA/AXIS/MIRA architecture, topology, skin, source bind, Factory/training, or runtime execution authority.

MODIFY compiler/realsas_compiler_core/motion_contact_fk_ik_v1.py: the existing bounded FK/IK operator supports an optional sequence_refinement object inside the existing contact_fk_ik correction request. Existing source_motion_to_controls_v1, library preflight and product_downstream_executor_v1 already pass the complete nested correction request to that owner; no parallel dispatcher, new CAS artifact, or runtime mode is introduced. Legacy requests preserve the existing per-key behavior. An unsupported request raises rather than silently reverting to old behavior. The existing chart restrictions, joint limits, correction bounds and sampled Mechanics replay remain mandatory.

Example correction request (illustrative target evidence, not source truth):

```json
{
  "policy": "EXPLICIT_PLANTED_ANCHOR_FK_IK_V1",
  "fk_control_ids": ["C:H0"],
  "contacts": [],
  "position_tolerance": 0.001,
  "maximum_rotation_correction_rad": 0.5,
  "sequence_refinement": {
    "baseline_weight": 0.01,
    "temporal_weight": 0.1,
    "direction_targets": [{
      "joint_id": "H0",
      "rest_directions": [[1,0,0],[0,1,0]],
      "world_directions": [[[0,1,0],[-1,0,0]],[[0,1,0],[-1,0,0]]],
      "weights": [1,1],
      "prior_weight": 0.01,
      "angular_tolerance_rad": 0.01
    }]
  }
}
```

The example assumes two authored keys; actual control IDs, feasible angles and direction evidence must be supplied for the target rig. The shown 90-degree observation is intentionally not guaranteed reachable with a 0.5-radian correction bound; the solver must fail when infeasible.

- Direction observations are unit vectors on the target's rest-object coordinate chart and desired world chart, with one row per clip key. They are not a source mesh, learned semantic label, or generic source-to-target correspondence.
- SVD solves a proper weighted orthogonal Procrustes problem with the **executed baseline** rotation as prior. Rank and singular values are recorded. Rank-one bone direction does not identify twist; regularization selects an ambiguous solution, not ground truth.
- The sparse least-squares sequence solves corrections around authored baseline controls simultaneously. Position/angle data terms are scaled by explicit tolerances; correction coordinates by explicit correction caps. The temporal term penalizes adjacent correction differences divided by normalized time interval, rather than smoothing the authored pose. Baseline and temporal weights are explicit uncalibrated research knobs.
- Resource bounds: maximum 64 keys and 768 scalar correction variables, existing forward-work budget, bounded controls and optimizer evaluations. No automatic windowing, loop seam constraint, or continuous-time guarantee yet.
- Orientation goals at interval midpoints are SLERP of regularized key rotations; positional goals use existing piecewise-linear and planted policies. Existing anchor/segment/protected-joint checks remain. Independently verify after solving at keys and midpoints; do not claim collision or visual fidelity from these checks.

## Native-surface twist research

ADD motion_surface_refinement_v1.py: select_surface_aware_twist_v1 takes a bound CanonicalMesh/Rig/Skin/Mechanics tuple, baseline proposal, explicit existing collinear helper chain, candidate budget. It calls the existing distribute_retarget_twist_v1 operator for every candidate and scores actual canonical Mechanics LBS on the same indexed target surface at keys and midpoints.

Score: mean squared log posed/rest edge length ratio, with maximum absolute log-strain non-regression. The baseline is included. Only a measured strict mean improvement with no maximum regression is selected; otherwise an explicit NO_MEASURED_IMPROVEMENT receipt accompanies unchanged tracks. Bounded deterministic simplex neighborhood search (up to 32 candidates, one chain, up to 8 helpers). Invalid initial chain fails closed; rejected candidate reasons and proposal identities are recorded. No cross-actor vertex matching; no mesh, rig or skin rewrite. Edge strain is a proxy, not a material law: may prefer a visually/semantically wrong deformation, does not prove triangle orientation, self-intersection, attachments, collision, or source motion fidelity. This research selector is not wired into product.motion: the existing product role consumes rig/mechanics but not the actual canonical mesh and skin artifacts. Do not claim full active surface refinement until the exact typed artifact dependencies and independent visual/dynamic courts are migrated. The returned proposal is a candidate; no release authority is minted.

## Tests and required evidence

Tests: tests/compiler/test_motion_ani4d_refinement_v1.py. Covers proper rotation, rank-one ambiguity, malformed direction, nonuniform times, correction velocity regularization, existing Mechanics replay, unreachable correction, surface strain improvement, no-improvement result, lineage failure. Existing retarget/contact/twist tests are regression requirements. Full suite not executed in the authoring environment; no manual CI dispatch, no synthetic PASS.

Next experiment (OPEN): pinned Pieta, Cartoon Knight and contrasting actor with verified rights, actual geometry and native rig/skin. Baseline vs direction+sequence vs native-surface twist; fixed policies, same clips/time grids, no success-only cohort changes. Measure orientation geodesic error, anchor trajectories, strain distributions, face collapse/inversion, collision, attachment/grip trajectories, contact slip, correction velocity, actual visual render and timing. Use Platform-owned Attempt for real evidence; no product PASS or training admission until independent Proof.

Remaining OPEN: source motion-intent evidence producer (especially nonaligned chains and different anatomical proportions), generalized noncollinear/branching helper retarget and many-to-many support field, source/contact evidence admission, target surface authority wiring and collision/attachment objectives, sequence windowing/loop closure, native motion generation agent. Do not invent targets for missing limbs. AniAct access/licences/replay remain separate. This PR does not replace the baseline, train a model, or change Factory supervision.
