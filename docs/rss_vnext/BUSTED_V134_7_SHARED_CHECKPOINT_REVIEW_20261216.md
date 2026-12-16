# V134.7 — exact shared native checkpoint review and sensitivity
2026-12-16. Parent V134.6: 1fcfd44bc0fc4b1bd8064ebbe33cf8c562e6472f.
Previous unified product/Compiler, source, Truth Foundry and platform courts
successful; current-mainline workflow still running at observation.

## Actual projected pilot consumer
A prior public standalone diagnostic requires the invocation config equal the
executing config. The combined pilot deliberately retains historical source
configuration identity, so its stationary capture must use its own verified
registered F16 actor binding rather than relabeling an old invocation. New
`tools/truth_foundry/native_projected_checkpoint_review_v1.py` uses the actual
registered combined session and existing projected owner with frozen capture.

Prepare a **fresh CPU evaluation session** with exact V134 model/optimizer plan
and all selected actors independently registered exactly as in the training
session; do not restore a GPU session into it or reuse a mutable training model.
Obtain the actual combined pilot full-round checkpoint byte SHA externally.
The review validates the full model ABI, optimizer schema/plan/cursor/frozen
base, loads model weights only, requires matching torch version, and consumes
the disposable session. No optimizer/RNG restore or step occurs. Same model
state/config is checked per actor. Source W is used only in captured fit and
its evaluation; no matrix persisted; free replay never receives it.

Example invocation after registration (choose budgets and limits independently
for the actual cohort; these variables are required, not defaults):

```python
from tools.truth_foundry.native_projected_checkpoint_review_v1 import (
    review_native_projected_checkpoint_v134,
)
report = review_native_projected_checkpoint_v134(
    evaluation_session, checkpoint_path=checkpoint_path,
    expected_checkpoint_sha256=checkpoint_byte_sha256,
    output_dir=unique_run_dir, actors=list(evaluation_session.plan["selected"]),
    budgets=review_budgets, limits=review_limits,
    sensitivity_arms=[
        ("vertex_latent", "FP16_ROUNDTRIP"),
        ("joint_latent", "FP16_ROUNDTRIP"),
        ("context", "REL_RMS_1E4"),
        ("joint_hidden", "REL_RMS_1E3"),
        ("surface_codes", "FP16_ROUNDTRIP"),
        ("articulation", "REL_RMS_1E3"),
    ],
    progress=lambda row: print(row["actor"], row["status"], flush=True),
)
```

Budgets: max_weights, max_faces, max_steps_per_owner, max_candidate_slots.
Limits: max_vertex_error, max_pivot_error, max_skin_abs_error, max_skin_tv_error.
Unique run directory is mandatory; no previous checkpoints/results overwritten.
Per-actor MIRA snapshot, coupled target, REVIEW.json and incrementally updated
REPORT.json bind every artifact and checkpoint. Failed free replay remains HOLD;
native fit measurements include support precision/recall/exact rows, top1,
mean/p95/max TV, max weight error, raw parent and coordinate correct counts.
This is fit-cohort measurement, not independent unseen actor validation.

## Perturbation protocol
Independent FP32 decode after FP16 or BF16 cast-and-return (not mixed precision
compute); deterministic per-field relative RMS 1e-4 or 1e-3 noise. Report actual
perturbation magnitude, no artificial added signal to an all-zero tensor.
MIRA context, joint hidden, vertex and joint code perturbations are measured
against unperturbed fit replay. D/Z surface and articulation perturbations
re-run the existing actual free TESSA and AXIS on the perturbed carrier; use
unchanged oracle dual/FSQ codes only when exact count, oriented faces and
raw parent/causal identity survive. Otherwise HOLD without skin comparison.
Free sensitivity is skipped if clean stationary admission candidate fails.
No noise applied to discrete IDs; no auto quality threshold, no learned
perturbation distribution, no FLOW training or generated skin claim.

## Open evidence
No compatible new combined checkpoint was found in the connected Drive search.
Do not substitute historical actor-local V133 or V65.5 weights. Local Python
does not contain torch; syntax and JSON validation only, new CPU tests require
CI. Execute real independent and then shared native pilot before claiming
actor results, and use this review on the shared exact checkpoint. Independent
held-out authored-motion action court is still required; fit terms here use only
the registered fit window. No Factory
freeze, new source labels, Stage II admission, product authority or main merge.
