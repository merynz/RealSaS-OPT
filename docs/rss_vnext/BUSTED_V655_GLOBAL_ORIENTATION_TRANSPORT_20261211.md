# V65.5 — explicit global orientation transport candidate (2026-12-11)

Parent dede2ca288d43934c6a284cd563b8a900bc48dee records actual visual
review and independent SK175 numerical experiment. Owner requires
no arbitrary global rotations, no forced pose, no source-up assumption.

Implemented 56a5b7a246c63aba3cf9029ae28c95560453bd2c:
tools/truth_foundry/native_trs_global_orientation_candidate_v1.py.
Explicit source-space orthonormal up/front (front points toward the
observer; existing camera back is -front), pinned visual/mechanical
evidence, previous binder and selected state. Reject nonunit/nonorthogonal
directions and reflection; no inferred gravity, no default front. Fixed
origin and anatomical scale; Q=B^T R maps old chart to proposed chart.
Only root local translations/rotations and world output offset change.
All nonroot local TRS, bind parameters/matrices, source topology, CSR,
native addresses, scale and state IDs stay identical. Transform all
independently evaluated XYZ rows using the same Q. Use actual native FK,
inverse bind and indexed LBS owners in FP64 and FP32, enforce existing
2e-5 replay limit, reopen new binder and verify exact F00 source join.
Independent evaluator not reexecuted; original source-world/XYZ hashes
retained. New frame evidence and binder pin, no reuse of dependent
receipt. List dependent channels requiring rebuild/review; no claim they
are migrated yet. Not an anatomical joint FRAME/DOF qualification.

85c73487a02f27dd23313c3095f873c691cf2226 regression fixture tests explicit
basis, selected authored reference state, source pins, proper global
transport, stale binder rejection, tampered review rejection.
Tests written, not executed locally. No production or source split change.
Previous camera-regression workflow runs at fd2ce5e cancelled on
superseding commits; do not count as pass.

CPU comparison notebook BUSTED_V655_ORIENTATION_COMPARISON_CPU.ipynb
pinned 85c73487, SHA256
29498a8ffa6a264e133548509ad5661d4415cb60f88957f45d53cb78db44dc80.
Uses exact prior structural manifest/results pins, existing selected
TRS records and actor-scope reviews. Two same-scale four-angle geometric
preview rows per actor (anatomical chart and declared source-up projected
heading), native joint points and original textured reference review.
Approximate depth-sorted polygon previews, NOT pixel render teacher.
Measures actual owner FK equivariance over all saved states; uses
retained role-review input only as diagnostic if mapped, no new role
authority. Never automatically selects a basis, changes a reference pose,
or emits a migrated binder. No new source import, raw render, GPU,
optimizer or training. Run outputs
MyDrive/BUSTED_V655_ORIENTATION_COMPARISON_COURT/<UTC run>.
Notebook syntax and format validated; not executed. Subsequent review
must examine actor-specific front sign, up, authored stance and floating
poses with paired evidence; select explicit basis or hold. Only after
review apply candidate migration and regenerate affected bindings,
then finish SLR, joint FRAME/DOF and attachment before training.
