# V65.5 — SLR role-only candidate binding (2026-12-11)

Prior retained visual carrier review inventory:
V655_COHORT_CARRIER_REVIEW.json, byte SHA256
55ee5b5e869ef53503fca54df07e3ec4616b9eb42a07a4effeefbc5b475848e5.
All 15 selected binder IDs match prior structural court. Review sources and
limitations in BUSTED_V655_COHORT_CARRIER_REVIEW_20261211.md.
New conservative explicit semantic decisions from retained reviewed
range descriptions, not fresh visual inspection, not automatic label
inference from source names. Per-actor role review inventory byte SHA256
ff9abc809a84049b347a63b1103e776256b936bac95ca652ef0d5b6db42e81ea.
No evidence of independent removal/contact or complete SLR.

Selected groups:
- anatomy: skin_hands, skin_torso_thighs, eye_surfaces, mouth_teeth_surface, skin_head.
- garment: collar_and_trouser_surfaces, glove_and_cuff_surfaces, outer_garment_surface, worn_top_surface, draped_garment_surface.
- hair: hair_surfaces.
- accessory: held_polearm, pitchfork_surface, shield_surface, sword_surface, weapon_surface_a/b, blade_surface, weapon_handle_surface, weapon_surface, scythe_surface, pole_weapon_surface, spear_surface, bow_surface, projectile_surface, weapon_surface_right/left.
All other groups withheld. These decisions are candidate semantics based on
the earlier visual descriptions, not newly reviewed images. No group-level
automatic future actor classifier. No SLR target for Astronaut yet.

Expected exact face counts from retained ranges: anatomy 18419, garment
9448, hair 9972, accessory 29848; 67687 known, 238917 unknown on compact
306604-face cohort. 14 actors positive role coverage, 15th masked.
No known instance IDs or reviewed instance pairs. These are local range
counts, actual owner replay still pending.

Implementation: 57a5e26fd6c68b99e1c0c41e63c1d283edd876dc candidate binding;
3d85ff4f839044f25661ab595714556e31edb3c5 shared area-risk and diagnostic role loss;
dadaed4a780c59d2c1537f8c3e76f15f6ee122ba diagnostic objective wiring.
Existing E2 role loss on known faces, actual decoded degenerate reviewed
faces HOLD, no artificial normalization or geometry deletion. E0/E1/E3
are not silently treated as E2. Production SLR receipt admission unchanged.
c6b72097cd7ab985c057c0d2d4c808e5541717c4 isolated role transport/gradient
regressions; c0f6ba09ba69777646ff8418524956582ef0c35c combined SLR and
appearance objective regression (V8 role schema). Actual tests pending.

Previous c1bbccb CI 3/5 success; both broad suites failed only diffuse
fixture KeyError material_workflow_candidate in inspected fast-mainline
log. BASE passed. 9e3103629fe85e0e38b92bbd115d2130a0833aee activates
required material-only spec/gloss profile in fixture; no owner gate relaxed.
New CI pending.

CPU notebook BUSTED_V655_SLR_ROLE_BINDING_CPU.ipynb pinned c0f6ba0,
SHA256 cb22c333c6ca3b71eeb3c3171ccf54b2d7169568c4a1493cd825d2ccb8803cf3.
Embedded immutable retained carrier bytes and explicit per-actor review
inventory; actual exact structural joins and role replay, targeted
synthetic coupled-objective tests, no optimizer or real-actor model
execution, no new source import/render. Output
MyDrive/BUSTED_V655_SLR_ROLE_BINDING_COURT/<run>. Syntax/format validated,
not run locally. No training admission. Next actual heterogeneous native
forward/backward diagnostic (separate from actual learning-purpose split),
then capacity and free decode; independent frame and instance/attachment
evidence stays masked until justified.
