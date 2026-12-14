# V65.5 — source-up observation frame correction

Decision 2026-12-11: separate world/observation frame from anatomical
mechanical frame and selected native pose. Preserve native graph, skin,
reference pose and source identities. No forced A/T pose, IK correction,
ground snap or invented ground-contact label.

Exact retained F00 and selected TRS arrays checked for all 15, original
indexed faces equal, source_axes RH_Y_UP on all 15. Selected source chart
reconstructed only for local diagnostics, not substituted for exact saved
independent source state. Anatomical Y axis differs from source Y by:
SK151 .015, SK175 14.008, SK186 7.025, SK204 16.865, SK240 17.669,
SK274 2.485, SK290 23.279, SK332 .950, SK363 9.437, SK365 15.796,
U1027 9.974, Astronaut ~0, Hitsugaya 1.815, Inosuke 21.319, Knight 6.173 deg.
10/15 >5 deg (descriptive, not an acceptance threshold).
Source-up basis: u=(0,1,0), b=normalize(R[:,2]-u*dot(u,R[:,2])),
l=cross(u,b). Preserve anatomical heading projected onto source horizon;
no fallback if singular or unknown axes. Source up is not proof of gravity
or contact. Six square cameras fit selected actor rows, including the
existing SK290 scope (2 scene faces omitted from camera only). No mutation
of source geometry, chart, native faces or selected pose.

Actual independent geometry-only front/side comparisons across 15 selected
poses. Max edge-length delta 5.065392549852277e-16 in chart units.
SK290 original shadow plane normal within 0.0001382 deg of source Y up,
vertical span 1.3732e-5 normalized chart units; this is geometric support
for correction, not a physics contact receipt. New source-up alignment
visually improves feet/support for e.g. SK290, U1027, SK175, SK240, SK363.
Hatssut and Valkyra have airborne-looking reference configurations; do not
force grounding. Inosuke retains crouch and native sole geometry.
Low nearly horizontal triangle diagnostics are descriptive, not identified
sole/contact supervision. Old and corrected render camera receipts differ;
old observation/ray/alpha records remain immutable, cannot be relabeled
as corrected views. Source material point samples and structural evidence
remain usable. Candidate bridge option is explicit, backward compatible.
Actual new owner / Blender execution is pending. No teacher admission.
Next run exact selected source state and source-up render bridge; review
RGB and normal views before accepting corrected input. Then attachment
and actor-domain topology/loss. Do not restart F00 or training.
