# V107 actual results and V108 support-address qualification — 2026-12-14

V107 actual run MyDrive/BUSTED_V107_MIRA_SUPPORT_LATENT_COURT/20261214T175035930814Z, exact head 3f4b541a1103072d893d6cc428b603a0bf1f0700, Tesla T4, 8×256 additional updates, 512 query vertices. RESULTS SHA256 56d894999f05327a23915245750d2a59116668a358b0c929ea6eaf2a2bd1b2e8 verified against status. PASS_V107_RUN_ONLY; no training/teacher/product admission.

| arm | Valkyra TV / holdout coordinate RMSE | Hatssut TV / holdout coordinate RMSE |
|---|---|---|
| V106.1 start | .61691/.07998 | .56368/.15695 |
| continue | .52811/.08187 (256) | .40803/.10890 (224) |
| support rank | .61691/.07998 (0) | .49092/.11890 (256) |
| free hard | .47177/.06498 (256) | .39221/.09743 (224) |
| free continuous | .47816/.09157 (256) | .40647/.09984 (224) |

Selected by TV, not holdout. Free hard same-width improves over continued encoder, but free latents are actor-specific diagnostics and do not prove encoder insufficiency alone (different parameterization/latent LR). Quantization removal not supported by these comparisons. No support-ranking objective promotion. V107 free hard outside true support mass .39243/.32439; correct support oracle TV .22562/.15918 and holdout RMSE .00385495/.00669917 (16.9x/14.5x reductions), hence major wrong-address component, with remaining relative-weight error. Oracle uses exact source positives solely in evaluation; no inference claim. Valkyra reviewed wing conditional TV .4827 and holdout .0086 (free hard). Hatssut parts 0–9 still .768–.902 conditional TV. Actual two-view holdout pose atlases inspected for continued/free hard both actors: wing silhouette improvement but body/legs errors; severe Hatssut secondary deformation. No visually qualified puppet.

Actual CPU geometry audit: exact SHA-verified retained dense factors, source reference surface, reference pivots = world translation + origin, area quadrature from source triangles. Fraction of source skin weight mass within nearest K pivots/segments (stable rank, no decoder mask):
| K | Valkyra pivot | Hatssut pivot | Valkyra incoming segment | Hatssut incoming segment |
|---|---|---|---|---|
| 1 | .3524 | .3517 | .1859 | .2080 |
| 4 | .7804 | .7065 | .6167 | .4895 |
| 8 | .9368 | .8905 | .8558 | .6840 |
| 12 | .9645 | .9391 | .9391 | .8665 |
| 24 | .9909 | .9892 | .9768 | .9747 |
| 48 | .9997 | .9994 | 1.0000 | .9999 |
Physical proximity is informative but not a hard support guarantee, and incoming segment vs pivot are not identical. The current flat skin_query_field scores q*joint and q-joint from latent features and vertex coordinates, not explicit relative joint geometry; the existing reciprocal hierarchical path consumes geodesics but confounds other mechanisms. V108 isolates explicit geometry and a separate soft support field in the existing MIRA decoder context, without new production authority.

V108 uses the actual V107 CONTINUE_BASE BEST.pt (Valkyra step 256, Hatssut 224) with strict checkpoint replay. No free latent initialization. Four arms per dense actor, 192 matched fresh AdamW updates, 512 vertices: continue control; scalar learned pivot log-distance prior; source-free relative geometry + contextual support score modulating the same weight logits; same geometry support with balanced BCE on exact source support addresses. Source support only loss/diagnostic. No hard mask or reviewed PART labels in forward. 8 relative geometry cues from existing native graph/surface + existing geodesic owner, zero-init parity, positive/negative source support supervision distinct from relative-weight loss. Track leakage, TV, regional errors, holdout, support removal and latent roll ablations. No old extraction repeated. Best by unmasked TV, inspect holdout/visual tradeoffs.

Integration gate remains open. Influence-mass pooling has replicated isolated benefit on four actors; transfer supported mechanism into actual native fit AND stationary FSQ target encoder via same policy and checkpoint contract, then actual AXIS target/replay and generated native MIRA path. New support component is a candidate, not default, until V108 evidence. Do not promote free actor latents or arbitrary geometry masks. If source-free support field works, integrate into existing MIRA owner and migrate callers, shared loss/trainer, ABI and compiler replay; prove generated geometry/rig path and native actor regressions. Existing main stays unchanged. Historical SK204 near-tie hard support HOLD retained. No production merge/deploy.
