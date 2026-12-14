# V106.1 actual dense MIRA evidence — 2026-12-14

Actual run: MyDrive/BUSTED_V106_MIRA_DENSE_OBJECTIVE_COURT/20261214T164122827443Z. RESULTS SHA256 e122ee45ab0448188b228f2c7f3673119daae146425ce7b09eb4e94a94e31ffe, exact head bba512fe4d620017821b53f0a21a19b4e78451db, Tesla T4, 16 arms × 192 steps, 512 query vertices. PASS_V106_RUN_ONLY; no training/teacher/product admission. Independent actor fits, frozen historical carrier, source geometry/rig, no source decoder mask.

## Actual results
Area-weighted hard skin TV / coordinate holdout RMSE, best by TV:
| actor | influence baseline | cardinality | LBS | global | grouped |
|---|---|---|---|---|---|
| Knight | .21883/.00809 | .27083/.00625 | .20156/.00491 | — | — |
| Asuka | .23192/.04591 | .24522/.03672 | .21906/.02764 | — | — |
| Valkyra | .61691/.07998 | .62380/.08100 | .66475/.12959 | .78312/.13753 | .59004/.09845 |
| Hatssut | .56368/.15695 | .56580/.13327 | .59519/.16327 | .74711/.24781 | .57635/.11930 |

Influence pooling is replicated vs matched global controls on dense actors (TV relative reduction 21.2% and 24.6%) and V105 Knight/Asuka. Dense global hard tuples 1/1, influence baseline 34/42; roll change .56464/.59086 vs zero. Grouped bundles 10/6 tuples, roll change .16152/.08911, so conditional structure can bypass the codec; not proof of PART-specific benefit. Hard-to-continuous substitution on the already-trained influence baseline changes skin by .01979/.02335, not a continuous training comparison. No universal winner for LBS, cardinality, or hierarchy. Best checkpoint selected by TV, not holdout.

Valkyra reviewed wing source mass .4837; global .3039, influence .4624, grouped .4996. Wing-conditional TV .9022/.6366/.5413 and holdout RMSE .1058/.0234/.0175. Whole-actor RMSE is worse grouped vs influence, despite improved wing metrics. Effective support: Valkyra source 2.03579, influence 6.58294, grouped 6.79034; Hatssut source 1.58862, influence 5.48536, grouped 5.88720. Hard outside-true-support weight mass on influence baseline .55865/.51535. Hatssut part_0..9 each conditional TV .798–.950 on baseline. Global averages conceal appendage failure.

Actual POSE_ATLAS inspected for Valkyra/Hatssut baseline/grouped, Knight/Asuka LBS: Knight close, Asuka foot/hair errors, Valkyra wings largely retained silhouette but body/legs artifacts, Hatssut severe secondary chain deformation, hierarchy reduces some large artifacts but not sufficient. One selected holdout state and two projections, not animation qualification.

Learning curves (steps 0,32,64,96,128,160,192):
- Valkyra influence .9635,.8806,.7893,.6899,.6647,.6234,.6169; grouped .9725,.8680,.8002,.7106,.6524,.6404,.5900.
- Hatssut influence .9861,.9511,.8701,.7095,.6720,.6205,.5637; grouped .9746,.8936,.7670,.7199,.6623,.5901,.5763.
No saturation demonstrated. Pose gradient norm often much smaller than skin norm; grouped final latent cosine near -0.98/-0.99 but small pose gradient and not a universal conflict. Do not infer insufficient latent capacity yet.

## Historical SK204 replay
Strict historical skin parity HOLD, independently verified source replay 3.28e-16; repeated upstream joint/vertex max differences 1.907e-6/2.861e-6; checkpoint unchanged, old skin not input. Original / fastpath-off / original repeat: 2/3/1 differing hard support vertices, cutoff margins on changed rows median ~4.19e-9/4.66e-9/8.38e-9; old support re-normalization max difference 3.35e-7/2.98e-7/3.87e-7. Strong direct evidence of near-tied hard top-K amplification, not global carrier failure. No historical admission or product fix. Factor pins Hatssut bc604315760f38cca95405654b78ec27a7f1ef49574d23ad14a8963ac56f8d23 and Valkyra 41f95f733ef9b6ef182e10b9f0343355f01e23d7bbb5e2e0536f8b01f65b9e25.

## Decisions / next gate
Influence-aware encoder is supported for isolated frozen carrier fits and is the leading candidate for real owner integration; preserve current production default until native fit, stationary target generation, AXIS token learning and generated replay prove parity and quality. Do not promote actor-specific weights. No global LBS or hierarchy policy promotion. Next isolate time/optimization, native support-address objective (loss-only, no decoder mask), same-width free latent hard vs continuous bypass diagnostic; compare with matched continued baseline on dense actors. Direct free codes are diagnostic upper-bound candidates, never actual model input contract. Use actual V106 factor/run pins and no repeated dense extraction. Check per-part/wing, leakage, exact hard replay, pose visuals. After evidence, integrate supported mechanisms into existing owners and shared trainer/Compiler, not another production authority. Main unchanged.
