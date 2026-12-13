# Hybrid-256 native AE — actual round 32 review

Drive run 20261212T235529925800Z folder 1rV1nTFC05hwm8ysommnd5ziSHQLi8PFP. Exact execution 92d46d39d8bb60fe12fc5a907931172300af3d8a; STATUS PASS_PILOT_RUN_BUDGET_ONLY; results SHA256 e7842644e15f3780a8b73234095164fc4a0b0583e91f64f65f8bbf698508d398 independently checked. 512/512 real optimizer steps, 32 per actor, all 727 fit states sampled, 38 regression tests passed. 175 within-actor pose holdouts, no actor-generalization authority. Last checkpoint declared SHA256 c2ab632689cccbb96d9928b13c6688133c3026f8a78b07a949ed4eb5ded53e92, not downloaded/rehashed. Sum step times 2.412 h, peak allocated 11.9295 GiB, reserved 14.3867 GiB. Do not discard checkpoint.

## Actual outcome
All 16 final atlas images visually inspected and byte pins verified. Indexed reference surfaces fragmented; learned mechanical replay severely flattened, free topology failed. Four actual actors' baseline/final JSON and final NPZ pins verified independently (Knight, Asuka, Link, Epona). No new model execution.

Mean training loss round 1/4/16/32: 208.903/162.406/128.026/109.851. Mean actor holdout RMSE round 0/1/4/16/32: .847808/.740437/.542826/.622776/.537162. Free record count accuracy .005855/.127688/.161048/.219847/.253749. Owner unique pair count accuracy under forced record counts 0/.320290/.318949/.326386/.333636. Exact free topology 0/16. Mean last round weighted topology terms account for 73.48% total loss. Raw mean reference position .015992 -> .02297, skin 5.78275 -> 5.54877, influence 1.92873 -> 1.91797, bind basis .63700 -> .64072, local rotation .31539 -> .31316. MIRA codec gradient norm median 2.1768 -> .2232, not whole MIRA norm and not proof of capacity failure.

|actor|reference RMSE 0->32|skin TV 0->32|holdout RMSE 0->32|free verts / source|free faces / source|
|---|---|---|---|---|---|
|Knight|.1353->.2180|.9597->.9710|.5221->.3606|741/4390|12/5654|
|Asuka|.1291->.2387|.9844->.9450|.7972->.7354|1054/3123|2/3744|
|Link|.1293->.2309|.9702->.9494|.5200->.3403|4471/13538|3959/22436|
|Epona|.1344->.1988|.9564->.9820|1.4609->1.0181|54848/46611|96886/58480|

Independent NPZ skin checks: mean per-vertex maximum predicted vs source weights Knight .0994/.9438; Asuka .0948/.9002; Link .0921/.7062; Epona .0912/.8707. Top-1 joint match Knight .159%, Asuka 0%, Link 2.984%, Epona 2.617%. Knight Z span reference truth 2.239 vs learned replay .274; Epona 1.175 vs .232. Asuka teacher-record owner-count head predicts zero for 3111/3123 vertices, 2 for 12; Knight zero for 4342/4390. Low multiplicity CE is not useful topology proof. Free AXIS not executed; native generated runtime still pending.

## Decision
Owner correctly notes TESSA changes followed directly by shared training without independent AXIS and MIRA capacity trials on new projected affine-TRS ABI. Current results neither prove insufficient model width nor prove longer optimization would solve failure. Do not blindly continue to 4096. First evaluate actual checkpoint with exact source-geometry/skin/TRS/bind replacement factors, keeping scopes and coordinates fixed, isolate geometry vs bind vs AXIS vs MIRA contribution; keep source data loss/diagnostic-only. Then single-actor capacity overfit trials on exact geometry + teacher graph (MIRA FSQ encoder/decode, AXIS causal structural and affine pose readout), TESSA geometry/count/topology independent learning with exact native targets; include representative difficult actor and measure all actual outputs. Compare isolated against shared latent with same weights and/or explicit ablation; preserve holdout and no M*. Investigate source FSQ IDs, support distribution, encoder/decoder reachability, rotation/bind stability, pair count collapse and actual V65 Hybrid transfer conditions. Distinguish representation bottleneck, optimization and loss interference. No automatic loss change or model expansion. No code changed in this review; no new optimizer steps or production admission.
