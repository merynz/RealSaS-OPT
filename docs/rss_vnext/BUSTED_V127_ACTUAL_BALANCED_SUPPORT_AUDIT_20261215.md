# BUSTED V127 actual balanced-support audit — 2026-12-15
PR #779, prior protocol 1fdf6b1bb75cb22c3838288225f4871069a1380f. Research only, no admission or owner dispatch changes.
Actual run https://drive.google.com/drive/folders/1FyXomj6BaF_36Fk2F-NZFKQSPndrk5Iw (20261215T082553939485Z). PASS_V127_RUN_ONLY, all 10 arms 1536 steps, 15360 total. RESULTS SHA256 5f210bada0d23d98f48a8484fe10be0abdd9dd6945e7789c5f3fba0b831d9301 matches STATUS. Runner 028c0e4fd7a364b682f394e3b2a4924a43a735c424223cd1de2893f6d6dd024d matches pin. Identical base and extension initialization per actor. Same V126 C warm checkpoint and retained coefficients. Held states not used for selection/mining in runner.
## Equal-update LATEST results
| Actor/arm | raw exact | area TV | rare macro recall % | micro precision % | zero-recall active joints | held coordinate RMSE | held max vertex |
|---|---:|---:|---:|---:|---:|---:|---:|
| Valk A |12176/15670|.120636|89.55|89.78|1|.001623611|.0545402|
| Valk B |11741/15670|.129401|96.51|87.33|0|.001650574|.0496539|
| Valk C |11913/15670|.123698|95.90|88.77|0|.0016780|.058460|
| Valk D |12305/15670|.122288|88.87|90.73|2|.0018405|.123423|
| Valk E |12357/15670|.123053|84.94|90.59|2|.0016592|.061348|
| Hat A |16019/18830|.080847|92.91|91.14|0|.0040940|.257794|
| Hat B |16033/18830|.080290|96.74|90.94|0|.0038277|.227753|
| Hat C |16259/18830|.075661|93.11|92.41|0|.0041621|.654430|
| Hat D |16318/18830|.076673|90.68|93.04|0|.0035752|.269437|
| Hat E |16382/18830|.077726|92.31|92.48|0|.0038066|.269437|
A continued improvement; B reliably improves rare recall in both, costs precision especially Valk; C changes exposure, not consistently mechanical. D improves final precision both, Hat mean held error, but Valk max grows and rare recall declines. E no consistent superiority; rare exposure decreases. Raw FP/FN Valk A3259/776, B4184/578, C3629/741, D2903/1007, E2954/966; Hat A2727/377 B2800/302 C2295/473 D2082/616 E2275/439. Rare-quartile positive pair exposure totals Valk A279307 C400851 E201203; Hat A254784 C402044 E214108. Exposure counts repeated samples, not unique vertices. B coefficient .36679/.20519, D 7.32144/2.46534. No uniform winner.
## Selection sensitivity
BEST_ROBUST prioritizes support error counts, not mechanical accuracy. Valk A step1, B step0, C step1 vs D/E step1536; thus comparing only this selector confounds training progress. BEST_COMBINED_TV Valk A .120636 / E .119907; Hat A .077678 / C .075361. BEST_FIT_MECHANICS selected on fit only: Valk A step512 held .0015975, B .0016597, C .0016270, D .0016123, E .0016441. Hat A step1280 held .003700286 max .224558; B step1408 .0035711 max .218506; C step1408 .003477347 max .344943; D step512 .0035759 max .242627; E step1280 .0034630 max .234098. No selecting on held outcome. All LATEST hard code/weight replay and permutation exact; this is source-encoded FSQ, not causal predicted IDs. Max weight abs still near 1.
## Independent CPU
Four selected raw SKIN/atlas SHA, source factors SHA and identical W, exact raw/decoded support and joint counts, normalization, FP64 source and predicted holdout replay verified. CPU_AUDIT SHA256 ed0fe743d9102bcd65c8abb08062ba8cae0afdfa1a69a81a86ea819c91eb9237. Four point atlases visually inspected; not textured render validation.
| output | held RMSE | oracle source support RMSE | wrong-support share squared held error | worst 1% share | no overlap |
|---|---:|---:|---:|---:|---:|
| Valk A LATEST |.001623611|.001218793|52.35%|42.76%|4|
| Valk B LATEST |.001650574|.001209135|55.59%|42.99%|1|
| Hat A BEST_FIT |.003700286|.001642331|84.67%|65.40%|0|
| Hat C BEST_FIT |.003477347|.001654530|81.03%|69.08%|7|
Other outputs read from actual GPU results only. Oracle uses true support with learned logits for diagnosis, not deployment. Hat support errors remain dominant, conditional magnitude also nonzero. No claim of exact reconstruction, no multi-seed significance.
## Recommendation V128 (not implemented)
Retain V126 C or V127 control as explicit pinned baseline chosen before new runs. Prioritize native vertex skin latent complementing joint code, inspired by AniGen. Same trainable module widths/optimizer schedule, source-weight mixture arm vs H/XYZ-only capacity-matched control; preserve exact support/TV and mechanics, report vertex latent use via zero/permute and robustness. Continuous bottleneck first, then quantization; fixed dimension independent of J, no raw W, source support or joint ordinal lookup in decode. Distinguish privileged source encoding from deployable generation. Four channels not guaranteed injective for variable sparse mixtures; measure aliasing/conditioning and width ablation as needed. Keep joint-balance as demonstrated optional research lever, not combine it with representation change in first comparison. True CHAIN/PART, synthetic excitation, gate gradient and actual MIRA owner/trainer/ABI/Compiler/Factory integration still open. No promotion, shared16 or FLOW admission.
