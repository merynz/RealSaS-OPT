# BUSTED V132 actual margin stability audit — 2026-12-15 TRT
PR #779; protocol 77187f26643e1cff476646906b459f84f7a979a0. Research only; no owner dispatch or admission.
Run https://drive.google.com/drive/folders/1k1nHyo8a-a5RnvIspbJbpNXqMUehUhZT (20261215T121542525721Z). Initial retrieval RUNNING seven arms, RESULTS SHA d96416aca7718f381a0237a2b35e93d8df7190b872994a274d6e83392973ab4d; refreshed final PASS_V132_RUN_ONLY all eight x2048=16384 updates. Final RESULTS SHA256 830e46678c8e839960965ab62481a20dca331443ff5531523905b5f5b287ff5a matches STATUS, all seven earlier arms identical. Runner 100e2a969050f4fd18e8b6d5b60da5182e52385c4ad21c6738742b979a5eb7ff matches pin/result. All LATEST hard FSQ/weight replay, stored dual latent replay and fixed-context joint permutation exact. Same warm V131 B fit-selected checkpoint; no held selection.
| Actor/arm LATEST | raw exact | area TV | held RMSE | held max vertex | regressed | weak regressed | strong regressed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Valk A |15193/15670|.020137917|.000205826026|.00878887149|243|172|71|
| Valk B |15255/15670|.020085661|.000208178251|.0105712811|136|121|15|
| Valk C |15184/15670|.023067519|.000241056527|.0165822783|226|78|148|
| Valk D |15201/15670|.019643866|.000214536709|.0112350655|213|165|48|
| Hat A |18353/18830|.012448881|.000807256379|.0775854528|390|153|237|
| Hat B |18653/18830|.010297865|.000371297780|.0184724799|101|79|22|
| Hat C |18460/18830|.014248420|.000814280217|.0708225564|272|46|226|
| Hat D |18565/18830|.010833878|.000490405022|.0541504632|187|107|80|
B regression reduction 44.03%/74.10% vs A at matched steps. Valk B slightly worse held mechanics at LATEST despite fewer regressions; Hat strongly improved. C protects weak stratum but redistributes failure; both BEST_FIT and BEST_COMBINED_TV select step0, no promotion. D mixed: Valk latest lowest TV but not best fit mechanics; Hat intermediate. Reduced LR and annealing tested together, one seed, adaptive mining pools differ.
| BEST_FIT_MECHANICS | step | exact | TV | held RMSE | held max |
|---|---:|---:|---:|---:|---:|
| Valk A |2048|15193|.020137917|.000205826026|.00878887149|
| Valk B |1920|15345|.019438263|.000197226100|.00996980869|
| Valk C |0|15123|.022757925|.000224372187|.00932022052|
| Valk D |1664|15215|.019912625|.000204900290|.00885467493|
| Hat A |768|18572|.011717182|.000427245747|.0163327175|
| Hat B |2048|18653|.010297865|.000371297780|.0184724799|
| Hat C |0|18565|.012215459|.000496515893|.0423219712|
| Hat D |256|18560|.012449695|.000420324517|.0150400612|
B fit-selected lower held RMSE both, but higher held max than A fit-selected. Hat B BEST_COMBINED_TV step1920 18684/18830 TV .010224638 held .000396773256 max .0456798608, max weight .293754697 vs .750102997 at fit-selected2048. Valk B best TV also1920. No held-based selection.
## Independent actual audit
Four A LATEST/B BEST_FIT outputs (Valk B1920, Hat B2048) source factor, skin, latent, atlas hashes match final unchanged records; source W identity, normalized rows, support/joint counts, area TV and FP64 same-clip holdout LBS verified. CPU_AUDIT SHA256 831e28a0a322970a90dba1aae9d4799c1dc9777d66dafa2d65817ef84b9e9b74; four point atlases visually inspected, not textured renders. Other checkpoints GPU report only.
| output | oracle support RMSE | no overlap | wrong-support squared held error share | worst1% share |
|---|---:|---:|---:|---:|
| Valk A |.000174333721|0|30.47%|40.49%|
| Valk B fit |.000170614868|0|27.53%|44.49%|
| Hat A |.000351349934|0|81.62%|86.57%|
| Hat B fit |.000334933306|0|20.69%|59.15%|
Valk B worst vertex13769 true j33=.25,j34=.421875,j35=.1875,j59=.140625; predicted j34=.638938,j35=.177615,j59=.183448; max error .25, 43 rows >=.1. Hat B worst vertex7052 source j73=.750103,j96=.249897 predicted j96=1, max .750103, 26 rows >=.1. Native indices only, no anatomical inference. Low motion RMSE cannot guarantee exact support.
## Recommendation V133 (not implemented)
Preserve combined model; B lower LR promising, do not promote exact native reconstruction yet. Start common fit-selected B checkpoints (Valk1920, Hat2048) without held selection. Compare continuation at actual endpoint LR vs modest restart/anneal, and source-supervised fit-only worst-row support/magnitude repair (not actor lookup). Separate support/magnitude from mechanical tails; investigate missed high-mass pairs and use normalized deterministic single-joint excitation as separate diagnostic, no claim native clip coverage. No source mask at decode. No more indiscriminate weak margin pressure. Consider objective prioritization/gradient conflict, then quantization and shared16. Generated latents, active owner/trainer/ABI/Factory/Compiler/runtime and FLOW remain open.
B BEST_FIT checkpoint IDs not fetched in audit: Valk 102KeFBefpXq-4FKzmf0oGOOt4D2bKWKt SHA 523f93a08c5e953d9618fa36ffac922884a8719f9c8136416aa93cdaad37f035; Hat 1pTWZm7_-nTTneOwZGnDLAo7gs3Re65ML SHA 052728a72bb81e5ba2ffc82e4de2e78a5ea71ec76a423bab688c9a81ee786913.
