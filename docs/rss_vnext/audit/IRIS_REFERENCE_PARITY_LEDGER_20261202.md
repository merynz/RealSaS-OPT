# IRIS reference-system audit — working closure ledger

Status OPEN. Factory freeze=false; worker dispatch=false; no production admission.
Pinned StdGEN code f1b0c822689dc2539c774bb73090a67c66e2e766; paper https://arxiv.org/html/2411.05738 (especially Appendix E/F/G);
StdGEN++ https://arxiv.org/html/2601.07660v1 (§III, IV-A–F, V-A–E).
BUSTED main c0d52dfc4149a3dab97f89c37cd11ba8d805666e; working branch c4557fef945b85067c294167d54b695b9cbb18b0.
The companion JSON enumerates ALL 82 upstream blobs and 158 BUSTED candidate consumer/teacher/test files. Source-inventory and static/partial inspection are not behavioral coverage. 25 upstream files have identified inspected mechanisms, not full audit sign-off; other nonempty files remain inventory only. No claim of source availability or implementation parity for StdGEN++ private code. No fictitious green percentages.

## Governing rule
Retain the reference mechanism as a coupled group unless a specific product need or measured failure motivates a change. No arbitrary hyperparameter substitutions. Historical work is evidence, not automatic approval. EXACT means matching complete executable semantics plus qualified forward/gradient/checkpoint/teacher behavior. OPEN includes all discrepancies and inaccessible source. PRODUCT EXTENSION must have explicit necessity, scope, mechanism and validation. Paper/code discrepancies require a declared interpretation (not silently resolved). Legacy checkpoint isolation is a software compatibility policy, not a quality claim.

## Full mechanism ledger
Every row below is OPEN until its listed comparison is executed/qualified. PATCHED means changes committed, not exact system parity. Paths are shorthand for the pinned source tree and models/rss_vnext (IRIS core under experts/iris/vnext). No isolated operator success closes its dependency group.

| ID | Reference mechanism / evidence | Current consumer and status / work |
|---|---|---|
| F01 | E / Blender source traversal, asset/material parsing | native Foundry; independently reviewed native addresses and rights; heterogeneous input necessary extension; complete renderer parity open |
| F02 | physical A-pose arm rotation + original/random poses | source pose programs/native clips; no arbitrary bind-pose replacement; role-aware anatomical extension, replay still open |
| F03 | canonical object normalization, orthographic projection, margins and crop | virtual camera / native source frame; metric 13 vs reference camera16; fit-safe crop extension; coordinate conjugacy open |
| F04 | 8 orbit, poles, 5 head views, 20 random camera views, exact selected six | render dataset; all bank framing, camera ordering and train sampling open |
| F05 | source shading/outline augmentation and removal policies | appearance replay tools; preserve authored paint, distinguish rendering augmentation; full material fidelity open |
| F06 | three cumulative source renders, per-pixel semantic masks | source_layer_truth / StageAB court; explicit role order, alpha validity and unknown masks; product equipment and head identity need decisions |
| F07 | StdGEN++ head crops, multiscale closeups, captions, disjoint texture targets | no complete consumer/binder; head and facial texture truth open; text input not automatically mandatory for image-only product |
| A01 | SD2.1 U-Net + identically initialized ReferenceNet | active SDXL paired LoRA, reference A local prototype only; replacement/adaptation justification and real pretrained path open |
| A02 | CLIP image projection vs separate reference VAE latent | active DINO token compressor; not equivalent, audit visual encoder, scaling, frozen parameters |
| A03 | clean reference at same timestep, layer-aligned K/V bank write/read | local tested prototype, production A still lacks; do not misrepresent v4 residual as reference |
| A04 | fixed prompt for ref, zero global image for CFG uncond, ref kept | active paired sampler; missing exact CFG and text/vision path, open |
| A05 | timestep sampling, noise objective, zero-terminal SNR, DDIM | active Stage A epsilon-only; reference scheduler config/training target audit open |
| A06 | progressive 512/768/1024 and LR 5e-5 then 1e-5 | active fixed pair trainer; progressive curriculum and actual source render binding open |
| A07 | image alpha and compositing | product alpha extension; straight vs premultiplied, unknown/white background and latent mask consequences open |
| B01 | single canonical front | branch single-ref cache path patched, production A/B construction and bundle still paired |
| B02 | six views, paired RGB/normal, distinct task prompts | MVAdapter separate modality groups; actual prompt embeds and camera conversion open |
| B03 | noisy image latents concatenated to clean reference latents on channels, image global projection | active _ref feature cache is not same mechanism; reason for choice unproven |
| B04 | class target one-hot repeated into CLIP class conditioning | branch learned semantic level context tokens, not same injection; baseline missing |
| B05 | three levels independently denoised from same initial noise | branch three-seed wrapper; real scheduler RNG and bundle path qualification open |
| B06 | same-camera RGB/normal joint attention | branch joint-KV operator and isolated CPU tests; residual placement and upstream checkpoint variant not verified |
| B07 | rowwise multiview attention, CFG packing, normal/color order, self/CD placements | active native MVAdapter differs; exact checkpoint config inaccessible; all modalities/cameras and no CFG mixing must be tested |
| B08 | view sampling, scheduler and guidance | upstream DDIM vs native ShiftSNR, sampler differences open |
| B09 | progressive 512/768/1024, constant 5e-5 | active warmup2000 MVAdapter, training recipe mismatch open |
| B10 | RGB/normal supervision and background conventions | source_training/court; source camera/normal/alpha actual correspondence, transparent material support open |
| C01 | pretrained InstantNeRF ancestry + exact weight keys | pretrain court exists, original checkpoint incompatible with current graph; no proof of pretrain transfer |
| C02 | six generated level0 RGB at 320 only | active frozen DINOv2 L14 reg4 448 + normal adapter + original pair memory. Original observed input and normals potential product extensions but not proven necessary; separate controlled baseline required |
| C03 | DINO ViT-B/16 768 features, camera16 MLP SiLU + AdaLN within blocks | active 1024 DINOv2, camera13 post-encoder additive projected memory; open, not equivalent |
| C04 | 32-to-64 triplane, width1024, 16 heads,16 layers,80 channels | principal dimensions match; compare full tensor order/init/projection and pretrained graph |
| C05 | cross->self->FFN pre-norm; attention bias false, learned query only, independently initialized blocks; final eps1e-6 | PATCHED new config cross-first, no extra positional MLP, no attention biases, independent layer init; local order/gradient tests 2 PASS; memory dim and independent projections still open; legacy config explicit |
| C06 | LoRA rank128, all indicated Q/K/V/out, original InstantNeRF initialization | current default8 and cap64, stage freeze differs; must change with C01/C03/C05/C07, not isolated |
| C07 | concatenated tri-plane sample coordinates, zero padding, align_corners; NeRF / mesh independent decoders | current shared H residual LayerNorm MLP, border pad, linear heads; preserve H for downstream mechanics but need reference geometry/readout branch compatibility, axes/reduction/init audit |
| C08 | NeRF ray box intersection, stratified coarse + importance fine 64+64, midpoint integration, density activation | existing prebuilt rays and sample integration differs, renderer and source camera builder open |
| C09 | peel alpha keep-mass, paper original semantic p vs released code masked-renormalized p | paper-compatible keep mass implemented; code-v-paper discrepancy and semantic posterior CE reduction remain OPEN |
| C10 | RGB range sigmoid*1.002-.001 and white composite | current sigmoid/clamp; assess actual reference output numerics and LPIPS scaling |
| C11 | semantic class weights hair1.255 face1.758 body.913 cloth.650 | PATCHED for exact baseline names/order; product anatomy/garment/equipment/hair_fur intentionally not positional remap; product class weights need explicit decision based on source statistics |
| C12 | VGG LPIPS, MSE RGB/mask, lambda2/1/1, view-wise sum vs reduction | scalar coefficients PATCHED; per-view mask/LPIPS shape corrected earlier; actual VGG checkpoint/reductions/unknown mask extension open |
| C13 | stage1 all, stage2 layered, stage3 layered/full, resolutions192/144/512 and lr4e-5 | trainer gates partially patched; actual stage schedule, source view sampling, trainability and transition open |
| C14 | signed equivalent f=max(f,max excluded-max kept); all-role identity | existing dense baseline equation, isolated halo operator patched and locally tested; exact sparse path open |
| C15 | 100x100x150 cells with extent aligned to triplane (reference code 1.4,1.4,2.1), grid deformation tanh/(Z*multiplier) | active 24 coarse and [-1,1] free-room scaled delta .03; must jointly align coordinate frame, camera, field and grid; no arbitrary isolated scale fix |
| C16 | FlexiCubes parameters decoder .1 raw, weight scale .5, 12/8/1 split | current .99 and different decoder; normalize exact raw and axes with C15; actual pinned upstream operator tests open |
| C17 | deviation MAD + .1 L2 of raw FC weight | PATCHED scalar deviation .5 and explicit raw square mean weight .1 (paper F and InstantMesh get_geometry_prediction). Exact upstream trainer grouping/reduction unavailable. Current raw scale not yet C16-aligned; not claim numerical equality |
| C18 | depth L1 .5, normal dot .2, GT mask; differentiable AA raster, pixel/camera space | scalar PATCHED. PyTorch3D/BUSTED raster is license-conscious substitute; normal flat/smooth, depth conventions, alpha and AA gradient parity open |
| C19 | reference training zero-sign repair | intentional product constraint: no synthetic shell certified or released. Need independently gated training recovery vs true absent scope; not silently skip hard examples |
| C20 | StdGEN++ coarse dilation k3+nearest active region, 256x256x384 | existing exhaustive sparse sign scan and cap100x100x150; different method, thin/small geometry coverage experiment and resource policy needed |
| C21 | StdGEN++ head branch LoRA128, six 320 face crops, mask10, 180^3 extent.25 | missing integrated face branch, crop/coordinate join, masks/source receipts; no arbitrary face implementation before §IV-B fully mapped |
| C22 | StdGEN++ hole loss eq14, lambda1e-4 | missing; paper sign(-)= -1 but BCE normally target0/1; clarify code/interpretation, exact directed adjacency and qualified signed subset; never fill real garment opening or apply to UDF |
| C23 | StdGEN++ texture decomposition video diffusion 3 layers, 512, two independent 50% augmentations | no equivalent actual train/sampler consumer; Factory true iris/brow/lash/base skin layer and hidden appearance validity; optional product eligibility cannot substitute generated GT |
| C24 | independent SDF/UDF domains, native incidence, dynamic context | deliberate broader product geometry/teacher extension, separate baseline compatibility; current variable field-only route not complete extraction/M* |
| D01 | inside-out generated normal/mask optimization | existing realsas_inside_out_refinement; fixed topology Adam, not full reference; generated guidance not native truth |
| D02 | collision nearest inner vertex cubic, lambda100, hair mask10/normal1 | existing cubic operator, defaults collision1; exact weighting, all layer render/guidance correspondence and hair mask missing/undemonstrated |
| D03 | remesh split/collapse/flip, reference custom optimizer | actual reference refine/opt.py/remesh.py/mesh_refine.py not fully audited; current fixed topology is different, avoid accidental product impact |
| D04 | ExplicitTarget Optimization, multi-view normal consistency | current refinement not equivalent; open |
| D05 | final multiview backprojection / UV/texture map, unseen/occlusion | existing 2D graphics/presentation and source provenance extension; reference UV/backprojection not proven |
| E01 | actual release bundle A+B+C+refine consumer | active product bundle/construction still two-source; branch changes not proof of main pipeline; integrate end-to-end, exact checkpoint graph, real data/GPU, no release |
| E02 | dataset split99:1, 2D and 3D eval, SSIM/LPIPS/FID/CLIP, 8 view aligned | native source family leakage control and real evaluation open; no toy metric substitution |

## Current work verification
Local 3/3 CPU tests (copied operator class and weighted NLL): cross-first numerical parity to explicit pre-norm arithmetic within 3e-6/3e-7 (max abs difference 2.38e-7), gradient route, old-order different output, checkpoint recompute, weighted CE arithmetic. Constructor and historical checkpoint tests added to repository but not executed in full checkout. New reference attention profile modifies config/state keys; old missing config field maps explicitly to old order; old architecture digest omits legacy field. No real pretrained checkpoint loading or GPU run. Broad role schema intentionally retains explicit unweighted policy if no class vector supplied, OPEN not approved. New default C coefficients change training policy hash; old optimizer resume must not silently accept them. Raw L2 coefficient grouping pending reference training code. No Actions manually triggered; main unchanged.

## Next closure order (dependencies, not cherry-picking)
A reference A exact input/conditioning/initialization and active consumer; B complete conditioning/sampler/attention config and levels; C01–C13 as one representation/render/training family, then C14–C22 as coupled extraction/loss family; C23 and D01–D05; Factory record requirements and actual trainer inputs for all; full release graph and native canary evaluation. No AXIS–MIRA transition until all reference rows closed or consciously approved exceptions, and main actual code qualified. No freeze or worker dispatch from this ledger.
