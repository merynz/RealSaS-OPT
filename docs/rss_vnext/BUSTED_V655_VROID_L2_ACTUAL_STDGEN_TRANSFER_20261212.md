# V65.5 — actual VRoid F07/F04/F05 court and StdGEN transfer boundary (2026-12-12)

## Actual execution
Drive BUSTED_V655_VROID_F07_F04_F05_COURT/20261212T121022345500Z,
folder 1CvtgPMAeVfAxnv6MR1ugtR8V8_AN7D9g. STATUS 1sVTjXqHJRM90UcDD9v9L81wuEr3eDn-f,
RESULTS 1tZoBrXvRXmn4BN4RKnpsj6JB8DyGzAvZ byte SHA256
2013b42c91094181c6316ee38601d34339405f17dee3c24f145461e3881b8fe4
matches STATUS. Exact code b415ecb390eb7cbd42bed31d1c846e1d16c582eb.
Prior F00/F02 reused, not rerun. PYTEST 1UJiCS405d6SLaUZi-qzdKPtjScSRLPDq:
8 passed in 5.66s. Both F07/F04 PASS_CANDIDATE_ONLY; F05 RENDER_CANDIDATE_ONLY.

| Model | F07 FP64 max L2 | F07 FP32 max L2 | L2 faces | Excluded |
|---|---:|---:|---:|---:|
| 4522828981943316565 | 1.5131783166450685e-7 | 4.702529158818195e-7 | 10882 | 14006 |
| 7420377494869812317 | 1.1175074465618706e-7 | 3.830487173495416e-7 | 10882 | 13970 |

Binder pins 3b181cca9c56298da9727a49c9363396bd4236c32645e6af65490f1a0f829f91 /
73c4ff43a8721ab544c532d76fefef0b895ed9f23890682ddf75e2d0dec2f6bc.
No authored motion states. L1 WITHHELD_UNKNOWN. Actor folders
1tu5-zQqX0vqWvz4vzQGeol-KmnqqZ69n / 1YWw58275EXJPkt9WJe2G4Qw4O9g5DwaS
contain TRS targets, render arrays, plans, membership, scope and reviews.
All 48 PNG bytes independently hash-verified against four receipts;
receipt byte hashes match RESULTS. 512 square, 24/24 paired RGB/normal
alpha byte equality, 24/24 nonempty, outer border alpha zero. Reported
projection maximum 3.659339149475471e-7. Actual image montages inspected.
No obvious full-limb gap in L2 normal views at this resolution. This
does not qualify topology completeness, camera, ray, pixel owner or
source normal transport. Existing color/normal policy is not MToon
shader parity or authored smooth normal truth.

## Appearance evidence
Both L2 images contain baked clothing in source body base-color;
actor A green top, underwear and boot appearance; B dark top/leggings
and facial mask appearance. Not evidence of retained garment mesh.
Original GLB hashes checked. Both selected material 9 points to image 15
(Body_00_SKIN, 1024 square, alpha 255 throughout). Exact embedded
image byte hashes 61471bbf9da35693afd8bbb3054870aafd6abd71f76ed1204f4b36a8f29ea6e3 /
f29a8e549e079218ee51bbabc7245c971affb5eddd1367942d79e521d954988d.
Face material 7 image 11 (512 square) hashes
8a2054659a539534eef54fc297716e34bbcd6591401f635ed00e8693c2fd320a /
4a01be8cc745e767493d6bf7a7e7b60c8312980a27af454e1ae8f2e599128ab3.
Second face contains painted mask. Distinguish actual native
material color from counterfactual clean/anatomy-only appearance.
Neither is automatically erroneous native material supervision.

## StdGEN / StdGEN++ primary-source review
- StdGEN (CVPR 2025), https://arxiv.org/html/2411.05738,
  Appendix E, Sections 3.1-3.3, 4.1. Base is minimally clothed,
  explicitly including shoes and underwear. Reject nonlayerable
  assets; incomplete base connectivity disqualifies base-only
  supervision, not all upper-layer supervision. Three nested
  semantic render configurations. A-pose, orthographic views,
  RGB/depth/normal/semantic. Their source set: about 14k VRoid
  candidates, 10811 filtered. Public inference and render code:
  https://github.com/hyz317/StdGEN (README dataset section;
  blender/blender_lrm_script.py examined). Not an unrestricted
  raw VRM redistribution or license grant.
- StdGEN++ https://arxiv.org/html/2601.07660v1 Sections III, IV-C,
  IV-D, IV-E. Same 10811 source characters expanded into Anime3D-EX.
  Separate head-focused branch, semantic subset extraction,
  layered image/mask/semantic then mesh normal/depth supervision,
  hole-fill regularization on predicted thin structures. Facial
  texture decomposition with generative multi-frame inpainting
  and independently layered targets. Not demonstrated recovery
  of exact missing source body texture or mechanical attachment.
  No extrapolation of this face method to arbitrary equipment.

Sir correctly redirected to this reference. Correction to previous
overstrict interpretation: minimally clothed is not naked anatomy.
Underwear/shoes alone are not a StdGEN rejection criterion. BUSTED
must distinguish native physical carrier from depicted appearance;
do not replace existing SLR taxonomy or L0/L1/L2 ABI by the paper's
taxonomy. Proposed contract: per-face membership/geometry, surface
role, source appearance, counterfactual appearance and independent
removal/attachment instance evidence are different authorities.
A painted garment is not a separate mechanically removable surface.
A valid L2 geometric selection need not carry clean L2 RGB evidence.
Retain exact authored texture where its observation scope permits;
never erase it or synthesize ground truth. Missing clean appearance
remains unknown, not a negative label. Minimal-base compatibility
and strict clean removable appearance require explicit different
review definitions; do not relabel previous receipts silently.

## Actual connectivity diagnostic inspired by StdGEN Appendix E
Independent SciPy 8-neighbor components on all 24 actual alpha images,
thresholds 1,128,255 (our explicit screening thresholds, not claimed
the authors' exact implementation). Both L2 front images have one
component at every threshold. At 128 all twelve L2 views one
component, largest fraction 1.0. Front counts 29878 / 30828.
This is image connectivity only, not closed topology or complete
occluded geometry. No new Blender render needed.

## Model owner boundary and next work
Read native_reference_batch_files_v8.py, reference_image_supervision_v8.py,
realsas_native_stage_b_trainer_v1.py. Current Stage B requires shared
RGB/normal alpha validity and independently qualified image review.
Actual native_stage_b_objective_v1 concatenates six normal + six RGB
images, VAE encodes and denoises with unmasked min-SNR MSE; it does NOT
consume batch.valid in the objective. Do not claim pixel masks already
solve partial modality training. A branch-level masked loss alone
may also leak through coupled input/view attention. Keep unqualified
L2 RGB/Stage B withheld for now; geometry and exact normal/alpha
candidates preserved, no automatic new registry authority.
Next: inexpensive VRoid source triage for complete minimal base and
clean/separate appearance, select a genuinely compatible example;
derive explicit channel eligibility in existing owners, audit
coupled objective before any partial-modality change. L0 valid
native source observation is separate from L2 clean appearance.
Equipment must retain independent source role and material/instance/
mechanical evidence, not infer attachment from visibility ordering.
No repeated F00/F02/F07/F05, GPU, CI, merge, teacher/training admission.

Local audit SHA256 PIXEL_AUDIT.json
127d4a19225b295298a91bc593686aa0c0e6a5f6075495e70939e7931521dfbe
SOURCE_APPEARANCE_REVIEW.json
1dd8bcf53f0c0aada522dae1cd96ff6656ae3d686cc3f9ab3536c6042746850a
CONNECTIVITY_DIAGNOSTIC.json
1de753e8f36d39f706cf7d1653fdc0b6a18a2b6cffbd93d252fe92d08c964fd4
A_L0_L2_ATLAS.png
0710159089a2277ca1fb61dc94724ae03f6aad16d461927b16fd715ffc00a878
B_L0_L2_ATLAS.png
8e8d2b49da3d587862e5f5d03dab3443ed9e18e9860a9febc15af9c96459ec4e.
Local audit artifacts not uploaded to Drive; original renders are
already in the exact Drive court.


## Product-owner clarification — 2026-12-12
Supersedes the overly strict clean/undressed L2 interpretation above.
BUSTED targets coherent all-view 2D animation backed by editable native
geometry and practical mechanics, not exhaustive human anatomy or
high-fidelity physics of every garment. L2 anatomical core may retain
minimal clothing and fitted/baked appearance (underwear, socks, fitted
garments, body-painted detail); no obligation to reconstruct a hidden
surface or create an independent deformable/removable instance for them.
Native geometry and texture preserved. A body-core appearance is not
invalid just because it depicts clothing. No fabricated clean texture.

Distinguish existing contracts:
1. Stage B F04/F05 NativeRenderMembershipOnly.v2: nested native face
   selections and coherent RGB/normal/visibility, independently reviewed.
   No physical role, instance or attachment requirement for L2.
2. Native material SLR: role and instance relation readouts, independently
   evidenced. AXIS/MIRA graph and skin, optional attachment/control/physics
   supply mechanics only to the extent required and supported. Same role
   does not imply same instance, and separate geometry does not imply a
   separate mechanical DOF. Anatomical appendages may articulate.

Factory must retain explicit actor-by-actor human-directed visual AND
mathematical review of standardization outputs before automating/admitting
the heterogeneous dataset. Numerical failure should be investigated
for importer/transport/render defects, not treated as immediate source
rejection. Unknown unavailable optional channels withheld, valid channels
retained. Do not impose common source production methods or reference pose.

For the two existing VRoid courts, painted/fitted clothing is no longer
a reason in itself to withhold L2 RGB. Re-review existing 48 PNGs and
source evidence under the clarified minimal-core contract; do not rerender
successful jobs solely to remove baked clothing. Review L1 membership
separately, and retain independent image/normal/camera/rights qualification.
This clarification is a product decision, not a minted registry row or
an assertion that every current image meets all remaining evidence gates.
The existing Stage B objective's unused valid mask remains a distinct
open issue, not a requirement to introduce partial-modality training
solely because clothing is painted on the core. No training/teacher
admission, CI or model changes in this clarification.
