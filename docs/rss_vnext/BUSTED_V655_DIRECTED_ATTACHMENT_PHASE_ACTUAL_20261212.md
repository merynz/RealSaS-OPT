# V65.5 — directed material response and held-out clip gap (2026-12-12)

Candidate-only evidence. Original pair addresses and endpoint order from
reviewed material hypotheses, not new hosts/contacts. First endpoint
is held surface, second counterpart. Influence direction is graph/LBS
support, not physical force direction or coupling law.

## Implementation
2a23d220727dae37ee9731fc3ee3ac5fef35f034:
tools/truth_foundry/native_attachment_direction_phase_v1.py.
Exact positive skin support of corners with positive barycentric
coefficients propagated through descendant graph: NONE, FIRST_ONLY,
SECOND_ONLY, BOTH. Zero beta corners do not contribute; tiny positive
weights must not be thresholded away. Mass is diagnostic.
For valid carrier charts, predict interior gap from immediate previous
and next samples of the SAME clip, using actual time fraction. Compare
fixed reference gap and held-out prediction in chart units
A_target*(g_prediction-g_actual); exclude reference-as-held-out from
aggregate. Offline two-sided interpolation, not a causal predictor,
contact/release label, phase segmentation, extrapolation or teacher.
2911717f1493bacb04e20c299043cdf823386b8c adds tests, local isolated 3/3 pass.
Readback code blob 01cd72d29696118414f165a2917fea17281c9c57,
test 402dbbcc7a23a5b97d1a19fcc012ead3cc365edd (local import path differs).
No complete package CI or production dispatch.

## Actual three-actor court
Cohort attachment results Drive 1f8zwsazSmy6ub5ivASKZ2Zrda7mMRjkh,
byte SHA 0451c467bc5b32ad092edea2ba75b14ad96d8a29662873aeae217ba8adcae662.
Each actor all 21 binder arrays and all 6 attachment arrays checked
against identity; canonical identity matched cohort pins; state ids
and binder joins verified. 54 states, seven material pairs.
SK363 binder f7fd3a9e8460488d5f3b5bb671c0625ffb8216a271aa7e39ef5222f88f7cc710,
attachment 25ec2300dcd7fe9c134ce66b150877b1d610dec04ce0a8e00c5e2ea0a81c9c92.
SK332 binder fc4de3ec88bfc4150a7e773e8220add7e194be102bbaa2dbfdc343dc8ab9903b,
attachment 043eb4b54063f8079a92868611ca282b9fa03c8f03487b625399d9ea8051e582.
SK274 binder 03af1a2629553fe889020aca73ef9b4ddc0c85c636231ebe0e52ae938cb82897,
attachment 6ac80d5cd6121de6cad31a308af76ee035a30d250e41ae352a77f372ca6a9885.
Exact attachment folders under 1UTtWBBvQiQO9A6-k-CCzaL4hVnAPNrto:
SK363 1DzHABsKNX06T4n2txZb4z98LSZwFIDMw;
SK332 13cobMrpnn2i6weezj0irPTOu9UvvRj1D;
SK274 1xsmSEPxgM8X6CnY6pYpjXuTPdjrkd5mn.

Independent NumPy native FK and compact exact corner LBS point replay
max abs 6.661338147750939e-16. Each action's largest consecutive
same-clip parent-local rotation (>0.1deg exploratory threshold)
isolated at its source sample, holding T/S and all other locals fixed.
Hybrid trial, not authored independent actuation or legal DOF.
323 pair-action measurements: 260 neither, 21 held-only,
19 counterpart-only, 23 both. Opposite or neither support endpoint
displacement exactly zero throughout. BOTH not necessarily common
rigid transport. No observed >0.1deg exclusive trial for Link sword;
unknown, not locked. SK274 counterpart-only max .0318653082,
held point unchanged; Baron left wrist counterpart-only max
.0119140108, held-only .0142857994. Full geometry point-cloud
atlases opened for three actors. No collision or renderer qualification.

| Pair | Fixed reference RMS | Held-out linear RMS | Linear better /15 |
|---|---:|---:|---:|
| Baron weapon/body | .0069436792 | .0015284995 | 15 |
| Baron left wrist | .0046195222 | .0019996627 | 13 |
| Baron right wrist | .0029052332 | .0005990931 | 15 |
| Link sword | .0000066321 | .0000001026 | 14 |
| Link shield | .0440818726 | .0036009591 | 15 |
| Link scabbard-like | .0279742832 | .0015636886 | 15 |
| SK274 weapon | .0009154028 | .0000505833 | 15 |

102/105 comparisons improve; samples not independent actors.
Time-varying measured relation describes authored replay; no
static socket, physical contact/release, phase, stiffness or control
law authority. Near-zero gaps can be accidental proximity.
Preserve valid native TRS/MIRA irrespective of unknown optional
physical constraints. No new optimizer; reuse native adapter for
explicit goals. All gates unchanged, no CI/GPU/merge.

Local RESULTS.json byte SHA256
d39dd2fef9e854dc829d1fbfb93194c61cbe79cdf3893f26c7895237f82365de.
Atlas hashes SK274 29f622ede2e34e4ee3ee61322dcda833eff8cc6040f3ffda406f5aab09b8b4a4;
SK332 be09c508aafa257864e47412b917bd994adc717a740b07e3780162184fdb4127;
SK363 f5dd0eb101b09cc1538948bdf6228ac0e21a973f0ae01625b628b267dbf1dc5b.
Local artifacts, not uploaded to Drive. Next assess A/B exit
contract, complete remaining path cohort, then L2/SLR rather than
demand unavailable physical labels.
