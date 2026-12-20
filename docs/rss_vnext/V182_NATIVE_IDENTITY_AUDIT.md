# V182-A — native address identity and latent distribution diagnostic

Status: **measured** on the 16 historical V181 parity packets; not FLOW training,
not an independent actor test, not a Factory gate, not product admission.
Baseline: merged PR #780, main commit 102893d67bdb4eefbecd9d1840fa19ce04996b96.
This is a diagnostic on the single selected RSS.vNext line. Preserve V181 as
the frozen referee, not a claim that the packet ABI is the best generative ABI.

## Identity lineage and scope
Identity was an old M4 research problem long before V168. See
`experiments/m4_identity_audit/VERY_IMPORTANT_AUDIT_M4_IDENTITY_AMBIGUITY_EQUIVALENT_SUBSTRATE_20260823.md`.
Do not treat the later raw address failure as the origin of the problem.
The product is a humanoid core with broad variable auxiliary structure, not a
separate nonhumanoid family. Do not force body template cardinality or erase
auxiliary, correction, garment, hair, accessory, wing or other valid mechanics.

## Executed evidence (private inputs remain private)

All 16 packet byte SHA-256 values match the V181 receipt, the per-actor report
matches the canonical receipt, all typed structure lane hashes and the common
decoder pins match. Source AXIS3 ledger hash matches the retained review pin.
All 16 ordered graph digests independently recomputed from the ledger's raw
parent arrays and stored order. Thus joint row-to-ledger correspondence was
verified before semantic retrieval. The source is not a new independent cohort.

| Measure | Result |
|---|---:|
| Actors / vertices / joints / records / faces | 16 / 219099 / 1129 / 20682 / 310348 |
| A19 positive anchors | 300 / 304 possible (98.68%) |
| Reviewed BODY-region morphology candidates | 684 / 1129 |
| Reviewed auxiliary morphology candidates | 171 / 1129 |
| Unknown morphology | 274 / 1129 |
| Unknown morphology with active skin support | 228 |
| Support occurrences using unknown-morphology rows | 114525 / 357312 (32.05%) |
| Explicit authored function labels known in AXIS3 ledger | 0 / 1129 |
| Actor-local occupied cells, summed | 1442 |
| Cells with multiple records | 1254 |
| Records in multi-record cells | 20494 / 20682 (99.09%) |
| Multi-record cells with different slot cardinalities | 1166 / 1254 |
| Multi-record cells with different raw joint-support sets | 763 / 1254 |
| Multi-record cells with different dominant support-count joint | 691 / 1254 |
| Distinct pivot pair distance <= 1e-5 anatomical units | 53 |
| Such pairs where both joints receive nonzero skin support | 17 |
| Pivot pair distance <= 1e-3 / <= 1e-2 | 61 / 63 |
| FSQ rows sharing identical full 4-code sequence with another row in same actor | 729 / 1129 |
| Exactly duplicate full articulation rows / surface rows within an actor | 0 / 0 |

Support occurrence counts are counts, **not weight mass**. A19 is a unique
19-anchor vocabulary, not an all-joint anatomical label. Three anchors were
reviewed as calibration-only due to native ancestry conflicts; one head anchor
was unassigned. Morphology is reviewed candidate supervision, not confirmed
authored function/DOF. Unknown is not a negative class or automatically AUX.
The 829 rows without positive A19 include 555 positive morphology candidates.
Native graph, skin and pose facts are different channels from morphology/function.

Pooled row-level covariance (actor/record counts differ; not a sample-size or
intrinsic manifold estimate):
| Continuous bank | width | effective rank (entropy) | PCs for 95% variance | std range |
|---|---:|---:|---:|---:|
| Surface | 256 | 3.28 | 6 | 0.561–4.553 |
| Articulation code (excluding xyz) | 64 | 1.82 | 4 | 0.174–2.399 |
| MIRA joint | 16 | 2.06 | 3 | 0.00309–0.846 |
| MIRA vertex | 16 | 2.27 | 3 | 0.0179–0.818 |
| AXIS reversible residual | 21 | 16.84 | 17 | 0.417–1.686 |
| Geometry residual | 3 | 2.63 | 3 | 1.943–2.932 |

These spectra motivate a scale and sensitivity experiment, **not** removing
low-variance directions. Identity may be concentrated in low-variance components.

Known-positive A19 retrieval: query each actor's reviewed anchors against
other actors' reviewed anchors (no unknown negatives). Raw Euclidean top1:
pivot 224/300, articulation64 300/300, MIRA joint16 76/300,
pivot+articulation 300/300, pivot+joint16 178/300. Fold-specific standardization
and regularized whitening also yield 300/300 articulation64. This is deliberately
not a withheld-model evaluation. The source encoder explicitly adds
`role_embedding(role_ids+1)` in `material_domain_v1.py::_encode_native_features`,
then exchanges graph/skin/surface information. So the native latent's A19
separation includes privileged teacher role conditioning; no claim of semantic
discovery from images. All 829 non-A19 joints receive the common no-anchor
embedding, not a unique auxiliary function token. Need test stable typed
identity vs role annotation availability, with geometry/graph/skin unchanged.

## ABI discrepancy before choosing a generative target
`MaterialRecordFlowV1` currently predicts only cell multiset + joint count
and continuous surface/articulation. It does not output the V181 typed
record/vertex/face incidence, FSQ, dual MIRA codes, raw joint support and
reversible residual lanes. Cell coordinate is not record identity. The
record chart is (cell, within-cell occurrence, local vertex), not a global
identity. Likewise a pivot or FSQ code is not a joint identity. Surface and
joint banks are permutation equivariant as sets only if dependent addresses
are transported consistently. A loss on an arbitrary row order is not by
itself an identifiable correspondence objective.
Do not treat digest, file bytes, raw ID ordinal or source-only feature as a
generative target. Derive hashes from the validated generated graph/packet.

## V182-B preregistered next experiment (not executed)
Use the restored exact V181 native owners. CPU first; GPU only if budget requires.
Freeze model/codec; no original source truth enters the decoder. Use fixed
private packets and baseline source replay; distinguish representation
interventions from source labels and test all actors, both successful and HOLD.

1. Reproduce baseline source-free V181 decode from each packet. Log graph
   identity, support and face counts, bind and reference geometry, actual
   held command metrics, duration and memory. Exact decoder pins required.
2. Relabel actor-local indices only: fully transport record permutations
   (especially within one repeated cell), vertex address and incidence;
   transport all joint-bank order, parent references, raw support and code
   rows simultaneously. Compare after inverse relabeling against baseline.
   Use independent expected reindexing, not a hash regenerated from a faulty
   output. Contrast intentionally partial swaps. Separately measure strict
   codec HOLD vs physical invariance of a valid reindexed graph.
3. Continuous perturbation interventions by bank: in raw scale, per-channel
   standardized scale, and covariance eigenspaces (large and small variance
   directions); deterministic seeds, std 1e-5, 1e-4, 1e-3, 1e-2 in the
   declared coordinate system. For every perturbation retain the exact
   typed structure and raw support; measure first failing owner/pin, raw
   parent address accuracy, skin TV/support, geometry and held-motion
   deterioration relative to the packet, not just latent MSE.
4. Native role-gauge ablation: re-encode the same independently bound source
   with A19 inputs masked or transported, without mutating Factory truth.
   Compare the coupled surface/articulation endpoints, graph, and mechanics.
   Distinguish encoder role conditioning from independent decoder role
   proposals; no synthetic positive labels. Audit morphology/function coverage.
5. Only after the sensitivity and address tests: single actor fixed-oracle-D
   conditional flow on the existing owner. First isolate continuous base
   latents, supply downstream required typed/dual/residual lanes as declared
   oracle inputs; then train each missing lane or change representation.
   Compare straight Gaussian rectified flow (existing baseline), per-bank
   standardization and regularized whitening; same capacity, seeds and FLOPs,
   report per-bank gradient norms, endpoint errors and actual decoder output.
   A deterministic stored-endpoint baseline is the oracle ceiling; one actor
   is a memorization/representation test, not distribution generalization.
   Use fresh noise seeds and a fixed integration budget; separate training
   loss, generation success, invalid graph/structure and HOLD rates.

Then two–four contrasting humanoid/auxiliary actors, independently withheld
actors, D prediction and coupled generation, only then IRIS/DINO/TRELLIS
conditioning comparisons and Factory scale. Candidate changes to H, D, Z,
training, routing, normalizing and structure-aware losses are allowed when
data requires them. No learned Factory reviewer selected. No bulk training
or native gate change. Compare reference papers/implementations in the actual
representation and training stage after these controls.

## Reproduction
This is a private read-only measurement; the audit utility contains no actor
IDs, checkpoint bytes, assets, ledger, or private paths:
```sh
python experiments/v182_native_identity_audit/audit.py \
  --report /private/parity/RESULTS.json --packets /private/parity \
  --ledger /private/AXIS3_REVIEW.csv --ledger-sha256 PINNED_LEDGER_SHA \
  --out /private/V182_A_RESULTS.json
cd experiments/v182_native_identity_audit
python -m unittest -v test_audit
```
Four NumPy-only synthetic checks passed, plus the full private 16-packet audit.
No actual frozen-decoder perturbation, optimizer, new image pipeline, or
independent model assessment ran in V182-A.
