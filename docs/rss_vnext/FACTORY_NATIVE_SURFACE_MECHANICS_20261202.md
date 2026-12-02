# Native surface / mechanics integration — checkpoint 2026-12-02

Base: busted/factory-mainline-closure-20261201 @ cd641800130fed3cb32f630c7583f3401a09f82a.
This is a draft implementation candidate, not a production admission or a trained model.

## Reference evidence and deviations
- StdGEN public source: hyz317/StdGEN @ f1b0c822689dc2539f774bb73090a67c66e2e766 (see previous reference closure ledger for exact provenance; the existing H240 implementation is reused). StdGEN++ paper arXiv:2601.07660; unpublished implementation details remain unverified. The existing reference S-LRM field is the conditioning authority. This graph does not replace the body/head construction or appearance compiler.
- Meshy T2 arXiv:2607.28675: paper-derived independent implementation, not released code/checkpoint parity. Repository meshy-dev/meshy-t2 README announces source release preparation; no full source was verified. Preserve published 1024-wide/16-head 6 graph+self-attention pairs, 12 trunk/4+4 decoder blocks, 32 latent channels, 16-dimensional edge/face factors, 256 voxel context, 204800 surface samples, 10 Sinkhorn steps and 100/10/10 losses. Explicit vertex index, no coordinate welding. Native oriented sampling edge fraction, graph self-edges, 3D RoPE implementation, constrained rounding, voxel widths and stage-II capacity require qualification; do not claim unpublished parity.
- Rigel3D nchatzis/Rigel3D @ b8e29c6900c7928a0fce9c0eb43fb6791e0a4a9e, released inference source inspected at rigel3d/models/skinning_weights/sw_transformer.py. Separate bone and point streams, Fourier xyz+normal / endpoints, ordered surface/rig/bone attention and normalized cosine scoring. BUSTED uses explicit surface tokens and H240, not the upstream sparse-latent architecture or checkpoints. Native face/barycentric queries directly supervise same-surface skinning and optional LBS replay.
- TailorRig arXiv:2611.02902: existing body alignment, semantic auxiliary conditioning, AXIS causal grammar and chain mixture reused. Optional existing 4+8 reciprocal chain/bone block uses native graph geodesic in training and generated graph geodesic in inference. Exact released TailorRig training implementation was not available; graph-distance interpolation is an approximation. No claim of full TailorRig parity.

## Entry points
- native_surface_autoencoder_v1.py — native graph encoder and set decoder, edge/face losses, open-boundary NULL, deterministic assembly.
- native_surface_flow_v1.py — occupancy VAE, optional standalone scaffold flow, Sobol assignment and stage-II flow with existence, vertex count and classifier-free conditions.
- native_skin_query_v1.py — point/bone skin field, native barycentric targets, LBS, optional reciprocal geodesic context.
- native_surface_mechanics_v1.py — H240 -> surface support -> existing AXIS -> explicit surface flow/decoder -> MIRA -> RGB/semantic proposal.

## Deliberate integration policies
One shape authority: IRIS-derived surface occupancy is the default context; the standalone scaffold flow is a reference comparison, not a second shape generator. The support head is new, not signed-distance thresholding. It needs qualified native occupancy supervision. Frame mapping is a positive similarity, default scale 1.05; native and generated coordinates must be measured and qualified in the same frame. AXIS columns currently follow causal joint order; parent-to-joint bone endpoints and root convention must be independently qualified. The old FSQ event grammar remains; native MIRA does not consume its codes. This is not yet the replacement training grammar.

## Admission blockers
1. No complete source parity for unpublished architectures or independent production checkpoint verification.
2. No actual full-resolution GPU/real asset validation. Exact rectangular CPU assignment is bounded and needs scalable production OT. Dense attention and all-pair scores need measured memory/throughput.
3. Native vertex addresses are preserved, but topology preprocessing/orientation, disconnected fans and nonmanifold attachments require explicit qualified handling. Invalid fans fail closed; no repair/weld. Exactly coincident, indistinguishable disconnected components are not guaranteed to learn distinct identities.
4. Native skin loss has no generated-mesh correspondence dependency. This does not establish learning of mechanical identity, correspondence-free generalization or successful inference. Native and generated geometry/rig domains still need measured qualification.
5. Teacher contract, provenance, source weights and pose transforms, occupancy, bone roles, skin/AXIS grammar targets, losses/gradient ownership, stage schedule and checkpoint normalization remain to be finalized. No synthetic data is admitted.
6. Dual-branch integration, actual image conditioning adapter, production config, runtime/optimizer/checkpoint wiring, compiler topology/attachment receipts, XPBD, rendering/export and native integration dispatch remain open. Existing product graph remains unchanged.

Focused tests are wiring/operator tests with tiny profiles. Never treat them as production learning evidence. See PR checks for actual execution status.


## Subsequent native-domain correction (2026-12-02)
- `native_fan_partition_v1.py` is integrated in the native AE objective. All original face corners retain source vertex identity; new latent slots are returned with their own xyz/faces/source_vertex. Use those coordinates, not pre-partition vertex rows, for flow assignment. Splitting is not authorization to detach a physical constraint. Native reciprocal geodesics still read the original source indexed graph; duplicate fan vertices receive the original distance/component context with actual fan-domain area mass. Physical attachment and generated-graph equivalence remain unqualified.
- Private-source local audit: Pieta 55,794 native vertices -> 56,073 fan vertices; 72,781 faces, exact corner xyz/weights/joints/UV and seven source poses retained. This is deterministic representation evidence, not learned reconstruction.
- Correct indexed pose replay: apply LBS per vertex, then barycentric interpolation. The previous point-LBS expression is not equivalent. Controlled synthetic rotations on actual Pieta rest vertices/weights gave 36,292 of 72,781 face centroids with discrepancy >1e-5 (maximum 0.01051 in source coordinate units). Isolated local CPU counterexample passed with nonzero weight gradient. This is not a native animation replay measurement.
- Native AE accepts weighted causal AXIS joint features as mechanical identity input. This is a new integration choice, not Meshy T2 parity. Stage II must generate the latent from permitted inference conditions; no native weights supplied at inference. Coincident sheets with identical geometry and skin still need additional qualified identity evidence. Test fixtures exercise symmetry; full graph CPU execution remains unconfirmed.
- The 4+8 reciprocal path remains optional, and the newly adapted source graph versus generated fan graph geodesic behavior has not been qualified. Physical attachment, rigid socket and cloth dynamics must be admitted by the existing compiler rather than inferred from fan splits. Do not treat the current graph as a puppet release.
- Actions API returned no run for the checked push commits. No integrated test PASS is claimed.
