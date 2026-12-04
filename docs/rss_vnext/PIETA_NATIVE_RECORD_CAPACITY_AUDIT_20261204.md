# Pieta native record capacity audit — R15h

Exact source: existing historical SK190 V4 numeric teacher NPZ, SHA-256 `34e165f241ac98908725cb3420f6160ccfee2a98d425b2176daaae386195423c`. Verified against the V4 file manifest. No source bytes added to Git. This is a read-only diagnostic, not a source or model admission receipt.

Run:
```sh
OMP_NUM_THREADS=2 PYTHONPATH=. python tools/audit_native_record_capacity_v1.py /path/to/source_numeric_teacher_v4.npz --expected-sha256 34e165f241ac98908725cb3420f6160ccfee2a98d425b2176daaae386195423c --spacing .0625 .125 .25 --capacity 16 32 64 128 --output /tmp/pieta_record_capacity_audit.json
```

Actual geometry: 55,794 vertices, 72,781 faces, 495 joint nodes, seven archived poses. 279 multi-fan vertices, 56,073 corner fans, 36,723 boundary edges, zero ambiguous edges, isolated vertices, duplicate unordered faces and exact zero-area faces. Skin row max sum error 1.1920929e-7. V4 SLR and rig-class masks contain zero approved entries. Archived poses are preserved as values, not independently verified FK/LBS truth.

| Spacing | B | Records | Cross faces | Padded slots |
|---:|---:|---:|---:|---:|
| .0625 | 16 | 11246 | 35886 | 179936 |
| .0625 | 32 | 9889 | 29190 | 316448 |
| .0625 | 64 | 9417 | 26017 | 602688 |
| .0625 | 128 | 9269 | 24839 | 1186432 |
| .125 | 16 | 7649 | 30292 | 122384 |
| .125 | 32 | 6113 | 22215 | 195616 |
| .125 | 64 | 5459 | 17474 | 349376 |
| .125 | 128 | 5184 | 14949 | 663552 |
| .25 | 16 | 6130 | 27148 | 98080 |
| .25 | 32 | 4338 | 17905 | 138816 |
| .25 | 64 | 3580 | 12447 | 229120 |
| .25 | 128 | 3287 | 9321 | 420736 |

All 12 exact face, corner UV, native vertex field and pose-array roundtrips passed. Partition measured 0.283–0.385 s on the local CPU in the scripted run. Diagnostic frame is FP32 AABB center and maximum extent 2; no product frame qualification.

Separate full-face operator compute probe on the .25/B32 partition, random features/weights, width16/code24/heads4, seed1, chunk256, 2 OMP threads, torch 2.10 CPU. Opening .438s; pointer forward 8.143s; combined backward 8.640s; process peak RSS 596.1 MiB; finite input gradient. Count CE 3.4847, position MSE .0061097, STOP .70175, within 20.1846, cross 20.0141. Untrained count correct 66/4338. No optimizer step, no actual model fit, no free face quality claim. Record-level score evaluation upper bound 631,427,956 per teacher sweep; factored addressing does not remove total O(FP) work. Neither B nor width is selected as a final product parameter. Actual full-width codec / AXIS / MIRA fit requires admitted actor inputs and GPU compute lane.

