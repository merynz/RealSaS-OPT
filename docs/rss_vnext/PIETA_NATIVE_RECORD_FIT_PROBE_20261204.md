# Pieta full-actor diagnostic optimization — R15j

This is an optimization probe of the current native record codec, radix-8 pointer and reciprocal exchange modules, not a second product model or full AXIS/MIRA reconstruction. Existing historic V4 numeric source NPZ pin: `34e165f241ac98908725cb3420f6160ccfee2a98d425b2176daaae386195423c`. No source bytes or learned weights are committed.

Run the diagnostic with the existing source witness:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. python tools/probe_native_record_fit_v1.py /path/to/source_numeric_teacher_v4.npz --expected-sha256 34e165f241ac98908725cb3420f6160ccfee2a98d425b2176daaae386195423c --steps 32 --chunk 1024 --seed 1 --output /tmp/pieta_record_fit_probe_32.json
```

55,794 vertices, 72,781 faces, 4,338 records, 495 joint rows (39 with zero skin support), .25 diagnostic cell spacing, B32, width16, code24, heads4, one reciprocal layer; CPU torch 2.10, AdamW LR .003. Encoder inputs numeric descriptors only. The articulation position proxy is a skin-weighted surface centroid and not an anatomical joint pivot. The fixed dot-product skin readout is not AXIS/MIRA or an FSQ/pose loss. Teacher-forced vertex counts used in losses only.

| Metric | Before | After 32 updates |
|---|---:|---:|
| Count CE | 3.51645 | 2.87043 |
| XYZ RMSE (normalized frame, teacher-forced) | .133743 | .122509 |
| Within-record pointer NLL | 17.05988 | 11.95241 |
| Cross-record pointer NLL | 19.43926 | 16.45417 |
| STOP loss | .701445 | .683303 |
| Diagnostic skin NLL | 6.20669 | 4.52127 |
| Total diagnostic loss | 47.51997 | 36.98187 |
| Exact record counts | 88 | 1043 |

All 32 optimizer updates have finite gradients and nonzero reciprocal decoder attention gradient norms in both directions. Sum of evaluation/update times 76.51 s, excluding free emission and setup. Majority count B32 baseline 845/4338; peak count accuracy 1104/4338; final 1043/4338. Free-running count 105,341 versus 55,794 native. Face emission **HOLD: MATERIAL_POINTER_OWNER_BUDGET_HOLD**. Separate 8-step run had 121,305 free vertices and face budget HOLD. A lower loss does not establish reconstructability. No optimizer comparison, held-out generalization, full-width model, real AXIS/MIRA fit, LBS parity or training admission.

Additional actual model blocker: raw face graph has 1,506 connected components. Eleven auxiliary categories yield 16,566 potential component/AUX tokens; the current native material semantic guard rejects C*A > 8192. Do not remove source components, invent role labels or silently raise the cap. Need measure and migrate AXIS component-bank memory/attention with qualified source semantics before actual unified fit.

R15i exact-head CI: 3 successful workflows, 2 failed, both with the same three historical checkpoint fixture failures. Three fixtures removed older fields while retaining the newly added record fields. R15j corrects these fixtures and adds explicit rejection tests for hybrid/partial and incomplete active record configs; checkpoint validation remains strict. Corrected CI not yet verified.
