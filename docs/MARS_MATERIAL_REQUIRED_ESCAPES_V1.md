# Optional explicit source material precision escapes

The existing source-only M encoder stores ordered indexed material
occurrences in a bounded normalized 64-cell grid, Q8/Q10 local offsets,
and exact FP32 escape rows. Separate occurrences may have numerically
equal coordinates while carrying different mechanical behavior. No row
welding, face repair or coordinate re-normalization is authorized.

The existing encoder accepts an optional keyword-only
`required_escape_rows` argument: a unique 1D integer NumPy array of
valid original material occurrence row addresses selected by the caller.
None or an empty integer array preserves the existing default packet
arrays and diagnostics exactly. Invalid types (including Boolean, object,
or float even if empty), scalar/rank, duplicate and out-of-range rows
fail closed before unsafe coordinate/index conversion.

The encoder first executes its unchanged default precision closure:
exact coordinate-class collision protection, source degeneracy, new
degeneracy, normal change and doubled-area change guards. Then a
nonempty explicit request promotes each whole exact source numerical
coordinate class and reruns the *same* global closure. Every new
violation extends the retained exact coordinate classes monotonically,
never removing default escapes or changing original occurrence addresses,
stored cell/offset values, signed boundary convention, indexed face rows
or ordered corners. The default diagnostic counts are from the first
default snapshot; explicit iteration count includes both bounded phases
and final metrics reflect the resulting packet. Each phase retains the
existing closure-iteration cap; failure to close is HOLD, not silent
truncation or topology repair.

Re-applying source face guards is essential: replacing a single
previously acceptable quantized vertex with its exact coordinate can
make the decoded triangle degenerate, or worsen relative area/normal
change, if the other two corners remain rounded. Existing face guards
therefore still apply even when pointwise coordinate errors decrease.
Synthetic tests demonstrate this case at both Q8 and Q10. The final
packet is verified through the existing public decoder before return.

The packet ABI is unchanged (existing five M.npz arrays, bit depth in
the surrounding source contract). Escape addresses remain sorted uint32
source occurrence rows; each escaped vertex stores its own exact raw
FP32 values, including signed zero. Equality classes are used only for
precision decisions, not material-identity merging. The original source
geometry remains externally pinned, and this option is not a new
source-authentication or canonical frame contract. The default source
bundle writer is unchanged; callers may invoke this explicit material
encoder only when they have independently verified source rows.

## Geometry closure is not a motion precision certificate

These are the existing static reference geometry guards, not a new
automatic deformation-based row selector. The caller may independently
select source-supported rows based on a separate source-only mechanical
court, freeze the selection before held checks, and preserve evidence
for the same actor/pose/frame/operator/material scope separately.
A source absolute position tolerance does not guarantee small relative
area, edge-length or orientation error for tiny deformed triangles.
Even all FP32 material escapes can retain a higher precision raw-source
coordinate floor amplified by motion. This option does not introduce an
FP64 packet ABI, change source or material topology, or assert universal
state/animation bounds. Existing source motion/typed replay operator,
W32/R64, learned producer, V181 and default runtime paths are unchanged.

Data-free regression covers default and explicit empty byte/diagnostic
parity; class-wide and signed-zero escape preservation; boundary and
gauge failure; source face/corner ordering; requested-corner-induced
degeneracy and normal/area reclosure; malformed rows and closure-cap
refusal; exact public decoder replay. No private source actor, asset,
fitted parameter or source-derived row ID is included.
