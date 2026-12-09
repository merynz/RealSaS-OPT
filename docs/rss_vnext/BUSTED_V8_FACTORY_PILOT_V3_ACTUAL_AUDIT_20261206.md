# V8 pilot V3 — actual reimport and affine gauge audit, 2026-12-06

Run: https://drive.google.com/drive/folders/1vNKa4gSVaS-gdLoLCbnIqj75wTjLAI50
Executed notebook head: 6c6636b53b5d35c46f3953af50827130044eeed9. No new admission, freeze, or canonical A-pose claim.

## Pieta
Compared the actual V2 declared-default and V3 derived partial direction Blender evidence with NumPy, not the summary alone. SHA256 of both JSON and NPZ matched their recorded run receipts:
- V2 report 0ac804ed5d928751623b01f308f2a12ec45cb1bd980ed298abcb928ce9420f85; NPZ 51118b16bea1423f4776d308da669fb18b102d14fc3fbe19e75ad589331c32cb.
- V3 report d1e20c50af0ad40d1d6f4cd9d78760992dd2f492fb473a8583624f566f82e5ef; NPZ cde8e7cb18a348480a8eeb1057e7f5eaa3fbe9076d0f8d7fbaadd6c079ce877b.

All 10 non-helper meshes have exact oriented triangles, polygon/loop arrays, weight CSR arrays, triangle UV, evaluated triangles, vertex-group names, material names, parent relations and mesh world matrices. 26,541 / 55,794 local coordinate rows changed across 7 meshes. Max local L2 632.831919, max base-world displacement 0.814674897. 987 Blender bone names and parents unchanged, 192 rest matrices changed. In both snapshots, base-world XYZ vs separately evaluated XYZ max 5.33594054e-7. This is consistent with importer rest-pose rebasing, not roundoff; identity qualification is not proven by matching structural arrays alone (coincident rows and automorphisms remain possible). V3 source-vs-Blender partial-pose XYZ max 7.85336701e-7, but its exact local XYZ check fails. Do not weaken the check or promote Blender rebased rest matrices as source bind.

V4 requirement: preserve raw glTF POSITION/index/JOINTS/WEIGHTS accessor and dependency digests through derived pose snapshots; carry explicit immutable source primitive/row identity to independent importer output (prove importer preserves it, fail closed on missing/duplicate/reordered IDs); compare native oriented triangle and corner provenance and raw/effective skin; independently compare evaluated XYZ and full source node worlds with explicit coordinate/bone-frame transport. Separate source bind vs imported rest vs evaluated pose; no geometry-based nearest-neighbor correspondence. Partial FK remains partial and cannot qualify F05 or F16.

## Knight
V3 adapter candidate only: 480V/956F/31J, default replay 4.79680855e-7. Source extractor lineage and actual constraint-aware reference pending.

## Faputa
Measured V3 hypothetical-scope CANDIDATE.npz. Gauge test determinant-normalized Gram residual, limit 3e-6, exactly the current proper-similarity test:
- default_world_raw: 12/155 fail; max 0.09751723925 (node61).
- source_local: 13/155 fail; max 0.06293941053 (node57, singular values 0.9999999404, 0.9999995828, 0.9524137378).
- inverse of inverse_bind: 7/120 fail; max 2.15208858e-5.
Actual anisotropy, not a float tolerance issue. Do not project to SO(3), change weights or increase tolerance. Preserve affine source evaluation; rigid canonical AXIS HOLD pending reviewed representation/constraint support. Node154 exclusion is still hypothetical, morph only zero-default base candidate. No source scope/admission review performed. The local audit inspected candidate matrix arrays, not independent original Faputa source-byte qualification.

## Next
Run explicit address-carrying importer diagnostic and full node world join; decide legal canonical reference path per actor. F00 rights/role and F16 remain blocked. FLOW structure distribution remains OPEN. No standardization freeze. No merge until actual blockers resolved.
