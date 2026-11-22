# Quaternius humanoid source expansion — 2026-11-22

This is the **only new producer** in this PR: Quaternius humanoid candidate
selection metadata. We deliberately do not alter existing First328 (328) or
KayKit-expanded (337) notebooks, their receipts, their splits or any training
admission gates.

- Previous: 337 source records, frozen append-only.
- Historical Quaternius pretriage: 184 asset rows, of which 104 humanoid
  candidate files and 103 credited rows after excluding the duplicate
  Platformer `Character_Gun` visual variant.
- Newly appended: **103 source variants across 11 packs**, representing **99
  canonical subject families** after four known same-family variant aliases:
  `Ninja_Sand/Ninja_Male`, `Ninja_Sand_Female/Ninja_Female`,
  `Soldier_Male/BlueSoldier_Male`, and
  `Soldier_Female/BlueSoldier_Female`.
- Expanded selection: **440 source records**, NOT 440 independent subjects
  and NOT 440 accepted source teachers.
- Eight source glTF bytes for these four aliases were SHA-256 inspected. The
  eight raw files are **different**; two source variants may still share
  rig/mesh structure. Preserve each as a source variant but do not count
  them as eight independent subjects.
- Source pack folder URLs were cross-checked in Drive. Per-file SHA remains
  missing for the 95 other candidates, and the new records explicitly say so.
- Existing `DISC03` is a Quaternius **Zombie Apocalypse Kit** package.
  It is not re-added as a new humanoid. Old First328 source reuploads require
  native geometry/material fingerprints; title matching alone does not prove
  distinct identity.
- All new `training_admitted=false`, `split=null`; source-native geometry,
  SLR and rig/skin/pose teacher production remain separate.
- `Modular Character Outfits - Fantasy` is *not counted as 12 new characters*
  because its 294 MB ZIP could not be read through this connector's 256 MB
  download limit and the internal outfit elements were not audited. The
  archive stays in Drive; this batch does not invent source members.
- Do not count rigid equipment assets, duplicate FBX/Blend/glTF transports,
  animal/monster-only morphologies, or identical cosmetic representations as
  independent humanoid subjects.

## New manifest

`canonical/corpora/BUSTED_FIRST328_EXPANDED_QUATERNIUS_HUMANOID_ROSTER_v3.json`

## Regression check

`pytest -q tests/corpus/test_first328_quaternius_humanoid_expansion_v3.py`

**Limit:** This proves an append-only, pack-attributed source **candidate**
selection. Full source-native and rig/skin/motion or SLR teacher admission
remains pending separately and must not be inferred from a pack filename.
