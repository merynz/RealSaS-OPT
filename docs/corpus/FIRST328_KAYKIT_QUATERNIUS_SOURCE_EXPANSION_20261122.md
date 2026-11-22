# First328 + KayKit expansion — source-level inspection (2026-11-22)

## Decision

The original 328-source manifest remains untouched, including its source IDs,
user-owned splits and any currently running Native Truth notebooks. The new
**337-source selection manifest** is
`canonical/corpora/BUSTED_FIRST328_EXPANDED_SLR_ROSTER_v2.json`.
It is an append-only **selection**, **not** a 337-source SLR or native teacher
production completion claim.

## Quaternius actually exists inside the original 328

`DISC03` is [Zombie Apocalypse Kit [Free]](https://sketchfab.com/3d-models/zombie-apocalypse-kit-free-b0806eaea83f49a592f7e9a039f7c385)
published by `@quaternius`. The First328 retriage already marks it
`MIXED_PACK_SPLIT_ENTITIES` (47 source entity candidates in the earlier
retriage; props and vehicles included). A pack is **not one character**.
When the original Quaternius ZIP or additional same-pack files are encountered,
match the pack origin and native scene entities rather than double-counting a
second publisher source. Other unattributed reuploads remain possible until
native geometry/texture fingerprints can be compared.

## Exact KayKit 37-entry source audit

The old `kaykit_cc0` corpus has **37 raw source entries**, NOT 37 character
subjects. Inspecting every historical `admission.json` yields:
- 5 Adventurers GLB character source variants: Knight, Mage, Barbarian, Rogue,
  Rogue_Hooded.
- 5 FBX source-format counterparts of those same actors; excluded from the
  expanded humanoid source count.
- 27 separate `Assets/fbx/` props or equipment; retained as possible
  geometry/attachment evidence, not inflated into character subjects.

Rogue_Hooded and Rogue are distinct image/geometry variants of **one subject
family**, so the five Adventurers GLBs represent four canonical actor families.

## Skeletons are independently found in the old Corpus370 source ZIP

All five archived parts of `CORPUS370_SOURCE_INPUT_BUNDLE_V1.zip` were
downloaded, checked against each part SHA-256, concatenated and checked against
the bundle SHA-256
`5c92e77ae07b215fa4234d221faf27659bc0c47a54d2711d6e49db3d820b8fa9`.
The embedded source manifest SHA-256 is
`99a3c98ea314ef4e4cb2b1fa62ac298128cc4d8d3c16b8c5c6da89449e57b61b`.

The four distinct GLBs are Skeleton_Minion, Skeleton_Warrior, Skeleton_Rogue,
Skeleton_Mage. All **nine** KayKit GLB bytes were SHA-256 verified against
that archive's embedded manifest; the Adventurers GLB hashes match the older
37-entry corpus *exactly*.

GLB JSON structural check:
- Every one of the nine files contains one source skin with 41 joint entries.
- Adventurers have 76 source glTF animation clips each; Skeletons have 95.
- Mesh node identities contain separately named cape, cloak, hat, helmet and
  body pieces (see `audits/KAYKIT_CORPUS370_GLB9_NATIVE_STRUCTURAL_AUDIT_v1.json`).
- Old Blender-based `source_structure.json` reports include an extra
  `Icosphere` absent from source GLB mesh nodes. Do not silently re-label
  Blender-generated helpers as source-authored components.

These observations verify **source structure**, not working IK solvers,
source-authored physical constraints, completed SLR masks, correct hidden
geometry, source pose parity, or new product teacher admission.

## Deduplication and training boundaries

- **Source records:** 328 original + 9 verified KayKit GLBs = **337**.
- **New independent KayKit subject families:** **8** (4 Adventurers, 4
  Skeletons); Rogue Hooded is not ninth independent actor.
- **Excluded duplicate transports:** 5 character FBX source formats.
- **Excluded from humanoid source count:** 27 accessory and prop files.
- All nine additions have explicit SHA-256, source pack and corpus subject
  identifiers. Their new `split` fields are `null`.
- The original First328 roster has no source hashes for most selections;
  therefore **cross-provider geometric reuploads cannot yet be conclusively
  eliminated**. Do not assert otherwise. Resolve with exact original source
  binary and topology/material fingerprint before declaring independent
  training instances.
- Source publication CC0 declaration remains recorded; no invented NoAI ban.
- The existing First328 production notebook is frozen for those original 328.
  It has **not** been told to process the nine KayKit additions; implement a
  shared native/SLR foundry adapter using the verified ZIP members without
  restarting the ongoing 328 jobs.

## Validation

Run from the repository root:

```bash
python tools/corpus/validate_first328_expanded_slr_roster_v2.py
pytest -q tests/corpus/test_first328_expanded_slr_roster_v2.py
```

The validator checks base-roster nonmutation, 337 source identities, 9 native
hash bindings, eight canonical subject families, Quaternius pack crosswalk,
excluded FBX twins and 27 props, source-role provenance, and new-source
training/split boundaries. It does **not** replace SLR/native teacher proof.
