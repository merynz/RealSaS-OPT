# BUSTED Quaternius Humanoid Foundry v1

**Status:** source-discovery and structural probing only; **NO TRAINING_ADMISSION**.

## Why this lane exists

The product's main body is humanoid / bipedal, with full auxiliary support:
wings, tails, garments, capes, hair, equipment, controls, and secondary motion.
This is **not** an instruction to discard mechanically valuable auxiliary data.

This lane is complementary to Sketchfab diverse authored rigs and VRoid VRM
coverage. It supplies simpler humanoid subjects and native animation evidence
without counting format duplicates as independent characters.

The 2026-11-21 **pretriage** counted 103 humanoid candidates, 20 morphology
reviews, and 12 equipment candidates in Quaternius. These are not audited
trainer subjects. This operator deliberately recomputes its own candidate
clusters rather than hardcoding the earlier numbers.

Source Drive inventory:
https://docs.google.com/document/d/1TRkRD_Tt0g3jEN_NSVJk4Mvx0seSTva6rtXK2xOhirw/edit

## Running

From an authenticated checkout of the **private** repository:

```bash
python -m pip install google-api-python-client google-auth
python tools/corpus/quaternius_humanoid_foundry_v1.py inventory \
  --out /content/drive/MyDrive/BUSTED_QUATERNIUS_HUMANOID_FOUNDRY_v1
```

In Google Colab, authenticate Drive **once** in a preceding cell, then use
the same command. The service requires Drive read-only OAuth credentials;
mounting Drive without a Google API credential is not sufficient. Do not put
access tokens in this repository, notebook outputs, or public artifacts.

For the second stage, install/use Blender locally or on a CPU Colab runtime:

```bash
python tools/corpus/quaternius_humanoid_foundry_v1.py audit \
  --out /content/drive/MyDrive/BUSTED_QUATERNIUS_HUMANOID_FOUNDRY_v1 \
  --blender blender --max-assets 25
```

The audit is bounded and resumable. A second invocation attempts the next
unaudited group, validating cached file bytes before reuse. Set
`--max-assets 0` only when intentionally auditing all candidates.
The code never edits the source folders.

## Artifacts

- `source_index.json`: Drive file IDs, provenance links, provider size/digest,
  format and preliminary role hints, with no source byte verification.
- `asset_candidates.json`: **provisional** identity clusters to prevent
  naive double-counting of `.blend`/`.fbx`/`.gltf` transports.
- `candidate_roster.csv`: compact curation input.
- `source_audits/<asset>.json`: source-byte SHA-256, mesh/armature/bone graph,
  skin-binding presence, action bank, constraints, bone-parent attachment
  evidence and auxiliary *name hints*.
- `inventory_summary.json` and `audit_summary.json`: run counts.

The binary cache remains inside the designated private Drive output folder;
do not upload these source models to a public repository.

## Acceptance boundaries

1. **File identity**: Drive metadata and SHA-256, not an assumed unique
   character per file. Source format variants are provisional clusters.
2. **Humanoid body**: bilateral arms + legs and torso name/graph evidence;
   unknown bone conventions must be reviewed, not automatically rejected.
3. **Skinned deformation**: armature modifiers and nonempty source weights are
   *presence evidence*, not verified weights or posed-surface parity.
4. **Auxiliary roles**: wings, cape, skirt, tail, hair, gear and spring labels
   are search hints until graph ownership, skin, attachments and behavior are
   source-qualified. Rigid attachment is distinct from deforming cloth.
5. **Motion**: action-bank names/frame ranges do not prove correct native
   timebase, temporal deformation or physically accurate secondary motion.
6. **Garment/body**: no automatic closed-shell, signed clearance, material
   parameter, XPBD stiffness or physical-contact truth.
7. **Rights**: source pack claims (CC0 or QAL), any source NoAI restriction,
   derivative rights and exact version are separately adjudicated.
8. **Teacher**: no IRIS/TESSA/AXIS/MIRA truth binding, M* topology identity,
   compiler ProductProof, train admission or release claim exists here.

Next handoff: independently inspect source transport, source rig topology,
verified per-vertex weights and posed-surface motion. Seal source identity and
a license evidence receipt; only then bind qualified teacher fields into the
existing RSS.vNext source-truth registry.

## Constraints and limitations

- Archive packages in ZIP form are indexed as files but are **not** unpacked or
  treated as asset-level candidate subjects.
- glTF external buffers/textures must be independently present in the source
  Drive folder; missing dependencies yield ABSTAIN.
- Source import failures yield ABSTAIN and remain visible in per-asset reports.
- The operator does not upload anything to Google Drive source folders or to
  GitHub beyond this code.
