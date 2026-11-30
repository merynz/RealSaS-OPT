# Corpus rights policy v1 — curator-reviewed training, separate motion distribution

Decision: 2026-11-30. The project owner states that the training selection was manually curated from artist pages for CC BY and that conflicting licenses and NoAI assets were removed. Existing accepted licenses (CC0, CC BY, MIT or other explicitly cleared training rights) remain governed by their own terms. Treat the curator's explicit acceptance as the rights review for the **approved selection**, independent of numerical factory output. Do not repeat URL-by-URL searches by default.

## Scope

- Current manually approved corpus (including First97) and future curated additions, with no fixed size limit. The approximately 652 potential assets are not an independently verified population count. Raw downloads, discovery candidates, review-only assets and excluded rows are not automatically approved.
- Bind the curator approval to the exact selected source IDs and SHA-256 bytes, with a manifest digest and decision ID. New additions enter through the same explicit curator approval, not via blanket permission for all future downloads.
- Retain historical license, source URL, creator and attribution evidence as-is. Missing historical metadata is not itself a reason to repeat a completed curator review. Do not invent a license or attribution. A concrete known conflict, NoAI restriction, denied commercial training permission or unresolved rights dispute overrides the approval and remains HOLD.
- The accepted review is an internal training rights decision, not a third-party legal opinion, not a change to any license, and not a claim that every third-party interest has been cleared. Honor applicable license and attribution obligations. Rights approval is separate from geometry, canonical frame, SLR, rig, skin, split, teacher and model qualification.

## Motion Library

Training approval never grants distribution rights for source clips, retargeted clip assets, rig data or library downloads. Require a separate source/clip-specific rights decision covering intended commercial distribution, transformations and export, plus applicable attribution/notice and other restrictions. Keep the existing motion and Compiler product rights gates; do not derive their authority from this training receipt. A clip with unclear product distribution rights is not eligible for release merely because its source was training-approved.

## Implementation

`tools/truth_foundry/curator_training_rights_v1.py` issues a source-hash-bound LICENSE evidence row compatible with the existing pilot source receipt schema. It consumes an explicitly trusted approval mapping and matching curator decision. It does not create a curator decision from a download manifest and does not fetch URLs. Private source maps and receipts stay outside the public repository. The field `rights_review_independent_of_numeric_factory` identifies the human review boundary; do not interpret it as independent third-party legal certification. Existing training binders still require exact evidence bytes and separate technical admission.
