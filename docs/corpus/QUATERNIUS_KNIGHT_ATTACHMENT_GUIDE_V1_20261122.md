# Quaternius Knight — documented attachment hints (2026-11-22)

**Status: SOURCE_DOCUMENT_INSTRUCTION_ONLY — NOT SOURCE GRAPH / TEACHER ADMISSION**

Source document: `How to add weapons`, stored in private Drive:
https://docs.google.com/document/d/1ewwgKsr_c7vM4T9gcBx6DvpkX1VaMDNLCZlRBKDjT5o/edit

The original instructions say:

| Component family | Documented bone target | Evidence class |
| --- | --- | --- |
| Sword | `Palm.R` | Written authoring instruction |
| Helmet | `Head` | Written authoring instruction |
| Shoulder pads (together) | `Neck` | Written authoring instruction |
| Shoulder pads (separate) | Corresponding shoulder bones | Written authoring instruction, exact bone names unspecified |

The document **does not establish** that the source `KnightCharacter.blend`
already contains a weapon attached to the target bone, or that all exported
weapon transport variants preserve this graph.

## Truth Foundry proof requirements

1. Verify target bone names and their exact source hierarchy.
2. Import the correct separate source component and record the chosen authoring
   procedure as *derived teacher assembly*, not a pre-existing source relation.
3. For each assembled attachment, measure the bone-local rigid transform,
   source mesh provenance, parent edge, and pose-driven world transform.
4. Verify independent animation/retarget/source-pose parity; reject incorrect
   tip trajectories, detached accessories, and mesh intersections.
5. Keep rigid attachment semantics distinct from skinned garments, joint
   controls, cloth simulation, and XPBD/contact truth.
6. Seal the source bytes/rights receipts; no training admission from this note.

License files read in the private Drive collection:

- Knight pack: `CC0 1.0 Universal`, document
  https://docs.google.com/document/d/1kKoTVtJ993tRbHj-YJCjHDtbAoXg_ARw_KN6UsF3zKc/edit
- Ultimate Animated Character: `CC0 1.0 Universal`, file
  https://drive.google.com/file/d/15Gpt0Q9tdoChqcjDqpPdywi-gFlUWuJN/view

These are source-level publisher license statements, not a replacement for
per-source checks or independent source-truth qualification.
