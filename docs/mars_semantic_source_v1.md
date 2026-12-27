# MARS source semantic evidence readback V1 (Σ)

Opt-in source evaluation only: this additional module does not change the
MARS source core, source bundle writer, V181 experts or default inference.
It cannot certify any source review, train a model or provide labels to image
inference. It reads sparse evidence over exact addresses already established
by the MARS source core.

## Fields
- **α anchors:** 19 fixed anatomical *roles* point to actor-local raw joint
  rows and native node IDs. Distinct verified positive roles must have
  distinct pointers. No graph is pruned or forced into a template.
- **κ joint morphology:** 25 reviewed category values, 11 BODY plus 14 AUX.
  Independent from physical appearance, skin W and authored function.
- **ℓ SLR:** role values on exact ordered source face/corner addresses. No
  colors, made-up material IDs, normalized weights or welded positions replace
  source occurrence addresses. Raw source face IDs are externally pinned
  provenance; ordered indexed corners are checked against actual M.
- **Π PART (optional):** actor-local reviewed joint membership; not a complete
  ownership, surface-instance, attachment or inferred chain definition.
- **φ independent functions (optional):** per-joint *propositions*, not a
  mutually-exclusive category. Explicit positive and negative states may
  supervise a truth value only under a separately qualified source review.
  Absence of annotation is not a negative.

Surface morphology χ, editable surface membership/removal, named attachment
relation ρ and legal actuation are separate contracts, deliberately omitted
until independently authorized evidence and readback designs are ready.
No derived chain/conditional mass or category mass is stored; derived views
must retain unknown mass rather than silently renormalizing it. No hard
semantic constraints on geometry or W.

## Sparse state semantics

Every annotated value has a state:
0 = NO_SOURCE_SUPERVISION; 1 = VERIFIED_POSITIVE; 2 = VERIFIED_NEGATIVE;
3 = WITHHELD_AMBIGUOUS; 4 = NOT_APPLICABLE.

Candidate values may be present in states 0/3 and are exposed solely by the
reviewed_candidate_mask. They are never counted by verified_positive_mask.
Missing values are -1, not a category or a pointer. Absent fields or rows
default to value=-1, state=0. Negative is valid for explicit A19 existence
assertions or binary joint-function propositions only, not multiclass labels.
An actual verified-negative predicate is 0 with a verified-negative mask;
an absent predicate has -1 and neither mask. An A19 negative assertion has
no pointer. No field admits a teacher or training operation by loading.

## Authority and on-disk contract

Call load_mars_semantic_source_v1(evidence_root, source,
evidence_manifest_sha256=..., purpose=SOURCE_SEMANTIC_READBACK_ONLY,
frame_evidence_sha256=...). Source is a verified source-only MarsSourceCoreV1
with immutable PR-A M/A packets. The externally pinned signed-off manifest
has exact source/core and weight-manifest pins, actor-local source scope,
material + articulation packet hashes, face/corner scope and optional
separate frame evidence pin. A frame pin is a binding to independently
verified evidence, not a transform applied to source physics. When absent
no frame claim is made. Every field also references one or more independent
review artifact SHA256 pins and a packet SHA256/size. The loader validates
binding, packet integrity, vocab/state/pointer domains; it trusts the
caller-authorized review qualification, not the content of unprovided review
artifacts. Review policy and private materialization are kept outside this
public reader. No actor-specific identifiers, review labels or private
dataset payload are bundled with this module.

Fields are optional sparse NPZs in actor-local directories. Keys sorted,
strictly unique. All arrays returned are byte-backed immutable. Categorical
tables store source rows plus native ID, value and state. SLR stores exact
face row, native face provenance ID, ordered indexed corners, role and state.
A19 stores role index, local graph pointer, native node ID and state.
Joint functions store row, native ID, predicate index and state.
Use readout.at(row_indices), or joint_function.at(rows,predicate_indices).
The source has its own address ABI; a semantic manifest bound to a different
core, source scope, face ordering or graph packet must fail rather than
silently transfer labels. A later materializer may explicitly rebind after
proving exact preserve/reorder mapping and issuing new independent pins.
