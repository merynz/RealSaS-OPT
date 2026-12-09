# Image supervision closure: A/B distinct from H/F06

The source observation renderer produces independently reviewable RGB,
encoded normal and alpha images. A pixel integrates its footprint; a
single native face ID is not required for a valid image sample. Native
depth/semantic/pixel-owner supervision remains a separate contract.

This change uses the existing F05 file binder, A source court and B bank
court. An explicit STAGE_AB_IMAGE_ONLY_V8 row may omit ray-address fields
only with exact, externally reviewed image evidence and the square/native
reference policies. H and generic ray layer verification reject that row.
No invented depth, semantics or owner arrays. No fake PASSES.npz.
A/B image validity is not a claim about native pixel ownership.

RGB/normal/alpha bytes are re-opened from the actual render receipts.
Normals are composited using the existing white background convention.
Physical camera rows store render origin, screen-right, up, inward and
half extent in source-world coordinates; they are NOT the virtual H
camera frame or original measured user cameras. They cannot be silently
transported to H. Source and canonical views in A must be independently
reviewed against actual source pose, identical source actor and exact
file/tensor hashes. A separate review is required for B.

Asuka V3 used OPAQUE double-sided base color materials, geometric normal
moments, a 1024-square camera orbit and 256 box-filter samples. The
existing 24 output PNGs remain immutable. Native source, reference,
independent review registry, appearance/alpha/normal evidence and family
scope must still be bound. No actor, corpus, or optimizer admission is
created by this PR.
