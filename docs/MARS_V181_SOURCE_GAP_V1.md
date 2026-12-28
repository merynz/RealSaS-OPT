# MARS source compatibility audit / directed response readback (V1)

The additive entry point `read_mars_v181_source_gap_v1` composes existing
verified source owners without changing the current MARS source encoder,
V181 experts, Factory admission, or default Compiler/IRIS path. Its explicit
purpose is SOURCE_V181_COMPATIBILITY_AUDIT_ONLY. This is not an image
producer, a source-to-V181 payload converter, or a qualified teacher.

## One source authority, optional scoped readouts

The verified MARS source core retains ordered material occurrences, face
corners, original articulation graph and native shape addresses, exact W32,
and sampled pose replay. Optional independently pinned components are the
source coordinate view, masked semantic evidence and derived graph partition,
historical compact relation chart, and directed response evidence. They
reference the existing source object; they do not create replacements for
source W or native G, infer masked labels, weld material occurrences, prune
joints, or rotate pretrained G features. No dense policy is imposed on raw
source support. The source support-count vector and boolean that those counts
fit the historical K<=4 width are source-domain facts, not proof of decoder
raw-latent identity or weight-code compatibility. A caller that needs a
specific optional artifact must provide its independent pins. Missing
optional evidence is not a negative label. A requested unavailable compact
chart fails closed; no automatic W32 substitution.

The source module does **not** duplicate TESSA's native record encoder.
The historical V181 five base decoder arguments are:

* latent (explicit record coordinates, learned material surface P×256 and
  articulation 1×J×67);
* structure (record count, owner count, oriented incidence endpoints and
  multiplicity in that same record chart);
* FSQ token IDs J×4;
* native dual vertex N×16 and joint J×16 latents.

The additional eight extension fields are axis (J×21 and 1×3 origin),
ACTION geometry N×3, source-compatible support count, original rank
conditioning, trained spherical weight code, raw *decoded latent* joint
row identities, decoded causal order and decoded graph hash (N/J metadata
are separate). Source MARS geometry and exact W do not produce these
learned or decoder-conditioned quantities. Source-incidence serializability
in a MARS material chart does not establish the historical anatomical
record-coordinate domain or its material embeddings. A source raw-node
correspondence is not an inference raw-latent pointer. Source semantic
evidence is not the predicted decoded-base category/component/presentation/
affordance context used by the existing V181 experts.

All 13 descriptive lane states are therefore source facts or explicit HOLD;
`require_decoder_payload()` always raises a typed HOLD. No copied actor
latent, zero-padded learned carrier, nearest-pivot rank, inferred graph hash
or historical source oracle is returned as an inference payload.

## Pinned directed source-response witnesses

The independent `load_source_directed_response_v1` accepts only
SOURCE_DIRECTED_RESPONSE_READBACK_ONLY and the narrow reviewed historical
evidence manifest. The exact core-manifest identity, original source
artifact pin, actor, ordered scoped face/corner indices, provenance raw
face IDs, barycentric coordinates, raw held-node row/ID and retained pose
extent are validated. The evidence manifest and each named packet are
externally SHA256-pinned. The original witness role strings are candidate
metadata. Raw face IDs are external provenance, not array indices. This
scope only admits witnesses whose cited raw corner indices already match
the exact scoped material rows; a different mapping requires independent
reviewed evidence, never proximity.

An observed endpoint pair is **not** an independent contact, grip, legal
control, authored attachment constraint, or physical removal predicate.
The stored observed-state count is provenance, not an event timeline; the
readout queries retained poses in the exact current source packet. No
negative constraint is inferred when zero witnesses were reviewed. Paired
endpoint replay calls the existing source corner-first surface-point
owner. An optional coordinate view must be bound to that same source
object and supplied frame token. No new geometric or mechanical
algorithm is embedded in the readout.

## Access pattern

```python
from models.rss_vnext.mars_v181_source_gap_v1 import (
    PURPOSE, read_mars_v181_source_gap_v1,
)

audit = read_mars_v181_source_gap_v1(
    core_root, weight_root, actor,
    source_manifest_sha256=verified_core_pin,
    weight_manifest_sha256=verified_weight_pin,
    purpose=PURPOSE,
    semantic_root=verified_semantic_root,
    semantic_manifest_sha256=verified_semantic_pin,
    directed_response_manifest_sha256=verified_response_evidence_pin,
)
assert not audit.decoder_payload_ready
# Optional evidence is independently verified, not a decoder argument.
assert audit.source_scope_sha256 == audit.source.source_binding.source_scope_sha256
```

No active model calls this module. A future producer must establish its
own source-free material/graph representation and an actual compatible
learned V181 base and extension path, or a separately validated replacement
owner. Independently verified source/anatomical frame and record material-
occurrence bindings, source-camera observation qualification, learned
conditioning and held-actor editable puppet execution remain separate
gates. Existing V181 source-native diagnostic results and default dispatch
are unchanged.
