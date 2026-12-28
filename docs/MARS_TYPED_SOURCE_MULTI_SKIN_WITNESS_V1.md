# Explicit typed-v3 multi-skin source replay witness

The existing typed source owner uses original indexed material occurrence
rows and a flattened source skin-slot array. A slot is physically addressed
by the native source skin namespace and local slot index; it is not a
universal raw graph node. Two slots from different source skins may refer
to the same raw graph node while carrying different inverse bind matrices.
They must not be welded, averaged or collapsed to one raw-node IBM.

Default typed loading remains unchanged: more than one skin namespace
produces `MULTI_SKIN_UNSUPPORTED`. No manifest field or flag auto-enables
the opt-in. Only a caller providing a separate independently trusted
hash-bound witness can explicitly load a multi-skin **v3** source packet:

```python
owner = load_mars_typed_source_v1(
    root, actor, source_manifest_sha256=manifest_pin,
    purpose=SOURCE_PURPOSE,
    multi_skin_witness={"file": relative_witness_path,
                        "sha256": independently_verified_witness_pin,
                        "bytes": exact_witness_byte_count},
)
```

The existing `read_mars_typed_factory_source_v1` source-only wrapper
forwards the same optional keyword. A Boolean or metadata assertion is not
enough. The separate file is read via the existing root/path/size/SHA guard;
the actual bytes must match the caller pin. There is no implicit policy
upgrade for historical v1/v2 or single-skin packets. The raw packet ABI,
source scope tokens, ordered occurrence/pose identities and all existing
base, morph and rigid graph-host validation remain intact. The returned
immutable binding carries separate witness, source audit, normalization
policy receipt and source replay evidence SHA values.

## Exact witness fields

The caller must independently validate the original source mesh-node skin
assignments, native per-skin palette and inverse binds, positive raw
accessor weight/CSR occurrence mapping, intended source normalization
policy and actual source replay. The witness is a trust-root-bound
record of these separately checked facts; the loader does **not** extract
the raw source file or grant authenticity from a self-generated digest.
Independently authenticate the source and witness before passing the
witness SHA to the loader, rather than using a packet's self-assertion.
A witness authored from unknown source data cannot act as source proof.

The strict JSON object has these exact fields:

- `schema = "MARS_TYPED_SOURCE_MULTI_SKIN_WITNESS_V1"`;
  `state = "VERIFIED_SOURCE_NAMESPACE_AND_RAW_WEIGHT_POLICY"`.
- `source_only = true`, `teacher_admission = false`,
  `training_admission = false`, `production_admission = false`,
  `legal_control_claim = false`.
- `source_sha256`, `packet_sha256`, `source_manifest_sha256`,
  `source_scope_sha256` matching the existing typed source identity.
  The witness is separate from the manifest, so no circular pin.
- `source_audit_sha256`, `source_normalization_policy_receipt_sha256`,
  `source_replay_evidence_sha256`: caller-authenticated independent proof
  digests, retained as provenance (not new files executed or fetched).
- `normalization = "POSITIVE_RAW_CSR_ROW_SUM_FP64"`, the only admitted
  source replay normalization for this witness version.
- `mesh_node_skin_rows`: unique raw mesh-node rows in ascending node order,
  each a pair `[raw_node_id, source_skin_id_or_minus_one]`. In this
  conservative opt-in all retained occurrences of the same original mesh
  node must agree with its independently authored mapping, including the
  nonskin `-1` rows. Mixed namespace declarations within one mesh node HOLD.
- `skin_slot_counts`: local slot count per actual skin namespace, sorted
  by skin ID, with sparse original IDs legal.
- `array_sha256`: exact packet array digests for all names in
  `MULTI_SKIN_WITNESS_ARRAYS`, including ordered raw vertex addresses,
  operator kind and vertex namespace, flat/local slot IDs, palette, IBM,
  raw CSR pointers, columns and values. Use the defined domain-tagged
  byte/dtype/shape convention in `multi_skin_witness_array_sha256`.
- `semantic_sha256`: canonical `slot_semantic_sha256` and
  `raw_csr_semantic_sha256` as defined by
  `multi_skin_witness_semantic_sha256`. The slot digest orders records
  by skin/local slot without changing source arrays. The raw CSR digest
  retains material row and positive influence order, binds each column's
  actual skin/local-slot address rather than the flattened index, and
  canonicalizes integers and floats to little-endian i8/f8. Thus a
  semantically equivalent flat-slot permutation can have identical semantic
  digests but requires a newly authenticated packet/witness and carries
  distinct raw source scope. Exact packet digests separately bind all raw
  dtypes and bytes.

Unknown/duplicate keys, floats/nonfinite JSON values, malformed or
incomplete counts and namespace mappings, wrong evidence/packet/source
pins and policy mismatch are refused. No unsupported witness states or
policy strings invoke a fallback. Within each skin, local slot indices
must be unique and exactly 0..K_skin-1 and native graph IDs unique in
that namespace; the same raw graph node in another skin is legal. A raw
CSR positive entry must belong to that occurrence's independently
witnessed source namespace. Existing array and total slot-count limits
remain; no dense surface-by-joint array is allocated by this addition.

## Same source replay kernel, explicit policy

For positive raw source CSR weights, the existing typed owner preserves
raw values and evaluates normalized weights as raw value divided by that
occurrence's positive sum in FP64. Each slot's affine is
`world[raw_node] @ source_inverse_bind[flat_slot]`. Morph-before-skin and
corner-first P1, rigid native and verified static graph-host paths are
unchanged. Normalization must be independently justified for this exact
source by the external policy receipt and retained-state replay evidence.
This fixed kernel can agree numerically with an independently reviewed
FP32 runtime normalization policy; it is **not claimed bit-identical**
to browser, shader or external DCC evaluation, nor authorized as a
universal corrupted-weight repair. A different policy needs its own
contract; no string-based runtime dispatch is exposed.

The exact original source packet must remain immutable, even where IBM
values happen to coincide across skins. This is typed source-only replay,
not a W32 or R64 slot-collapse/projection bridge, V181 input, legal
control, training, canonical, or production admission. A MARS coordinate
frame still requires its independent verified frame witness; no canonical
frame or source rights status follows from this replay.

Data-free tests include distinct IBM shared-node algebra, positive raw
non-simplex W, canonical semantic digest under slot permutation, unequal
skin slot counts/unused slots, existing rigid-host and morph-before-slot
semantics, default HOLD, wrong scope/policy and malformed/stale witness
and packet rejection.
