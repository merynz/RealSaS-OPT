# Hat B — base-color UV sidecar V1

Implementation: 1a36a91312b2fe88fc93677607b5923ad58df85c.
Kernel tests: a69ea35754a45a11f3057e5d3de8f54fc017cbbf.

## Contract
- Keep the original UV CAS, canonical mesh identity, global face ordering,
  original/generated/legacy neural RGB and opacity bytes unchanged.
- Use the parent page's existing face charts, including variable square chart
  sizes when the precise UV layout matches the V1 two-texel gutter policy.
- Exact FP32 canonical texel-center queries to shared H and the optional
  three-channel base-color projection; no posed query or source teacher input.
- Linear UNORM16 RGB, separate binary support mask; zero outside support is
  not black or alpha truth. sRGB conversion belongs at the final presentation
  boundary, not before shading.
- Independent deterministic archive with parent page hash, canonical lineage,
  caller-supplied scene/checkpoint references and array digests. Reopen checks
  layout and authority flags. Caller must authenticate the actual model and
  scene/checkpoint provenance; SHA string format is not a model identity proof.
- Chunk <=8192 queries, page <=4096 faces and <=2048x2048. Direct query count
  scales with chart resolution. Existing lattice remains a possible qualified
  acceleration, not silently substituted.
- Do not reinterpret old beauty RGB as base color. Do not derive opacity or
  visibility from this mask. Native renderer transport and shader are pending.

## Local scale probe
Assassins Dance existing numeric surface archive, not a minted product mesh.
Synthetic 16px per-face charts and analytic sine logits (NOT trained H):
22,349 faces, 6 pages, 1,743,222 texels, 9,801,684 compressed bytes, 1.818s
local CPU kernel + compression. No neural inference performance claim.
Five local kernel tests passed: chart overlap, UV drift, exact texel queries,
old arrays unchanged, deterministic archive, invalid logits/domain/chunk.
Local tested module blob matched remote 667ea1ed8aaa3919b6824d5ddc198ae4ebc1f0f8.
Production wrapper with actual canonical mesh, page CAS and trained checkpoint
has not been exercised; neither C++ parity nor product release is qualified.

## Next
Implement explicit base-color-only flat/cel/smooth reference shader operating
in linear light with posed normals. Preserve the old renderer mode exactly.
Add qualified texture sampling, material opacity and visibility separation,
CPU/C++ parity, then coordinate integration with native UV transport and UI.
