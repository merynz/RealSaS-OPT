# Native V8 ModelRelease worker wiring

One ModelRelease checkpoint, schema version v3, outer SHA-256, contains
reconstruction v2 + native Stage A RGBA task + native Stage B task bytes.
TRELLIS, DINOv2 and native diffusion foundations are local pinned snapshots.
No paired checkpoint may satisfy the new loader. The package authority is
PACKAGING_ONLY_NOT_PRODUCT_RELEASE; approval is separate.

Worker deployment requires REALSAS_RSS_V8_RELEASE_AUTHORIZATION and
REALSAS_RSS_V8_RELEASE_AUTHORIZATION_SHA256, an independently provisioned
JSON allowlist of outer checkpoint hashes, behavior identity, policy hash,
byte budget, local paths, Stage B rights registry and device.
No request-provided file path or callback is used. Do not install a permissive
default. No actual release authorization or training checkpoint was created.

Shape loads the existing native task/ancestor loaders and reconstruction
loader; Mesh reads the exact config and pointer only. Both use the existing
platform ModelRelease materializer. The policy pins generated virtual camera
rows and frame evidence, local TRELLIS manifest, sampling seeds, edit and
replay bounds. The numeric values require measured decisions, not defaults.

Remaining blockers: actual trained task weights; pinned CUDA environments
and native dependency compatibility; peak memory of simultaneous A/B/H/
TRELLIS loading and repeated bundle deserialization; real GPU/CPU replay;
Go capability graph input/output and Mesh release-parent scheduling;
independent FSQ and observation admission; Factory completion; main merge.
This patch does not prove a deployable or quality-qualified release.
