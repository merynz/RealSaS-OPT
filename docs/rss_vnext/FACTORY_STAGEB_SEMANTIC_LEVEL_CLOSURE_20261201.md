# Stage B semantic levels and Factory binding — closure increment

Status REVIEW_CANDIDATE_NOT_FROZEN. Dispatch=false, teacher_admission=false.
Base 7fc3237c9e8fa4dc7a16728449fbd5406b7d6e01. Reference StdGEN f1b0c82.

## Verified mechanism
- infer_multiview.py: single canonical image, six cameras.
- pipeline_multiclass.py: 3 level class targets (one-hot repeated 256), same initial noise cloned for each level, separate denoising loops, RGB/normal outputs.
- transformer_mv2d_rowwise.py: same-view two-domain query to concatenated RGB/normal token K,V; self_rowwise and rowwise cross-domain variants also exist. Exact active checkpoint config not in source tree.
- MV-Adapter decoupled native six-view attention already exists. Do NOT treat twelve entries as twelve camera views, especially row/column-specific processors. Cross-domain coupling still open; need actual pinned processor integration and tests.

## Implemented compatibility increment
- Existing V2 modules accept one canonical full front with explicit three-level policy, preserve two-reference historical ABI. No duplicate second model. Native reference cache records true count.
- Three ordered nested keep sets are global and digest-pinned. No actor-specific label remapping. Reference policy is all / without secondary / without secondary or covering, using existing four-way schema. Expanded role policy not frozen: assess accessory/wing and hidden appearance cases before approving.
- Stage B model level condition is learned SDXL context token (adaptation of upstream level class condition, not identical injection site). Same subject timestep across RGB/normal/six views in new profile. Preserve existing native _mv/_ref and camera encoder.
- Each optimization batch binds level and policy digest. Factory must independently certify full canonical front, canonical physical state digest, layer source-render recipe digest, original front digest, actual RGB/normal/alpha/valid/camera/Plucker/prompt/time-id tensor bytes. For new profile reject partial valid masks until encoder/denoiser invariance qualified.
- Model-only level step counts tracked in task heads; weight export rejects missing levels; exact checkpoint loader binds policy and actual reference count. Legacy remains explicitly legacy. Level outputs generated with same initial seed, never source truth.
- Existing construction still requests paired observations: not yet switched. Stage A single-front production integration, actual CD attention, GPU qualification, and S-LRM consumer migration remain open. Do not use the new checkpoint profile as a production release. No Actions requested or run by this change.

## Factory consequence
For one actor: one independently qualified full canonical front; three selected keep-set render banks on SAME evaluated canonical geometry and SAME six-camera bank; RGB/normal/alpha and validity; known absence versus unknown role distinct. The global policy may remove a role absent on an actor, yielding an identical image, but MUST not reinterpret unknown as absence. Each level records exact semantic selection and source face provenance. No need to store model embedding or denoising latents in native truth.
