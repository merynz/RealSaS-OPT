# Stage B cross-domain attention: Factory closure increment

Status REVIEW_CANDIDATE_NOT_FROZEN. Dispatch=false. No production admission.
Base 8ef32d503d00acced6e9db144724f315267ee656.

## Reference and decision
StdGEN f1b0c82 multiview/models/transformer_mv2d_rowwise.py JointAttnProcessor:
same camera queries attend to concatenated normal/color K,V across both domains.
The checkpoint config selecting rowwise vs self_rowwise and exact attention placement
remains inaccessible. Do NOT claim exact block placement. SDXL MV-Adapter uses
decoupled native six-camera row/row-col and ref attention; preserve these weights.
Add a zero-output initialized independent joint-domain residual at explicitly
listed native self-attention processor addresses. This is an adaptation, not
a claim of upstream pretrained CD weights. Projection ownership is explicit.
Do not pretend 12 items are 12 cameras. No mutable hook state; cache-write pass
bypasses CD, including activation checkpoint recomputation.

## Native tensor ABI
[B,2,6,T,C], RGB then NORMAL; group by [B,V], concatenate tokens of both modalities.
Same subject, camera, pixel frame, level, and timestep; independent noise draws.
No actor identity labels in inference. Native ref cache, _mv and _ref preserved.
The separate cross_domain_profile_sha256 binds exact CD operator and layer
addresses. Semantic keep-set digest stays model-independent and unchanged.
Legacy (no CD) profiles retain their original digest and are not represented as
CD-trained. Trainer installs before optimizer, loader before strict key comparison;
_cd is exported and has its own optimizer owner. Resume pins both digests.
Factory source receipt pins only semantic data policy and relevant raw tensors.
A model CD layer choice never forces re-rendering or re-admitting native truth.
Factory must supply paired RGB+normal maps with shared pose/camera/level/coverage.
Do not generate a normal supervision map from diffusion predictions.

## Tests
Four CPU tests executed on the identical operator source with a fixture native
processor: explicit joint attention parity, subject/view isolation and modality
gradient, zero-init parity and cache-write bypass + activation recompute,
installation identity. Real Diffusers/pretrained MV-Adapter, full training/sampling
regression, actual GPU memory/quality, and final selection of layer addresses remain
unverified. No Actions invoked. No main merge. Full factory freeze remains closed.
