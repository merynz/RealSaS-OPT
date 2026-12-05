# Single-reference native RGBA migration

The native SD2.1 reference graph remains Stage A. Reuse the paired SDXL
alpha head architecture (4->32->1 latent convolution) with NEW weights,
never transferred task weights. The existing qualified optimizer owns
this head when native_alpha=True; native bootstrap enables it by default.
Legacy RGB-only construction remains explicit.

Alpha BCE uses independently rendered canonical alpha on the detached
clean target latent, with unit weight. This engineering extension is not
a claim about the paper's training recipe. Diffusion gradients are unchanged.
Inference reads the actual sampled latent. Clean-to-generated latent alpha
generalization remains a held-out pose-transfer test requirement.

The RGBA task schema binds alpha weights and sampling scheduler; RGB tasks
cannot satisfy it. Straight RGB is recovered from the white composite with
learned alpha. Low-alpha color is ill-conditioned; clamping is not truth.

NativeStageARGBAProducerV1 replaces the untyped callback in the existing
SingleReferenceRuntimeV1. Shape checks the loaded Stage A/B task pins.
No approved native V8 release bundle/resolver yet exists. Platform worker
and capability graph deployment wiring remain open.
