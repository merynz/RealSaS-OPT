# Native reconstruction representation — 2026-12-02

Status: source-native representation bootstrap; no native checkpoint/GPU
qualification; Factory freeze=false. StdGEN source commit
f1b0c822689dc2539c774bb73090a67c66e2e766. StdGEN++ IV-B, IV-D, V-A:
https://arxiv.org/html/2601.07660v1. InstantMesh configs/instant-nerf-large.yaml,
run.py, src/models/encoder/dino_wrapper.py, src/models/decoder/transformer.py.

## Reference mechanism
Six level0 RGB images resized bicubically with antialias to 320x320.
Native DINO ViT-B/16, 401 tokens per image including CLS, feature width768,
camera16 -> 768 -> SiLU -> 768; camera AdaLN shifts/scales both MSA and MLP
pre-norm inside every DINO layer. DINO encoder frozen for LoRA stage.
Six image token sequences concatenate to 2406x768. No extra memory projection,
normal token injection, or observed front/back memory in this baseline.
Native transformer 3072 learned queries, dim1024, 16 layers/heads,
cross (K/V dim768) -> self -> FFN, final eps1e-6, 32->64 triplanes,
80 channels. Native LoRA-Torch rank128 in both attentions; preserve native
Q/K/V/output behavior, including packed self-QKV factorization and alpha/r
with library default alpha1. Paper IV-B says all attention linear layers,
V-A specifies Q/K/V; output adapter follows released source. This is a
declared implementation interpretation, not verified private ++ code.

## Implemented
- Offline verified external source blobs and LoRA-Torch dependency, exact
  ancestor encoder and transformer key/shape coverage using official
  lrm_generator. prefix from InstantNeRF large. No anime-task weights.
  The new LoRA A/B matrices alone may be absent; B initially zero.
  Local ancestor hash, DINO processor/config and independent rights receipt.
- Direct native DINO/transformer calls; no approximate substitute.
  Separate FULL_BODY and HEAD model identities and independent LoRA parameters.
  Instantiating twice currently duplicates frozen weights; physical shared
  adapter storage and branch dispatch/merge are not yet implemented.
- Stage1 representation uses paper LoRA-only freeze. Released graph alternative
  is explicitly labelled: pos_embed trainable; source deconv.requires_grad
  sets an attribute on the module rather than its parameters. Do not silently
  change this. Semantic decoder, density/color/mesh decoder and native
  renderer training are not yet in this module.
- LoRA-Torch base weight re-registration after backward exposed to caller;
  trainer/checkpoint/optimizer lifecycle and eval merge/unmerge need real
  verification before native task training.
- Camera16 asset loader, strict six RGB input ABI, explicit per-view head crop
  and resize. Head camera transform must be independently qualified.
- Factory conditioning receipt: source actor/canonical state, generation
  checkpoint, RGB/camera16 hashes, crop/normalization identity for head.
  Generated conditioning is not source GT. Keep original source information
  independently. Do not pretend camera13 is camera16.
- Four targeted fixture tests. No full native weights loaded. The source-native
  representation is not yet the unified model's default; old H readout uses
  another coordinate/decoder convention and must not silently consume these
  planes as if pretrained geometry parity were proven.

## Factory consequences
Head-centric six views/crops and independently re-normalized source head
renderings for the same three semantic keep sets are required for training
the head branch, when actor has a qualified head region. Unknown or absent
head semantics do not manufacture head GT. Same actor and dataset split
for body/head. Branch render stages 192/144/512; LR4e-5, head mask10,
body mask1. High-res grids 256x256x384 and 180^3 as in ++; extent semantics
and source camera convention still OPEN. No face animation supervision
mandatory. Native actor/source, topology, mechanics and appearance evidence
retained separately from model-conditioned generated imagery.
No default trainability or product dispatcher change, no main merge or admission.
