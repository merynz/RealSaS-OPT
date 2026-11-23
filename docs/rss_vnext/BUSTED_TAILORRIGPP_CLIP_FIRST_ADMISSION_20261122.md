# BUSTED v1 — TailorRig++ and clip-first motion admission (2026-11-22)

Status: source-code candidates on draft PR #661 stacked on humanoid #651.
No source-trained, real winged unseen or Graphics ProductProof PASS is claimed.

## Motion architecture: prioritize actual clips

1. Original source animation on a source skeleton. Quaternius Blender MotionSourceClip.v2 is accepted by a strict typed adapter. Original glTF/GLB animation is sampled using its own absolute node TRS, reconstructed against rest and written as SourceRigMotion.v1.
2. The existing product.motion v2 retargeter binds exact source joint IDs to existing canonical AXIS ROOT/FK controls, with source frame conversion, skipped parent rotations and body scale. No nearest-joint guess.
3. TailorRig++ motion-ready gate checks that every member of an explicitly selected auxiliary PART/category has both a distinct source clip track and one existing exact FK control, under a mapped body ancestor.
4. If a flying character must descend, replay the original wing control motion unchanged and add only an artist-authored -Y root layer, requalify the resulting CanonicalMotion clip.
5. Mechanics runs same rig/skin FK/IK, declared joint and cloth XPBD then sends final M* to native 1/8-view Graphics. Physics cannot be inferred from semantic class alone.
6. Keep old procedural wing generator as explicit fallback ONLY when suitable source motion cannot be admitted.

## Inspected real source examples

- User Drive / Quaternius MOTION_SOURCE / demo_slash_v1.motion.json: 31 source joints, 31 animated tracks, known rest frame and source-fps, keyed quaternion/translation/scale, source/right identities and separate license receipt. This is actual extracted motion, not a fake sample.
- User Drive / Quaternius animated monster / Demon.gltf: Flying_Idle, 43 skin joints, two Wing1..Wing4 source chains, 84 glTF animation channels; original 1.166667-second animation. Native source creator recorded, but its commercial use and target mapping are separate checks.
- Other Drive clips include demo_run_v1.motion.json, demo_idle_v1.motion.json and many per-source clip assets. This is NOT yet a qualified library registry with stable clip category, rights and common retarget mappings.

## BUSTED implementation vs TailorRig reference (arxiv 2611.02902)

| TailorRig mechanism | BUSTED source-code counterpart | Still missing |
| --- | --- | --- |
| User-selected compatible humanoid template, topology-aware mesh-bone fusion | humanoid_body_template_alignment_v1.py and source-body coordinate / projection loss | Product-level arbitrary artist template switching; source-trained body-template alignment |
| Label-aware auxiliary categories and autoregressive auxiliary bone chains | humanoid_semantic_auxiliary_v1.py, humanoid_label_aware_grounding_v1.py, AXIS causal JOINT/CHAIN/PART | Source-trained wing/cape roots, category prediction and true chain topology; paper generation parity not measured |
| Skeleton hierarchical encoding across body and aux | AXIS causal program, part graph, chain ownership and source-supervised joint labels | Exact multi-stage hierarchical structural encoder equivalence not demonstrated; source branch junction evidence missing |
| Hierarchical chain-to-bone skinning | humanoid_tailorrig_geodesic_skin_v1.py, MIRA FSQ hard replay, 4 coarse + 8 fine reciprocal chain/bone stages | Multi-seed geodesic, contact and cloth/wing surface separation, unseen posed-LBS deformation quality |
| Source semantic / rig / skin supervision | product_axis_mira_seeded_training_v1.py with native masks, source posed losses, joint PART semantic evidence | Rights-approved real TRAIN/VAL/UNSEEN, actual CUDA optimizer, checkpoint resume, source-model-compiler parity |
| BUSTED++ beyond rig-only | Retarget, canonical Motion, XPBD and Graphics | Motion-ready auxiliary controls, host sockets, source-motion blending and 2D style/reveal, edited .rss proof |

The official TailorRig source repository URL was not accessible through GitHub during audit. Public dataset is under a custom academic/research-only license, not implicitly usable for commercial BUSTED training. No dataset weights/source material were copied.

## New exact code on PR #661

- compiler/realsas_compiler_core/source_motion_clip_v2_bridge_v1.py: checks native MotionSourceClip.v2 schema, hashes, hierarchy, full curves, rights labels, and converts to SourceRigMotion.v1 without changing tracks.
- tools/motion/materialize_gltf_control_retarget_source_v1.py: source glTF 2.0 / GLB TRS playback and source-rest delta conversion. Does NOT treat glTF absolute node rotation as already-normalized local retarget motion.
- compiler/rss_vnext/workers/product_downstream_executor_v1.py: native v2 clips accepted as one selectable source at actual product.motion boundary, with explicit retarget binding.
- compiler/realsas_compiler_core/humanoid_auxiliary_motion_coverage_v1.py: optional full wing PART joint + ROOT/FK source mapping gate, no inference fabricated.
- compiler/realsas_compiler_core/source_clip_vertical_descent_layer_v1.py: keeps source wing controls at sampled times, only modifies named ROOT translation.
- compiler/rss_vnext/workers/rss_vnext_motion_xpbd_native_playback_v1.py: previously added time-based canonical Motion to existing live XPBD and native 8-camera pose transport.

## Remaining real P0 acceptance

1. AXIS must produce usable FK animator controls for all generated auxiliary wing segments and correct body/wing host. The new coverage gate rejects missing controls but does not synthesize them.
2. Source-to-AXIS bone mapping selection must be supported by source and learned semantic/mechanical evidence and independently accepted. Explicit mapping is required today; names/closest bone are not automatically authoritative.
3. Library-wide clip identity, metadata, rights, true versioned selection and cross-clip control-space blending are missing.
4. Native source Flying_Idle -> generated *unseen* humanoid / 8 wing joints -> MIRA skin -> coherent 2D motion + XPBD garment + source verification has NOT passed.
5. Real pretrained Stage A/B and Large DINO checkpoints, source datasets, training/GPU throughput and first full ProductProof also remain open.

Do not call a mock-only or synthetic test paper-equivalent TailorRig, source-authorized motion, or a working character exporter.
