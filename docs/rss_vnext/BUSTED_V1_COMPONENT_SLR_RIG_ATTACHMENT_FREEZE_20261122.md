# BUSTED v1 — Component, SLR, Rig, Socket and Attachment contract

Decision: 2026-11-22. Status: DESIGN ABI + structural validator committed; not
qualified source teacher, trained model or wired product persistence.

References: TailorRig (arXiv:2611.02902, 2026), StdGEN (CVPR 2025),
StdGEN++ (arXiv:2601.07660). Borrow principles, not dataset bytes or claims
of equivalent model quality.

## Five non-interchangeable identity domains

| Domain | Owner / definition | Must NOT be equated with |
| --- | --- | --- |
| Native source part | Foundry node/mesh/primitive/face ID plus source SHA | Semantic component or drawable |
| Persistent component / instance | Stable, editable object identity; one or many disconnected geometries | One face island, rig joint or appearance class |
| SLR surface region | Source-masked role/region on shared IRIS H(x) | Rigid equipment, grip, attachment, physical material, 2D drawable |
| Rig/skin | AXIS body template/aux chains and MIRA joint-order weights | Rigid held-to-holder relationship |
| Socket + attachment | Local 6D anchor and independent HELD -> HOLDER relation | Source mesh parenthood, spatial closeness, 2D draw order |

Graphics 8-way draw ordering, visibility and editable 2D drawable partition
are independently compiled consequences. All geometry remains one TESSA M*
with distinct indexed components: no duplicate hidden mesh, no automatic
welding between components.

## Sword, shield, wing and clothing — exact decisions

- SWORD / SHIELD: separate EQUIPMENT components, not hand/body mesh.
  A grip is a directed RIGID_SOCKET link to a holder Socket on a joint,
  control or surface. Held and holder 6D transforms, clip-active window,
  equip/unequip state and independent identity are persisted.
  When dropped, no active attachment: component persists. A shield can
  be held, worn, carried on the back or loose; the category alone does
  NOT entail any particular socket or skin.
- WING: ANATOMICAL_APPENDAGE component with a torso-hosted
  ARTICULATED_ROOT/auxiliary joint CHAIN, membrane skin and optional
  separate physics; four mesh source primitives do not mean four wings
  or four user-facing editor components. An anatomical root does NOT
  mean a detachable inventory item.
- CAPE / SKIRT / SLEEVE: GARMENT component with perhaps many source
  layers, optional skin/DEFORMABLE_PIN and XPBD runtime policy. No
  XPBD/cloth teacher without source solver or independent intervention.
- ARMOR: ARMOR component(s), potentially rigid or skinned with the body;
  skin linkage is not a hand socket or external equipment hold.
- HAIR: HAIR component, often secondary_form SLR, optional aux chains.
  Names do not prove physical behavior.
- BODY: exactly one humanoid BODY_CORE skeleton owner in the product.
  Mesh named Armor does not prove a complete human body geometry.

An object may be multiple independently meaningful components; one semantic
role can span many components; one component can have multiple SLR regions.
A visible source triangle is an address, not an edit-unit definition.

## Taxonomies: TailorRig-to-BUSTED rig and StdGEN-to-BUSTED SLR are DISTINCT

TailorRig uses an 11 body chain + 10 auxiliary 21-class semantic taxonomy,
body-template alignment, per-vertex semantics, category-conditioned
auxiliary chains and chain-to-bone hierarchical skinning. BUSTED adopts
the *structure*, not a falsely claimed copied list of their exact labels.

BUSTED v1 checkpoint **class-index vocabulary freeze**, limited rather
than a huge cross-product (model code: busted_v1_semantic_taxonomy.py;
SHA-256 acf8ef6c25ce870562b0e20e214c03693ba3450f7946acd4c62e1665ace65168):
- BODY (11 proposed groups): root_pelvis, torso, neck_head, left_arm,
  right_arm, left_hand, right_hand, left_leg, right_leg, left_foot,
  right_foot.
- AUXILIARY (8 broad proposed labels): garment, hair, wing, tail,
  extra_limb, flexible_appendage, ornament, equipment.
- UNKNOWN must remain a masked, never fabricated, positive training label.
- Subtypes sword/shield/cape/skirt/sleeve/feather annotate components
  with provenance, not yet another classifier axis.
- EQUIPMENT does not automatically produce a deforming auxiliary chain;
  only independently justified articulated equipment can require it.
- IMPORTANT: These names are OUR adaptation proposal, not a factual
  transcription of TailorRig's original 21 named categories. The frozen index does NOT mean a qualified source label or trained weights.
  Real source per-vertex evidence and explicit masks remain required before
  enabling semantic losses; no untested head resizing is authorized.

SLR uses our existing generalized four RealSaS/StdGEN surface roles:
secondary_form, focal_detail, primary_form, outer_covering. These are
appearance/exterior surface roles, not TailorRig body/aux classes nor
equipment species. A sword may share a role with armor without becoming
armor. UNKNOWN is separate. Source region co-membership and independent
multi-hit/occlusion relations are another supervision family; OPEN
garment and wing membranes use UDF rather than unqualified signed SDF.

## Executable typed sidecar

Source path:
compiler/realsas_compiler_core/component_attachment_contract_v1.py

- ComponentV1: component_id/kind/subtype, native source part addresses,
  real M* geometry part IDs, identity SHA, semantic authority.
- SurfaceRegionV1: region_id/component_id, appearance role, independent
  face addresses, layer_rank and review receipt.
- RigBindingV1: component_id, mode SKINNED/RIGID/HYBRID/NONE/UNKNOWN,
  canonical joint/chain IDs, rig/skin source digests.
- SocketV1: socket_id, host_component_id, declared parent
  JOINT/CONTROL/SURFACE/WORLD and canonical parent address; local position
  and normalized xyzw quaternion; rig lineage, authority, evidence.
- AttachmentV1: attachment_id, HELD component, HOLDER component, host socket,
  RIGID_SOCKET/DEFORMABLE_PIN/ARTICULATED_ROOT/UNKNOWN, optional full
  held-local grip frame, active interval, evidence and state.
- ComponentAttachmentGraphV1: unique character, exactly one body core,
  unique mesh ownership, no self edge/cycle, socket host must match holder,
  no simultaneous multiple holders in v1. Multipins in same cloth
  attachment will require a separate pin-array ABI; do not forge it now.

Structural content SHA is **not** a source verification receipt. The sidecar
self-training- and self-product-admission flags are forbidden. A hash string
alone does not independently certify an externally qualified source.
Foundry and Compiler courts must validate the referenced provenance.

Existing integration inventory:
- CanonicalMeshIR.v1 has geometry component_id, prevents welded cross-part
  face/edge. It does not provide stable editor component identity.
- CanonicalRigIR.v2 contains attachment_anchors, parent joint/control,
  local_P, but NOT held-component ownership, active interval, and complete
  held grip orientation. Sidecar must be bridged; runtime not yet wired.
- mechanics_attachment_frames_v1 reads optional metadata.local_basis;
  missing basis cannot be claimed as an authored sword grip.
- semantic_structure.py exposes research same_drawable_affinity,
  cut_affinity, attachment_affinity logits; none independently certifies
  a drawable or directed socket. This legacy wording does not make SLR
  equivalent to 2D editable partitions.
- Seeded attachment loss expects verified reindexed actual M* faces.
  Native source triangle and closest face cannot substitute for that.
- Training teachers remain loss-only; product model takes only the two
  RGBA source views plus six generated conditioning views.

## Pieta SK190 ground truth vs hypotheses

Source glTF SHA-256:
45384404b26efe819e3d4d4d457db48c511c79840720c8d995678a7a4e219941

Observed: 10 native primitives; 55,794 vertices, 72,781 faces; one
skin (495 source joints, 456 active); 1 Motion clip (1,968 channels);
70/70 indexed Blender part/pose pairs pass in v2.1.

Per-source name only, NOT qualified semantic labels:
- n00007_p000 + n00009_p000: Armor / Armor_0 -> armor candidates.
- n00011_p000 + n00017_p000 + n00023_p000: Cloth* -> garment.
- n00013_p000 + n00015_p000 + n00019_p000 + n00021_p000:
  Wings* -> wing candidates, left/right grouping NOT verified.
- n00025_p000: Sword -> equipment candidate.
No SHIELD is evidenced in Pieta. No authored sword-to-right-hand grip,
torso wing socket, original DCC IK/XPBD or full naked body surface is
proven by source names, skin 0 or the common mesh parent node 4.
The body template must be separately reconciled with source joints
and anatomy. Scale-compensation helper nodes are not automatically
production deform joints.

Pose replay v2.1 passed, new projection alpha bbox is a calibrated
GEOMETRY candidate; original 384 or new 1024 RGB/material and multi-hit
occlusion are not independently qualified image pixel truth.
Do not promote a guessed source socket or a 2D draw order from a name.

## Pieta Truth v3 production foundry obligations

1. Identity: native scene/part/face address, source SHA, body template
   and M* geometry identity; one-to-many source part→component reviews.
2. SLR: independent per-face verified 3D role/region and layer targets
   and UNKNOWN masks; Body/Aux semantic taxonomy in a distinct tensor.
3. Rig: actual source joint parent graph, helper/deform distinction,
   category→chain binding, source sparse skin and 7+ pose receipts.
4. Motion: complete clip keyframe values/interpolation, derivatives,
   joint relative transforms, root motion and rigid-follow residuals,
   not channel inventory alone.
5. Attachment: source parent and surface/barycentric candidate, dynamic
   relative coupling, source socket/grip evidence, temporal intervals,
   physical contact vs authored attachment as separate claims.
6. Graphics: calibrated 1024 six-view RGB, alpha, depth, normal, UV and
   first/multiple ray hits with face IDs, under both static and moving
   poses; actual source-material/visibility parity and per-pixel masks.
7. Training: source-qualified, signed per-address/per-loss manifests,
   actual TESSA M* correspondence, no forward truth leakage. UNKNOWN
   stays masked; one family may pass while another blocks.
8. ProductProof: teacher-free two RGBA -> H(x) -> M* -> rig/skin ->
   clip/IK/socket/physics -> 8-way Graphics -> edit/save/reopen.

**Release status OPEN:** Actual trained model, source→real M* transport,
persisted editor component IDs, runtime socket-attachment bridge, qualified
SLR/sword grip/physics, 1024 multi-hit source RGB, GPU FIT and unseen
ProductProof must each prove their own gate. This is a design freeze,
not a teacher or ProductPASS certificate.
