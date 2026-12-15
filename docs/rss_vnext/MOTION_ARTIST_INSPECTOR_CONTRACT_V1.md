# BUSTED — Motion Artist Inspector contract V1

Status: proposed architecture / implementation plan; no new runtime or release admission claimed.

## Product behavior

Choose RUN (or another intent), apply a compatible clip to the current persistent
puppet, start playback, then adjust editable parameters in the right-hand Motion
Lab inspector. No neural Motion model is required for V1. Retain the original
clip and parameter history. Save a new variant, not a new puppet or regenerated
artwork. Reset and undo must restore the prior program exactly.

## Base motion selection

1. Prefer an admitted, rights-compatible artist-authored or imported clip with
   compatible intent, style, body and requested auxiliary coverage. Retarget
   into existing AXIS animator controls, never invent a joint or change skin.
2. Use deterministic procedural motion when no compatible source is admitted
   and the target satisfies the supported mechanical chart. Explicitly label
   provenance. Allow the user to select either available method.
3. Apply bounded procedural corrections/adaptation to retargeted clips only
   with explicit goals, event/contact schedules and protected control domains;
   do not automatically overwrite the imported gesture with a new gait.
4. Preserve an admitted baseline. An unsupported intent/rig/required part
   produces an actionable unavailable status, not a falsely successful rest hold.

## Proposed MotionEditProgram.v1 (not an existing IR)

Bind exact canonical mesh, rig, skin, Mechanics and baseline Motion lineage,
selected clip/source rights identity and a capability manifest digest.
Keep ordered typed edit operations, each with stable operator/version,
target instance and control/vertex addresses as appropriate, units, bounded
parameters or authored curves, phase/event bindings and explicit ownership.
Physics state and Graphics presentation operations are separate typed domains;
do not hide arbitrary executable code in metadata. Outputs remain the existing
canonical control-motion IR plus separately qualified Physics/Graphics policies.
A future learned proposer may emit the same edit requests, never bypass admission.

## Character-adaptive capability discovery

SLR V2 surface roles (anatomy, garment, equipment, hair_fur) supply UI grouping
and eligible surface regions, not physical properties or exact attachment.
AXIS BODY roles and auxiliary JOINT/CHAIN/PART supply instance-level articulation
and candidate semantic labels. The admitted canonical rig supplies actual
controls, joint limits and attachment ownership; MIRA supplies actual skin
influences and canonical region support. Mechanics supplies admitted oscillator,
XPBD joint/surface domains and parameter limits; Graphics supplies admitted
presentation capabilities and canonical visibility/color evidence.

Join those sources using exact current canonical IDs and parent hashes.
For each target instance publish label, category, supported operators, units,
min/max/default, dependencies, unavailable reason and evidence status. Multiple
garments/wings must remain distinct. Unknown semantic regions may be explicitly
mapped by the user and qualified; never infer stiffness, pins or sockets from SLR.
SLR alone must not enable any physical slider. Never invent an auxiliary control
because the surface label says wing. Avoid same-vertex dynamic ownership overlap.

## Inspector groups

- Motion: tempo, stride, clearance, contact phase, body bounce and lean,
  arm swing; expose only parameters that can actually be recompiled on this
  clip. Imported clips do not inherit every procedural gait control by default.
- Style: timing/spacing through monotone time mapping with remapped events;
  anticipation/action/recovery through explicit authored phase goals;
  exaggeration through bounded control deltas, not raw quaternion multiplication;
  squash/stretch through declared region/pivot/frame, support and bounded scale
  or presentation deformation. Never silently weaken contact or skin admission.
- Auxiliary: per-instance wing spread/fold/flap and chain timing when controls
  exist; tail or hair chain motion; cape/skirt membrane response when explicit
  admitted physics domain exists; equipment grip/attachment and offsets only
  when existing constraint ownership permits them. Imported auxiliary tracks
  are preserved by default; procedural overlays are explicit.
- Secondary: follow-through, overlap, damping/compliance, delay and amplitude
  via the existing admitted Physics/secondary-motion authorities.
- Presentation (advanced): view-specific silhouette editing and transient smear
  pose/effect requests, separately typed and qualified by Graphics. Do not
  reinterpret art-induced silhouette changes as source-pixel truth, or change
  physical collision geometry silently. These are future operators, not V1
  release promises.

## Execution and interaction

Draft parameter edit -> validate capabilities and exact parent identity ->
recompile changed control program / remap events -> Kinematics -> joint Physics
-> MIRA LBS -> surface Physics -> native Graphics. Preserve required contacts,
attachments, limits, protected pose and declared physics ownership. Evaluate
actual deformation and relevant post-physics contacts/pixels; rest-only evidence
cannot certify motion. Distinguish quick provisional preview from qualified
save/export. Do not label preview ProductProof or claim real-time latency until
measured. Coalesce slider changes, cancel stale generations, reset/replay physics
from a deterministic checkpoint when time/pose/policy changes, use a common
clock, and never replace the last accepted variant on rejection. Expose reason
and last accepted settings. User-authorized stylization requires explicit
policy; it does not automatically waive hard safety/identity/contact constraints.

## Initial delivery order

A. Stable edit-program and capability manifest schemas, source identity and
   versioned operator registry; negative tests for stale/unsupported/overlap.
B. Existing Motion Lab read-only details -> interactive inspector, with baseline
   playback, reset/undo, draft vs accepted state and save variant.
C. Time remapping and supported locomotion controls; event consistency and
   actual Mechanics/skin replay. Integrate imported and procedural base routes.
D. Auxiliary PART/CHAIN instance selection, imported coverage, wing/chain
   overlays and existing XPBD policy controls (no replacement solver).
E. Explicit phase/pose artistic operators, regional deformation and optional
   presentation operators. Keep source/art evidence boundaries.
F. Versioned library of editable baseline clips and parameter profiles; actual
   same-puppet tests (body + garment + wing + equipment), native RGBA, edit,
   reset/reopen, contact and deformation checks, artist review and latency.

## References in current mainline

- product/busted_site/motion.html and static/js/motion_lab_v1.js: read-only
  details and playback; not an existing artist inspector.
- models/rss_vnext/busted_humanoid_taxonomy_v2.py: distinct SLR and body/aux roles.
- compiler/realsas_compiler_core/control_motion_ir_v1.py and
  canonical_motion_ir_v2.py: editable control tracks and parent identity.
- motion_library_retarget_preflight_v1.py, humanoid_auxiliary_motion_coverage_v1.py:
  explicit clip-first and auxiliary coverage; not automatic source mapping.
- docs/research/RSS_VNEXT_MECHANICS_PHYSICS_EXECUTION_20261119.md and
  compiler/rss_vnext/workers/rss_vnext_motion_xpbd_native_playback_v1.py:
  existing Physics ownership and native playback.
- docs/rss_vnext/source_pose_graphics_acceptance_contract.md:
  separate source, Mechanics and Graphics evidence.
