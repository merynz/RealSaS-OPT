# Final record bind mechanics lowering

The existing product.rig and product.skin v4 owners receive the same
Attempt ModelRelease reference as product.mesh, not a new selection.
Both independently reopen source and final-record CAS, replay the static
mesh admission, and reproduce the canonical mesh. Rig decodes the same
AXIS event grammar, then lowers coordinates from the reference pose to
the learned bind relation. Joint basis columns in the model become axis
rows in CanonicalRig. No joint or parent, DOF, CHAIN/PART, constraint
operator or FSQ code choice is changed.

Provisional control transport: apply the inverse reference action of
declared target joints ONLY when all targets have the same rigid action
within the consumer tolerance. This is not proof of host ownership,
world-space IK goals, pole placement, or physical control semantics.
Missing targets, inconsistent target actions, and control-host anchors
without qualified control orientation HOLD. Joint-local anchor vectors
are unchanged; no socket/surface attachment is claimed. A future explicit
bind control/anchor representation is needed for the general case,
especially heterogeneous humanoid AUX chains and IK. Do not hide this
by selecting the nearest joint, averaging transforms or dropping controls.

Skin uses the existing carrier simplex court and canonical mint. Exact
native vertex/joint address equality is required; after permitted numeric
simplex normalization, deployed sparse support and weights are checked
against the independently decoded hard weights. The actual deployed
coefficients must replay reference and observation geometry within the
numeric consumer tolerance. Component/PART evidence is measured from
those coefficients, without inferring semantic or physical ownership.

The codec checkpoint hash is the actual inner reconstruction checkpoint
containing MIRA, explicitly scoped as such, not a fabricated decoder
subartifact. This is not an independently serialized embedded decoder.
No new checkpoints, source joint truth, attachment/physics qualification,
constraint execution or product revision are created. The platform
capability declaration/graphics downstream and real GPU verification
remain to be completed.


## Indexed static carrier versus physical component topology

V8 Mesh now independently reconstructs corner fans from exact face
indices and compares the full summary with the model archive replay.
Multi-fan vertices with unambiguous opposite-edge incidence are legal
static LBS carrier addresses. Boundary degree is checked at fan addresses;
the raw vertex is never split, welded or assigned extra skin rows.
Isolated vertices, repeated unordered faces, ambiguous edge incidence,
non-cycle fan boundaries and existing bind quality failures still HOLD.
The exact fan address digest is bound in the static witness and checked
again on the minted canonical mesh. The strict physical-component
OPEN/CLOSED court remains unchanged for physics and component-level
claims. Static carrier admission is not physical hem, instance or
cloth qualification. Tests use a temporary two-sheet fixture and
invalid incidence cases; no real actor output, no training admission.


## Read-only Pieta archive diagnostic and static carrier policy

Historical SK190 V4 source numeric NPZ reopened from private Drive
file 1JLlG4DDUzI1awkTk5soj3PwQ0QKTB4mC; exact SHA-256
34e165f241ac98908725cb3420f6160ccfee2a98d425b2176daaae386195423c
matches teacher_file_manifest_v4.json. No source bytes committed or
changed. Local independent NumPy/SciPy diagnostic on raw source units:
55794 vertices, 72781 faces, 56073 fans, 279 multi-fan vertices,
36723 boundary edges, zero isolated/ambiguous/duplicate faces,
zero noncycle boundary fans. Minimum-flattened-corner fan JSON SHA-256
e9911ee5066e81fef3e888e118922c72e2dcd19ac23cd322a624af5624e344f0.
Legacy shape thresholds reject 3366 faces (angle < 7.5 degrees),
615 faces with aspect > 16 (subset), minimum angle 0.162260174 deg,
max aspect 354.915964126, min double area 3.051147468e-8 source units.
These are actual raw source metrics, not V8 model-predicted bind values,
not an independently qualified anatomical frame or physics mesh.
 
V8 single observation static admission now distinguishes indexed
carrier nondegeneracy (existing double-area > 1e-10, finite) from
legacy remeshing-shape thresholds. The latter remain measured,
explicitly advisory, and never certify physical mesh quality.
Independent archive replay, exact topology, original-alpha fit,
existing source/rig/skin authorities and strict physical component
courts remain unchanged. Legacy two-view quality gate remains strict.
Policy binding includes the distinction; old release receipts require
the corresponding policy identity. No vertex, face, or weight changes.
Fixture tests for skinny versus degenerate bind added, CI pending.
Actual full actor source-to-model inference/release and independent
runtime replay remain unverified. No new actor standardization or teacher.
