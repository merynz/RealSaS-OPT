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
