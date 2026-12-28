# MARS derived structural graph partition view

This is a deterministic view of an explicitly supplied current or verified
source graph, **not** a graph producer, graph compression that removes
occurrences, physical PART, skin ownership, attachment, semantic assignment
or actuated topology. No independent supervision is added. Raw row order,
native node IDs, coordinates and parent edges remain authoritative.

For each raw joint row j in an acyclic parent forest, find the closest
ancestor (including j) that is an explicitly verified A19 role pointer.
If found, the group key is (ANCHOR, role ID), and the reference row is that
ancestor. If not, the key is (ROOT_COMPONENT, raw root row) and the reference
is its original root. Distinct roots remain distinct groups even with
identical XYZ. Candidate or unreviewed role pointers are retained as metadata
but never participate in the ancestor selection. No hard template, pose,
body subset, unique XYZ, hierarchy ordering or surface-bound assumptions.

In order, group kind, group key, ancestor path length and raw row define a
stable partition view. Its permutation maps grouped rows to raw rows;
inverse maps raw rows to grouped. Parent = -1 remains root, all other parent
indices are remapped by inverse. All parent edges, including cross-group
edges, are preserved. Local offset = original coordinate − reference
coordinate, stored as float64 derived view only. Raw coordinates stay
immutable; no re-floor or revoxelization. The numerical reference + offset
roundtrip is verified within 1e−12 absolute/relative or the view fails closed,
but it does not replace the exact raw coordinate authority.

The current-graph API has an optional external pin to its graph-domain digest
(exact row-bound coordinate, parent, native IDs, role pointer/mask). This pin
binds the supplied arrays, not truth of caller evidence. The source-only
adapter requires verified MARS source graph and a pinned Σ readback with
equal source, face/corner and articulation packet bindings, and an explicitly
matching optional independent frame evidence pin. It uses source graph
coordinate packet decoding without any frame transformation. Role witnesses
come exclusively from verified-positive A19 evidence. It cannot supply raw
source labels, geometry or offsets to an image-only predictor.

Future generated articulation can construct the same view only from its own
currently available graph and separately qualified role evidence; no
historical target offsets or orphan roots may be silently injected. A source
oracle transport experiment is separate from deployable image inference.
