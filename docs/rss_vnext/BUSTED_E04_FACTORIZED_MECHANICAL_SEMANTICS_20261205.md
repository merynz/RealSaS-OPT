# V8 mechanical morphology and independent function semantics

Decision: retain 11 BODY and A19 anchors. V8 broad preset appends sleeve, collar, face to 11 prior AUX labels, keeping all old positive indices and assigning a new morphology hash (25 positive labels plus UNKNOWN). TailorRig ten AUX categories represented at capability level across separate axes: skirt, cape, hair, sleeve, collar, face, accessory (equipment/ornament + independent host), twist, correction, muscle (function predicates). Sleeve = garment portion covering/associated with arm; collar = garment portion encircling/associated with neck/shoulder region; face = facial auxiliary structure, not a guarantee of expression animation. Source independently reviewed region/support boundaries are required; do not infer from name, bbox, or host alone. Other known categories and dynamic part graphs remain. Morphology does not assert role or function. Legacy taxonomy IDs/hash and checkpoints stay distinct. No claimed source coverage yet.

Function axis: three independent predicates. Twist = authored axial rotation distribution; correction = authored pose-dependent corrective transform; muscle = authored pose-dependent muscle deformation (within rig-supported mechanism; not evidence for blendshape-only target support). Positive evidence kind and exact evidence byte hash required for each joint/predicate; negatives require independently reviewed complete predicate absence. Unreviewed GLTF exports and names are not negatives. Multiple functions may coexist even on BODY path. Masked BCE averages active predicate means. F08 native node mapping, F16 exact teacher/sequence/registry pin, current AXIS pre-JOINT hidden readout and optimizer owner. No target labels enter forward memory. New head is checkpoint-pinned and only enabled for expanded canonical V8 taxonomy. Existing source-free proposal carries function logits but release/artist-request conditioning and actual executable constraints are not granted by this readout. No alternate model.

## Source diagnostics

Eight archived numeric pivot packets from fixed ten-actor cohort, all raw packet SHA pins checked against archived reports. Source pivots use the supplied same-frame numeric joint_xyz; not newly reviewed anatomical anchors. For hypothetical bind rotation around p_j, vertex derivative = omega cross (D_j(v)*(x_v-p_j)); integrate its P1 interpolation on complete-support triangles. Let r = D_j(v)*(x_v-p_j), C_j = integral r r^T / area; G_j = trace(C_j) I - C_j. Rank tolerance relative 1e-10, absolute floor 1e-25. No legal DOF or source function classification.
| Actor | J | Individual rank 3 | Rank 0 | Smallest nonzero min/max eigenvalue |
|---|---:|---:|---:|---:|
| Animated Warrior |30|20|10|.069008|
| Arcee |91|68|23|.010389|
| Dark Priest |122|96|26|.008840|
| Faputa |120|107|13|.025149|
| Kirito |83|81|2|.013186|
| Panda King |72|65|7|.026747|
| Sakuyamon |79|69|10|.008792|
| Zephys Sentinel |56|52|4|.015575|
| Pieta |495|HOLD|HOLD|no independently addressed world pivots in V4 numeric packet|
| Son Goku |HOLD|—|—|rig replay HOLD|

Maximum finite difference residual 2.40e-11 at h=1e-5 (central Rodrigues, one maximal-response joint per actor). Nonzero rotational response does not identify a twist/correction/muscle role. The individual Gram is not the full coupled rotation observability matrix. No source assets, raw source arrays or restricted annotations committed. Current engineering tests use synthetic independently pinned rows only, not a claim of real function labels. Actual real actor A19 and joint function review, conditional requests, layer render parity, forest, full phase evaluator and release remain open.
