# V65.5 native alpha-centre and typed appearance audit

Parent 3bf5d420354ca8a300085d955f3a730fbe891e0e, CI 5/5 pass.
Retry3 actual court https://drive.google.com/drive/folders/1eiVLzESXBTTdDoEcZiMdf4zNRPGSWLBy:
SK274 637610, SK290 642337, SK363 838183 geometric hits; all RGB/normal
alpha parity exact. Preserve previous 12 observation diagnostics. No Stage B
qualification. SK290 scoped 17148 actor faces and 2 scene faces, exact
59/60 positive pool actions retained, node 68 normalized bind mass
0.6723939645173227 -> 0.00644740580214306. Actual owner pass.

## Native alpha centre
Downloaded actual SK290 source archive eb3e291a690eceb0998c69a1c316cd83bbddb5d67a9809617fe730cc521564ec,
verified source file, all F00 array/dependency hashes, texture identity, original
render plan and two retained render-stack NPZ byte hashes. Front/right
214251 original face+barycentric hits, independent camera replay <=3.331e-15.
Actual Pumpkin_baseColor.png 2048x2048, RGBA: 94.2451477% alpha=255, 183300
alpha=0 texels; actual source BLEND, not converted to OPAQUE.
Independent vectorized LOD0 linear decode/bilinear vs SciPy grid-wrap
bilinear max RGBA error 3.331e-16. Source has no COLOR_0.
Front: 40001 foreground, 38424 known positive alpha centres, 3 ambiguous
foreground, 35026 render alpha=255, 34924 also known centre alpha=1.
Right: 41693 foreground, 40001 known positive centres, 13 ambiguous,
36258 render alpha=255, 36146 also known centre alpha=1.
78425/81694 = 95.998% positive centre alpha support, NOT owner qualification.
Known foreground centre vs rendered footprint alpha MAE .018837/.018736.
Visual alpha comparison front/right inspected; differences concentrate at
silhouette and torn-cloth edges, uncertainty retained. No renderer rerun.
Actual new NumPy composition core executed on both stacks; typed/raw sampling
was an isolated independent script, not repository appearance owner execution.
Do not interpret alpha-over as physically measured transmission; actual
full/standalone/removal and footprint convergence owner remains necessary
for qualified appearance evidence. No automatic dominant face labels.

## Typed appearance
Downloaded real SK363 archive e1e810e744c001f4189a4779ed1a4ebd4eef1fd68dcf497feaab173b90477461.
Verified glTF and all source dependency and F00 array hashes. Required SG,
three material IDs, all DIFFUSE_RGBA, no COLOR_0. 35342 original faces,
106026 samples (.5,.25,.25) permutations. Independent bilinear RGBA error
2.221e-16; typed sample rgba sha 5fbce9d28a19e0af9951ffe2883ad82f563b41e0714bd9a4740cd7a23e79bba3
uv sha 4e982d706f2238143b12c1184c90f3cdc5f804f0d60a1c30749367b3d88ddd3f.
No base-color conversion. SK274 actual source sample measurement remains
open (not downloaded). New typed sampler uses existing pinned glTF and
F12 LOD0 owner, explicit parameter namespace + per-sample IDs, separate
schema. Legacy strict base-color teacher binder unchanged. New source
alpha wrapper binds retained ray receipt and original render-support IDs
to this material sampler; actual wrapper execution and CI pending.
No model, optimizer, teacher admission or scope topology changes.

Next: targeted exact owner execution for remaining typed appearance and
alpha-centre (including Hitsugaya and Hawley), then footprint evidence
where required, attachment and teacher-channel binding. Do not rerun
the completed full observations. Training admission FALSE.
