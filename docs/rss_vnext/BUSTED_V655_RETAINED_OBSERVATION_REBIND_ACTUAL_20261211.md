# V65.5 — actual retained observation rebind court (2026-12-11)

Actual run 20261211T185456025971Z, code
6d1dada343679aac51f947bbed58aa66c7a50c4f.
https://drive.google.com/drive/folders/1zVQTTDQTcOK59nUkzyfp-m6XJDiC2pKd

RESULTS byte SHA256 67c0c7c8c852b1287d5f35c9e4443bbe663dbda1de15ca4fc695d90b1eb1f864
STATUS byte SHA256 b3270b28a91eec71f6d06163e185e064f8b14887ce5d7be1bc90e793e8923b9f
MANIFEST byte SHA256 f4b73131ead82b98d535f73fe702f3dca8ec5261df4ef0ebd67db31700d1673b
Actual pytest log: 3 passed in 3.60s.

Downloaded and independently aggregated all 15 rows, checked actor order
against manifest, 15 unique observation binding pins and all candidate-only
flags. 306604 scoped faces, 90 camera views (90 RGB + 90 normal),
17783221 geometric hits, zero RGBA/normal alpha mismatch, no rerender.
Maximum chart L2 7.108895957933346e-16; camera absolute difference
1.7763568394002505e-15; pixel projection 3.268496584496461e-13 pixels;
depth 3.552713678800501e-15; normal basis 2.220446049250313e-16;
ray replay 4.0917269572560144e-13, U1027 front_right.

Independent U1027 receipt spot audit: canonical digest
ef9120130562c4877bd0098fc65955d97e5967c9f67a84cb29f01a4951a8f0ff
matches actual row. 967457 geometric hits across its six views; max
residual occurs in front_right (159616 hits). New binder
fef3370454f34fef40c9dfe929800009ee82048bd72a97b0aaa253414784032d
and old plan 361b8efdb6ce5d922f6ffe6a9a75383d264a206efa20b9b2283fb35b541d777b
match row. Other actor receipt/stack replay performed by actual owner
run, not independently downloaded all again.

Opened all 15 actual retained RGB/normal six-view atlases. No obvious
new orientation-induced clipping, blank actor, silhouette mismatch or
front/back inversion at atlas resolution. Epona keeps asymmetric stance;
Pumpkin Knight feet upright relative to display; Inosuke keeps authored
crouch and head turn (front defined by reviewed actor frame, not forced
head facing camera); Valkyra and Hatssut retain floating poses.
Link and Hitsugaya visually present, no old failed Link plan substitution.
SK274 Lizardman dark RGB armor regions and SK363 Baron typed diffuse
remain source-parameter observations, NOT base-color or PBR conversion.
SK240 red material pattern retained, not a new orientation defect.
Normal views are oriented triangle moments, not independently qualified
source-vertex normal transport. Visual inspection does not qualify
physical ground contact or all pixel footprints.

Close candidate-level source camera/RGB/normal rebind. Do not repeat
this successful render/rebind run. No pixel-footprint ownership, source
transmittance, full shader, generated Stage B condition, independent
IRIS/TRELLIS grid, teacher/training admission, model forward or optimizer.
Remaining: independent IRIS/TRELLIS grid alignment, F04 SLR reveal on new
chart, per-joint anatomical FRAME/DOF, attachment/constraints. Keep native
and image-conditioned learning phases distinct; no jump to training.
