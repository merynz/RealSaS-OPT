# V65.5 — source-up observation closure and attachment entry (2026-12-11)

Actual Link-only retry at ab905cd437a161d8dac6edbbd3e84c64435526f0:
https://drive.google.com/drive/folders/1hzdn7kSih22UecZY_Ng_T25KmrDJrHSj
RESULTS byte SHA256 8c2eef0e81dab3e8f4bfcac0bff3801c0f1d37ccb3eb5041c41cddd730f301d6
STATUS byte SHA256 01ab35e09be29fe420457a1b8c0700c421914b49d58f7383199c2beffc7f2d08
PROJECTION_PROBE byte SHA256 6f3d50564a151c67d5fc956da9f3b6b704df1664acc89739563f7651a9defb0d
RENDER_RECEIPT byte SHA256 80329ae8d2ec558d00402471e675293ea0bf0f9f72dc616774d7631ec202f147
RAY_RESULT byte SHA256 e61fd92bb89e39fac78cf4b838ccf347c9783596dc83bb10b243d1bf4facb166
VISUAL byte SHA256 9c65b85755f6583e87bb616885b9dc1b6437ead938d4d6a284b04b2da92ab031

All eight candidate stages pass. Actual Blender probe reproduces legacy
XYZ matrix assignment right-view max projection abs 5.482483824731377e-5,
over unchanged 2e-5 tolerance; explicit quaternion 1.37576665892869e-7.
All six quaternion views pass. Intended camera rows identical; compared
all six geometry arrays from original failed plan and successful retry:
exact equality. Plan base differs only in renderer_sha256. Old base
09a876dc2f15504237d644bec63c115f7bf2ff9474c0edbe239dc92f989eb9e9,
new 466854d10b52ef01cb749ae2a2ae3645250fd4ecb139560b43adc1459d3ee9e9.
Actual geometric ray hits 2467099, max replay abs 2.7408630920433552e-15,
RGB/normal alpha mismatch 0. Downloaded and opened comparison atlas, byte
hash matches result. No visible pose/geometry import error.

Combine with 14 retained successful source-up observations (5f38def):
15/15 candidate source-up render and geometric ray diagnostics, 90 RGB +
90 normal views, 17783221 geometric hits, zero alpha mismatch. All 15
source-up camera axes horizontal/vertical as declared, original pose
unchanged. Older alpha-centre measurements refer to older view banks,
not the new source-up banks. Do not promote to Stage B/footprint,
source transmittance, physical ground contact or teacher qualification.
Do not regenerate the 14 retained successes just to change renderer pin.
At time of check, ab905cd CI 4/5 pass and one running; prior 5f38def 5/5 pass.

Attachment entry: reopen Knight evidence
docs/rss_vnext/evidence/v655/KNIGHT_CARRIER_F12_ATTACHMENT_CANDIDATES_20261211.json
and exact retained TRS record a28676a2b98339ff2919685ed30319c32a31478768bc4d117f4e2f86bbb043d8.
All record array digests independently verified (contiguous array shape
used for digest, including scalars). Fixed face 5549 beta [0,.34375,.65625]
and face 3151 beta [.49008021,.45249618,.05742361]; same material addresses
replayed on all 18 saved posed_xyz rows. Gap [0.005692085973576141,
0.005692086472422615], range 4.988464736774278e-10. Maximum held point
travel from default .05460663867041. World/chart gap vector change
.0008188366987016478; constant magnitude is NOT constant vector.
Held point aggregate skin node 159 weight 1; holder aggregate node 156
.028572239339111186, node 157 .9714277568951727 (aggregate interpolation
diagnostic, not replacement for native indexed LBS).
This repeats prior evidence on exact retained data, not a new attachment
teacher. Distinguish observed relative motion, surface correspondence,
physical contact, and attachment constraint authority. Next examine the
actual model attachment owner before extending the contract; include
independent object actions, same-wrist/shared weights, worn/flexible
surfaces, and release/independent motion. No blanket rigid attachment,
no invented positive or negative contact labels. Actor-domain topology/
loss remains next parallel independent contract; training admission false.
