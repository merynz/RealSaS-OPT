# V65.5 actual geometric reveal support court — 2026-12-11

Run 20261211T171424242184Z, exact source commit 81b6551a364081528f7d5ea7b092a01337a1fe5a.
https://drive.google.com/drive/folders/1tsp8HloBS3K8tIoK9MUalPqAMX-f17eT

STATUS byte SHA256 edfb80a4f9b32ca6dec58842720f923b139cd909199c14a0f7a8633b1c22674e
RESULTS byte SHA256 4f82cbff2c0842acd7451f7281605deac76d162a121b81a0ff60071d5c49dfb9
PYTEST byte SHA256 64843238380841326355d2ab3b0d78f16961d91a12b9590c1c852ebb59584bab
MANIFEST byte SHA256 b8fea59136dc4758e5d5da9875e997c9c2e7f6a2db91d8d6269b0108b7dce62c

Actual 15/15 PASS_CANDIDATE_ONLY; 3 tests passed 4.53s. Independently
recomputed all aggregate state counts from per-actor rows, checked manifest
actor order, per-level ray counts (6*128^2), all admission flags.
Maximum ray replay residual 2.1257995364010185e-13. 90 camera stacks,
180 level maps; 1474560 centre rays per level.
L1: 152861 guaranteed, 29848 excluded, 123895 unresolved native faces;
5086 guaranteed reveal rays, 2919 distinct revealed faces across 7 actors.
L2: 18419 guaranteed, 63961 excluded, 224224 unresolved;
2720 guaranteed reveal rays, 1490 distinct revealed faces, SK175 only.
No shared native vertex between known retained/excluded sets in either
level on any actor; this is conditional on incomplete membership and NOT
proof of complete physical separation.

SK175: independently downloaded actual map NPZ and identity, 36/36 map
array digests equal receipt. Identity canonical SHA256
fca0914dfa01dd0eec202ef5adb8069a9c543f426c937cb21865890ff5927fb2.
Recomputed unique L2 revealed faces and ray counts; 2140 rays / 1062 distinct
faces on reviewed separate skin torso/thigh interval [31422,34573), 426
rays hit reviewed skin head interval [36105,39123).
Inspected actual six-view level atlas visually. Green revealed torso/thigh
and head; amber unresolved foreground; purple no retained source ray.
Do not interpret purple as missing anatomy or alpha-aware background.
Other actor atlases not reopened in this review. Numerical summary from
all actual run rows. Existing candidate bounds remain unchanged.

Next: inspect SK175 isolated anatomy and garment geometry, independently
review missing vs present support and unresolved nearer membership. L1
strong candidates SK186 and SK290; zero L2 on them does not prove missing
inner anatomy. Preserve all other source channels. No training, optimizer,
new source import or final Stage B admission. Owner explicitly requires
SLR, anatomical FRAME/DOF and attachment/constraint review before native
capacity/mini training; no jump to training.
